// Exact uncensored float32-logit -> full-vocab float64 softmax accumulator for Qwen4 R5 Clean131K calibration.
// Links strictly against shipped R4 libraries (libllama-common.so, libllama.so, libggml.so) with zero R5 code.
// Preserves exact llama-perplexity tokenization, 512-token batching, BOS handling, and second-half positions
// (pos in [n_ctx/2 .. n_ctx-2], 255 positions per chunk) without uint16 clamping or renormalization.

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <thread>
#include <vector>

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.n_ctx = 512;
    params.escape = false;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_PERPLEXITY)) {
        return 1;
    }
    if (params.logits_file.empty()) {
        LOG_ERR("%s: --save-all-logits <output_path> is required\n", __func__);
        return 1;
    }

    const int32_t n_ctx = params.n_ctx;
    if (n_ctx <= 0) {
        LOG_ERR("%s: --ctx-size must be > 0\n", __func__);
        return 1;
    }

    params.n_parallel = std::max(1, params.n_batch / n_ctx);
    params.n_ctx      = params.n_parallel * n_ctx;
    params.n_batch    = std::min(params.n_batch, params.n_ctx);

    llama_backend_init();
    llama_numa_init(params.numa);

    auto llama_init = common_init_from_params(params);
    auto * model    = llama_init->model();
    auto * ctx      = llama_init->context();
    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("%s: failed to initialize model/context\n", __func__);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    GGML_ASSERT(!llama_vocab_get_add_eos(vocab));

    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, true);
    if ((int32_t) tokens.size() < 2 * n_ctx) {
        LOG_ERR("%s: need at least %d tokens, got %zu\n", __func__, 2 * n_ctx, tokens.size());
        return 1;
    }

    const int32_t n_chunk_max = (int32_t) (tokens.size() / (size_t) n_ctx);
    const int32_t n_chunk     = params.n_chunks < 0 ? n_chunk_max : std::min(params.n_chunks, n_chunk_max);
    const int32_t n_batch     = params.n_batch;
    const int32_t n_vocab     = llama_vocab_n_tokens(vocab);
    const int32_t num_batches = (n_ctx + n_batch - 1) / n_batch;
    const int32_t n_seq       = std::max(1, n_batch / n_ctx);
    const int32_t first       = n_ctx / 2;
    const int32_t rows_per_chunk = n_ctx - 1 - first;

    GGML_ASSERT(n_batch < n_ctx || n_batch % n_ctx == 0);
    GGML_ASSERT(params.n_ctx == n_seq * n_ctx);

    // Deterministic fixed-partition 8-thread float64 accumulation over full n_vocab.
    constexpr int N_WORKERS = 8;
    std::vector<std::vector<double>> worker_sum(N_WORKERS, std::vector<double>((size_t) n_vocab, 0.0));
    std::vector<std::vector<double>> worker_tmp(N_WORKERS, std::vector<double>((size_t) n_vocab, 0.0));

    common_batch batch(ctx);
    std::vector<float> logits_buf;
    if (num_batches > 1) {
        logits_buf.reserve((size_t) n_ctx * (size_t) n_vocab);
    }

    int32_t total_rows = 0;

    for (int32_t i = 0; i < n_chunk; i += n_seq) {
        const int32_t start = i * n_ctx;
        const int32_t end   = start + n_ctx;
        const int32_t n_seq_batch = std::min(n_seq, n_chunk - i);

        llama_memory_clear(llama_get_memory(ctx), true);
        if (num_batches > 1) {
            logits_buf.clear();
        }

        for (int32_t j = 0; j < num_batches; ++j) {
            const int32_t batch_start = start + j * n_batch;
            const int32_t batch_size  = std::min(end - batch_start, n_batch);
            int32_t n_outputs = 0;

            batch.clear();
            for (int32_t seq = 0; seq < n_seq_batch; ++seq) {
                const int32_t seq_start = batch_start + seq * n_ctx;
                const auto token_org = tokens[seq_start];
                if (add_bos && j == 0) {
                    tokens[seq_start] = llama_vocab_bos(vocab);
                }
                for (int32_t k = 0; k < batch_size; ++k) {
                    const llama_pos pos = j * n_batch + k;
                    const bool need_logits = pos >= first;
                    batch.add(tokens[seq_start + k], pos, seq, need_logits);
                    n_outputs += need_logits ? 1 : 0;
                }
                tokens[seq_start] = token_org;
            }

            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                LOG_ERR("%s: llama_process failed at chunk %d\n", __func__, i);
                return 1;
            }

            if (num_batches > 1 && n_outputs > 0) {
                const float * b_logits = llama_get_logits(ctx);
                logits_buf.insert(logits_buf.end(), b_logits, b_logits + (size_t) n_outputs * (size_t) n_vocab);
            }
        }

        for (int32_t seq = 0; seq < n_seq_batch; ++seq) {
            const float * all_logits = num_batches > 1
                ? logits_buf.data()
                : llama_get_logits_ith(ctx, seq * n_ctx + first);

            std::vector<std::thread> threads;
            threads.reserve(N_WORKERS);
            for (int w = 0; w < N_WORKERS; ++w) {
                threads.emplace_back([&, w]() {
                    double * acc = worker_sum[w].data();
                    double * tmp = worker_tmp[w].data();
                    for (int32_t r = w; r < rows_per_chunk; r += N_WORKERS) {
                        const float * row = all_logits + (size_t) r * (size_t) n_vocab;
                        double max_l = -std::numeric_limits<double>::infinity();
                        for (int32_t v = 0; v < n_vocab; ++v) {
                            const double lv = (double) row[v];
                            if (lv > max_l) max_l = lv;
                        }
                        double sum_e = 0.0;
                        for (int32_t v = 0; v < n_vocab; ++v) {
                            const double ev = std::exp((double) row[v] - max_l);
                            tmp[v] = ev;
                            sum_e += ev;
                        }
                        const double inv = 1.0 / sum_e;
                        for (int32_t v = 0; v < n_vocab; ++v) {
                            acc[v] += tmp[v] * inv;
                        }
                    }
                });
            }
            for (auto & th : threads) {
                th.join();
            }
            total_rows += rows_per_chunk;
        }
    }

    // Deterministic reduction across fixed worker order 0..N_WORKERS-1
    std::vector<double> mean_prob((size_t) n_vocab, 0.0);
    const double inv_rows = 1.0 / (double) total_rows;
    double check_sum = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        double s = 0.0;
        for (int w = 0; w < N_WORKERS; ++w) {
            s += worker_sum[w][(size_t) v];
        }
        const double mp = s * inv_rows;
        mean_prob[(size_t) v] = mp;
        check_sum += mp;
    }

    std::ofstream out(params.logits_file.c_str(), std::ios::binary);
    if (!out.is_open()) {
        LOG_ERR("%s: failed to open output %s\n", __func__, params.logits_file.c_str());
        return 1;
    }
    out.write("EXACTF64", 8);
    out.write(reinterpret_cast<const char *>(&n_ctx), sizeof(n_ctx));
    out.write(reinterpret_cast<const char *>(&n_vocab), sizeof(n_vocab));
    out.write(reinterpret_cast<const char *>(&n_chunk), sizeof(n_chunk));
    out.write(reinterpret_cast<const char *>(&total_rows), sizeof(total_rows));
    out.write(reinterpret_cast<const char *>(tokens.data()), (size_t) n_chunk * (size_t) n_ctx * sizeof(llama_token));
    out.write(reinterpret_cast<const char *>(mean_prob.data()), (size_t) n_vocab * sizeof(double));
    out.flush();
    if (!out.good()) {
        LOG_ERR("%s: write error on %s\n", __func__, params.logits_file.c_str());
        return 1;
    }

    LOG_INF("EXACTF64 done: chunks=%d rows=%d vocab=%d full_sum=%.15f\n", n_chunk, total_rows, n_vocab, check_sum);
    llama_backend_free();
    return 0;
}
