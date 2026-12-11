# Qwen4-35B-A3B SM120a Optimization Notes

Engineering record covering the two-stage optimization of `Qwen4-35B-A3B` on a single NVIDIA RTX 5090 (32 GiB VRAM, Blackwell `sm_120a`, CUDA 13.4.92):

- **Stage 1 (Quantization + Decoupled Draft Head + Core Fusions):** Designed `HQ-D4` quantization, decoupled `Q3_K` DFlash2 draft LM head, and initial CUDA kernel fusions (`562–575 tok/s` on 8-task short benchmarks, `971 GB/s` effective end-to-end HBM bandwidth).
- **Stage 2 (R4 → R5 Production Serving at 294K Context):** Added Clean131K `float64`-calibrated draft vocabulary, packed `Q8_0` 64×16 MMA HC-up kernel, L2-coherent deterministic `split_k_grid` reduction, dual-stream MoE overlap, 52-node selector fusion, batched H2D scatter, `$ORIGIN` self-contained packaging, and SM120a SASS verification—lifting 294K-context default-thinking production throughput from **429.2–447.9 tok/s (R4)** to **502.6–524.3 tok/s (R5)**.

---

## 1. Precision-Preserving Quantization (`HQ-D4`)

### Key Structural Findings

1. **Importance-Matrix Coverage Blind Spots:** The widely used Unsloth imatrix (`632` entries, `93` chunks) covers `blk.*` linear layers but omits `output.weight`, `token_embd.weight`, `output_hc_down.weight`, and `output_hc_up.weight`. Keeping `token_embd` and `output_hc_*` at `Q8_0` and `output.weight` at `Q6_K` prevents uncalibrated low-bit degradation on unmeasured tensors.
2. **Hyper-Connections (`hc_*`) and `attn/ssm_out` Dominate KLD Sensitivity:** Qwen4's 4-stream residual Hyper-Connections compound error multiplicatively across 80 mixing sites. Dropping `hc_*` and `attn/ssm_out` from `Q8_0` to `IQ4_NL` (`Champ4` ablation) drove Mean KLD from `0.0560` to `0.0902` (`+0.034`, accounting for ~60% of total quantization error).
3. **100% Unified `MMQ_Q8_1_DS_LAYOUT_D4` Layout:** Restricting every quantized tensor to `D4`-compatible formats (`Q8_0`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `Q3_K`) eliminates `DS4` (`Q4_K`/`Q5_K`) quantization-cache mismatches in `mmq_few`.
4. **Fusion Whitelist Alignment:** The fused `dsv4_hc_up_pre_gated` kernel supports `Q8_0 / IQ4_XS / IQ4_NL / Q4_0 / Q4_K` (not `Q6_K`). Stock Unsloth `UD-IQ4_XS` quantized `hc_*_up` to `Q6_K`, missing fusion on all 80 layers (`+0.67 ms/step`). Promoting `hc_*_up` to `Q8_0` simultaneously improved fidelity and achieved 80/80 fusion hits.

### 20-Chunk KLD × Latency Ablation Matrix (`F16` KV vs `Q8_0` Reference)

| Candidate | Core Tensor Allocation | Size (MiB) | Mean KLD | 99% KLD | PPL Ratio | Same Top-1 | Step Time (`nmax=5`) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `UD-IQ4_XS` (Stock) | `hc_up=Q6_K` (missed fusion), `ffn_down_exps=Q4_K (DS4)` | 30,552 | 0.0508 | 0.791 | 0.9923 | 93.96% | 6.17 ms | Quality baseline; misses D4/HC fusion |
| `Ultra-IQ4XS` *(discarded)* | All `IQ4_XS` + `output=IQ4_NL` | 28,800 | 0.1114 | 1.397 | 1.0375 | 90.71% | 5.33 ms | Rejected: KLD doubled, PPL `+3.75%` |
| `C4_UpperBound` | All `IQ4_NL` exps + `Q8_0` output + `F32` router + `BF16` indexer | — | 0.0497 | 0.729 | 0.9925 | 93.41% | 6.10 ms | Proves `Q8_0` router/indexer + `Q6_K` output costs `< 0.001` KLD |
| `Champ3_UltraLowKLD` | `HQ-D4` + `attn_qkv_gate=Q6_K` + all `ffn_*_exps=IQ4_NL` | 30,843 | 0.0517 | 0.689 | 0.9890 | 93.45% | 5.70 ms | Lowest 99% KLD, but `-830 MiB` VRAM margin & `+0.20 ms` |
| **`HQ-D4` (Shipped)** | **`Q8_0` dense/HC/Attn/GDN/Shexp/router + `Q6_K` output + `IQ4_NL` `qkv_gate`/`ffn_down_exps` + `IQ4_XS` `gate/up_exps`** | **30,017** | **0.0560** | **0.753** | **0.9915** | **93.92%** | **5.47 ms** | **Pareto optimal: matches UD Top-1, beats UD 99% KLD, 3.6+ GiB headroom** |
| `Champ1_AllNL_Fused` | All `IQ4_NL` exps + `shexp_{gate,up}=IQ4_NL` | 30,654 | 0.0579 | 0.824 | 0.9900 | 93.65% | — | Strictly dominated by `HQ-D4` |
| `Champ5_Optimal_D4` | `HQ-D4` with `ffn_{gate,up}_shexp=IQ4_XS` | 29,974 | 0.0593 | ~0.77 | 0.9919 | 93.14% | 5.41 ms | Only `-0.06 ms` for `-0.78%` Top-1 loss; rejected |
| `Champ4_Fast_D4` | Boundary `Q8_0` + middle `hc_*`/`attn`/`ssm_out=IQ4_NL` | 29,604 | 0.0902 | — | 1.0129 | 91.55% | 5.27 ms | Confirms `hc_*` + `attn/ssm` cannot drop to 4-bit |

**Physical Bandwidth Ledger (Stage 1):** `HQ-D4` reads `+565 MiB/step` more high-precision weights than the discarded lossy `Ultra-IQ4XS` (`~5.31 GB/step` total HBM read; theoretical floor `+0.38–0.40 ms/step` on RTX 5090 sustained `1.4–1.5 TB/s`). Decoupling the DFlash2 draft LM head (`-190 MiB/step`) and fusing SM120a kernels recovered `0.28–0.31 ms/step`, achieving **`971 GB/s` end-to-end effective bandwidth** including ~1,000 kernel launches, GDN recurrence, MoE routing, FlashAttention, and sampling.

---

## 2. DFlash2 Speculative Decoding: Decoupled `Q3_K` Head → Clean131K Compact Vocab

### Step A: Decoupling the Draft LM Head (`-190 MiB/step`)

When `dflash.cpp` finds an `output.weight` tensor inside the draft GGUF, it uses an independent LM head during draft steps instead of reading the target model's `398 MiB` `Q6_K` head. Target verification still uses the untouched target `Q6_K` head (`0.000%` impact on target rejection sampling).

Because the anchor token is stripped before computing draft logits, the draft LM head executes at `ncols = 5`. On SM120a, `mmq_few` triggers Tensor Core paths at `min_ncols`: `Q3_K = 3`, `IQ4_NL = 4`, `IQ3_S = 5`, `IQ4_XS = 6`:

| Draft Head Configuration | Head Size & Layout | 8-Task Avg AL | Step Time | Outcome |
|---|---|---:|---:|---|
| Shared Target `Q6_K` Head | `398 MiB` (`D4`) | 3.19 | 5.69 ms | Wastes `190 MiB/step` HBM traffic |
| Standalone `IQ4_NL` Head | `272.8 MiB` (`D4`) | 3.18 | 5.59 ms | Suboptimal bandwidth |
| Standalone `IQ3_S` Head | `208.4 MiB` (`D4`) | 3.08 | 5.59 ms | Acceptance length drops |
| **Standalone `Q3_K` Head (R4)** | **`208.4 MiB` (`D4`)** | **3.22** | **5.47 ms** | **Saves `190 MiB/step` with highest AL** |

### Step B: Unbiased `float64` Clean131K Compact Draft Vocabulary (R5)

To push full-294K default-thinking throughput past `500 tok/s`, R5 trims the draft model's LM head from `248,320` rows to `131,072` rows (`dflash2-Qwen4-35B-A3B-R5-Clean131K.gguf`, `413.3 MB`), running top-k directly on compact `d2t` logits and remapping candidate IDs while leaving full `248,320`-vocab target rejection sampling strictly intact (out-of-map tokens receive `q = 0`).

Two subtle calibration bugs caught during adversarial auditing shaped the final pipeline:
1. **Eliminated `uint16` Truncation Bias:** `llama-perplexity`'s default quantized logit export clips probabilities below its floor and renormalizes—which swapped **59 of 131,072** selected token IDs. Replaced with [`scripts/exact_prob_mass.cpp`](../scripts/exact_prob_mass.cpp) computing full `248,320`-way `float64` softmax over `41,565` calibration positions (`mean_full_vocab_prob_sum = 1.000000000000`).
2. **Eliminated Stdlib Evaluation Leakage:** Round 4 caught a dedented 169-token span from Python's `calendar.py` shared between technical calibration and boundary test fixtures. All shared stdlib files were excluded and verified via an exhaustive normalized 8-gram scan across **2,616 evaluation files** (`1,735,240` eval 8-grams vs `53,522` calibration 8-grams: **`0` overlap**).
3. **Final Post-Substitution Coverage (including all 33 Qwen4 control tokens):**
   - `chat-val`: **99.740218%** (vs naive prefix `99.050549%`)
   - `technical-val`: **99.961316%** (vs naive prefix `99.840503%`)
   - Raw `Q3_K` rows are sliced verbatim (zero requantization), verified byte-for-byte identical across independent repacks.
   - Controlled isolation (`1,024` paired requests, R5+248K vs R5+Clean131K): **489 == 489 passes (`0.000 pp`, `0` grade flips, `p = 1.0`)**.

---

## 3. SM120a CUDA Kernels, Graph Fusions & SASS Verification

The frozen R5 patch ([`patches/qwen4-r5-sm120.patch`](../patches/qwen4-r5-sm120.patch), `32 files, +5,013 / -447`) leaves `common/sampling.cpp` and target weights untouched and focuses on kernel/graph overhead:

| Subsystem | Key Optimizations | Correctness / SASS Invariant |
|---|---|---|
| **MMQ-Few & Deterministic Split-K** (`mmq-few.cu`) | Full 32-element `Q8_0` integer dot products (`d4`, `pair`, `triple`, `1-stage K=2048`), `IQ4_NL` fused SwiGLU/QKV sibling launches; 4-slot per-context scratch ring buffer replacing non-deterministic float `atomicAdd` | `cuobjdump` verified `10/10` `split_k_grid` specializations emit native SM120a **`STG.E.STRONG.GPU` / `LDG.E.STRONG.GPU`** + **`ATOMG.E.ADD` / `ATOMG.E.EXCH`** + **`MEMBAR.SC.GPU`**; `decode_b5` self-repeat jumped from `6/2,040` (R4) to **`2,040/2,040`** (R5) |
| **Hyper-Connections & MoE** (`dsv4-hc.cu`, `qwen4-hc-up-mma.cuh`, `qwen4-moe-stream.cuh`, `mmvq.cu`) | Packed `Q8_0` 64×16 MMA `hc_up` with inline `mmq_few` D4 cache write (`quantize_mmq_few_q8_1` launches cut `191.9x → 86.5x`), mega-fused `moe_shexp_hc_post_rms_norm`, direct-F32 8-row MoE `IQ4_NL` down kernel, dual-stream MoE overlap, `uint4` coalesced `small_k2048`/`glu_k2048` | Strict 16-byte base-address/stride checks; `0` `LDG.E.CONSTANT` on mutable activation inputs in `moe_weighted_reduction_f32[_v4]` and `ssm_conv_replay_silu_d4_f32` |
| **GDN / SSM & DFlash2 Selector** (`gated_delta_net.cu`, `ssm-conv.cu`, `fusion.cu`) | Fused `ssm_conv_replay_silu_d4_f32`, fused GDN gate+beta+state replay, 52-node DFlash2 selector scoring & lattice packing fused into 1 kernel (`-30 us/round`) | `24/24` `gated_delta_net_cuda` specializations and `ggml_cuda_scatter_h2d_kernel` verified in SASS: **`ACQBULK` strictly precedes first `LDG`**; explicit rejection of scaled matmuls, strided aliasing, and non-sole-consumer snapshot tails (`28/28` C++ graph regression tests bit-exact, `max diff = 0.000e+00`) |
| **Graph Scheduling & Packaging** (`ggml-cuda.cu`, `llama-context.cpp`) | Batched H2D scatter (`<= 4 KiB`), exponential cache-safe CUDA graph chunking (`48 → 160 → 640`), early inject events, `$ORIGIN`-only ELF `RUNPATH`s | `352/352` offline Ninja build steps (`0` compiler warnings, `0` network fetches); 11/11 staged ELFs resolve cleanly with `LD_LIBRARY_PATH` unset |

---

## 4. Negative Results Explicitly Falsified & Reverted (`nsys` on SM120a)

Every candidate optimization was profiled with Nsight Systems (`nsys`) and paired end-to-end runs on RTX 5090 (170 SMs). The following six ideas measured negative and were reverted:

1. **Legacy `q8_1`-path `mul_mat_q8_0_q8_1_k512`:** `226.8 us` vs stock `mul_mat_vec_q` `96.3 us` (replaced by direct-F32 coalesced `mul_mat_q8_0_f32_k512`, which cut `mul_mat_vec_q` `299 → 109 us` and eliminated 40 `quantize_q8_1` launches/step).
2. **`mul_mat_q8_0_mmq_few_d4_small_k2048`:** `238.8 us` vs `mmq_few` `80 us`.
3. **256-thread / SMEM weight-staging in `dsv4_hc_up_pre_gated_v8`:** `430–503 us` vs `424 us` register-direct (reverting immediately saved `50–80 us/step` end-to-end).
4. **`topk_moe_cuda` with `rows_per_block = 1`:** `265 us` vs `215 us` at 8 rows/block.
5. **Blanket removal of `__restrict__` in `dsv4-hc.cu`:** Doubled `shexp_gate_sigmoid_mul_add_f32` (`90 → 228 us`) and `dsv4_hc_post_rms_norm_f32` (`170 → 296 us`). Targeted removal only on dynamic PDL pointers preserved speed while fixing SASS ordering.
6. **`--spec-draft-n-max 7` (full DFlash2 `block_size=8`):** Increased average acceptance length (`3.15 → 3.49`), but increased step time `+10.4%` (`5.47 → 6.04 ms`), making everyday lower-AL chat slower overall. Production retained `n_max = 5`.
