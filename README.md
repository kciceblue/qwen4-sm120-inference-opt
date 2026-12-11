# Qwen4-35B-A3B SM120a Inference Optimization & Multi-Agent Verification

Single-GPU Blackwell (**RTX 5090 32 GiB / SM120a**) serving optimization for `Qwen4-35B-A3B` in `llama.cpp`, taking single-stream decoding from **~300–330 tok/s** (baseline `UD-IQ4_XS` + MTP) and **429–448 tok/s** (R4) to **502.6–524.3 tok/s** (R5 live gateway & isolated suites, with default thinking enabled) while preserving **294,912-token (288 Ki)** context, **F16 K/V cache**, **Q8_0 multimodal projector**, untouched target weights, and **zero quality degradation** across 9 pre-registered validation gates.

This repository documents two coupled engineering contributions:
1. **Systems & CUDA Optimization (`llama.cpp` SM120a):** Precision-preserving `HQ-D4` quantization, DFlash2 speculative decoding with a decoupled `Q3_K` compact 131K draft vocabulary, and 32-file (`+5,013 / -447`) lossless SM120a CUDA kernel fusions verified down to `cuobjdump --dump-sass`.
2. **Multi-Agent Producer–Auditor Verification Workflow:** A structured **7-round cross-model adversarial review loop** separating the optimizing agent from an independent read-only auditing agent and deterministic C++/Python/NVML/SASS oracles—catching real CUDA race conditions, PDL memory-ordering hazards, `uint16` calibration truncation, and stdlib evaluation leakage before production cutover.

---

## Architecture

### 1. Three-Layer Single-GPU Inference Stack

```mermaid
flowchart LR
    A["Client Request<br/>(OpenAI / Anthropic API)"] --> B["Local Model Gateway<br/>(Lazy Load, 288 Ki Context, 48 GiB Host Cache)"]
    B --> C["DFlash2 Compact Draft<br/>(IQ4_NL Body + 131K Q3_K LM Head)"]
    C -->|"5 Draft Proposals"| D["Target Verification<br/>(Qwen4-35B-A3B HQ-D4, Exact 248,320 Vocab)"]
    D -->|"SM120a Fused Graph"| E["CUDA Kernels<br/>(HC-Up MMA, L2-Coherent Split-K, Fused GDN/SSM, Batched H2D)"]
    E -->|"Exact Rejection Sampling"| F["Verified Output Stream<br/>(502.6–524.3 tok/s, <= 30.9 GiB VRAM)"]
```

### 2. Cross-Model Producer–Auditor Engineering Loop

```mermaid
flowchart TD
    P["Producer Agent<br/>(CUDA Kernels, Quantization, Build & Eval Runner)"] -->|"Frozen Commit + Candidate Patch + Receipts"| H["Deterministic Oracles<br/>(6,144-Pair Bootstrap, SASS Check, 40 Hz NVML, 8-Gram Leakage)"]
    H --> A["Independent Auditor Agent<br/>(Read-Only Cross-Model Review + Custom Reproducers)"]
    A -->|"FAIL + Line-Cited Defect / Reproducer"| P
    A -->|"All Production Gates Verified"| S["Owner Stopping-Line Review<br/>(Freeze Release + Atomic Rollback Drill)"]
```

---

## End-to-End Benchmarks & Quality Gates

Hardware: Single NVIDIA GeForce RTX 5090 (32 GiB / `32,607 MiB` VRAM, SM120a, CUDA 13.4.92), Ryzen 9 9950X3D, 96 GiB DDR5, Linux. Configuration: `--parallel 1`, `294,912`-token context, `F16` K/V cache, `Q8_0` mmproj, 48 GiB host prompt cache, default thinking enabled (`temp=1.0`, `top_p=0.95`, `top_k=20`).

### Throughput Evolution (Single-Stream Decode)

| Stage / Configuration | Target Weights | Context / KV | Throughput (tok/s) | Key Gain Driver |
|---|---|---|---:|---|
| Stock `UD-IQ4_XS` + MTP (Pre-opt) | Unsloth `UD-IQ4_XS` | 600K Q8 KV | `~300–330` | Baseline (`hc_up=Q6_K` missed fusion) |
| B5.1 Baseline (`UD-IQ4_XS` + DFlash2) | Unsloth `UD-IQ4_XS` | 256K F16 KV | `533.9` *(short 8-task)* | DFlash2 speculative decoding (`6.17 ms/step`) |
| B6.4 (`HQ-D4` + Decoupled `Q3_K` Head) | `HQ-D4` (100% D4 layout) | 256K F16 KV | `562.3–575.3` *(8-task)* | `-190 MiB/step` draft head + 100% D4 HC/MMVQ fusions (`5.47 ms/step`) |
| R4 Serving Baseline (288 Ki, thinking) | `HQ-D4` + 248K `Q3_K` draft | 294K F16 KV | `429.2–447.9` *(6 suites)* | Full 294K serving profile + thinking traces |
| **R5 Production (`f2a55999b`)** | **`HQ-D4` + Clean131K draft** | **294K F16 KV** | **`502.6–524.3` *(6 suites)*** | **+16.85% to +18.41% over R4 (`4.35–4.42 ms/round`)** |

### Audited R5 Suite Breakdown (All 6 Suites > 500 tok/s)

| Suite (Single-Stream, Default Thinking) | Order | Reqs / Arm | R4 Decode | **R5 Decode** | Speedup (95% Topic CI) | R5 ms / rnd | R5 tok / rnd |
|---|---|---:|---:|---:|---:|---:|---:|
| Isolated `daily` (288 tok) | AB | 32 | 447.05 | **524.05** | **+17.22%** `[+13.65%, +20.53%]` | 4.36 | 2.291 |
| Isolated `novel` (288 tok) | BA | 32 | 447.87 | **523.61** | **+16.91%** `[+13.34%, +20.25%]` | 4.37 | 2.295 |
| Isolated `full` (4096 tok) | AB | 16 | 429.18 | **506.51** | **+18.02%** `[+16.40%, +19.86%]` | 4.35 | 2.206 |
| Isolated `novel-full` (4096 tok) | BA | 16 | 430.15 | **502.62** | **+16.85%** `[+14.68%, +19.60%]` | 4.42 | 2.225 |
| Live Gateway `short` (288 tok) | R4→R5 | 32 | 447.23 | **524.26** | **+17.22%** `[+14.55%, +20.06%]` | 4.36 | 2.291 |
| Live Gateway `full` (4096 tok) | R4→R5 | 16 | 431.42 | **510.85** | **+18.41%** `[+16.46%, +20.68%]` | 4.35 | 2.223 |

### Pre-Registered Quality, Memory & Reliability Gates (9/9 PASS)

| Gate | Requirement | Audited R5 Result |
|---|---|---|
| Exact Target Logits (`b=512 / b=1 / b=4`) | Bit-identical encoded rows vs R4 | `6,127/6,127` (`b=512`), `255/255` (`b=1`), `255/255` (`b=4`), `16/16` dense/sparse boundary, `3/3` cache boundary (`0.0` diff) |
| Draft-Disabled Full Parity (`nodraft_exact768`) | `768/768` exact full output | **768/768** exact (`answer + reasoning + completion_tokens`, `0` flips) |
| Compact Draft Isolation (`compact_draft_iso1024`) | `\|diff\| <= 0.50 pp`, `p >= 0.20` | **489 == 489** (`0.000 pp`, `0` grade flips, `p = 1.0`) across R5+248K vs R5+Clean131K |
| Pre-Registered Holdout (`6,144` paired reqs/arm) | `diff >= -0.25 pp`, `u95 <= 1.00 pp`, `u99 <= 1.50 pp` | **+0.667 pp** vs R4 mean (`2,584` vs `2,543.0`), `u95 = 0.187 pp`, `u99 = 0.545 pp` (5.48× tighter than R4 self-repeat noise) |
| Graph-Fusion C++ Suite (`28` outputs) | Exact vs unfused CUDA & CPU | **28/28 PASS** (`max\|fused-unfused\| = 0.000e+00`) |
| Clean131K Calibration Leakage | Full `float64` softmax, `0` eval overlap | `99.74%` chat / `99.96%` technical held-out mass; **0 overlapping 8-grams** across `2,616` eval files |
| Long-Context Host Cache Restore | >= 256K tokens A→B→A restore | `269,017` → `6,638` → `269,071` (**269,052 cached** tokens reused, exact needle recall) |
| Continuous 40 Hz NVML VRAM Trace | `< 32,607 MiB` across all 8 live phases | **30,290 MiB** backend / **30,873 MiB** board peak (`1,734 MiB` min free, `4,179` samples, `0` errors) |
| Packaging & Atomic Rollback | `$ORIGIN`-only ELFs + live drill | 11/11 `$ORIGIN` ELFs verified (`LD_LIBRARY_PATH` unset); live `R5 → R4 → R5` reload verified |

---

## Key Engineering Trade-Offs & Lessons Learned

- **Keep target weights and rejection sampling untouched; compress the draft path and fuse kernels instead.** Dropping Hyper-Connections (`hc_*`) and `attn/ssm_out` from `Q8_0` to `IQ4_NL` inflated mean KLD by `+0.034` (60% of total quantization error). Keeping dense/HC/attention/router tensors in `Q8_0` while enforcing 100% unified `D4` MMQ layout kept `PPL(Q)/PPL(Q8) = 0.9915` and matched or beat `UD-IQ4_XS` on 99th-percentile KLD (`0.753` vs `0.791`) while unlocking 80/80 fusion hits.
- **Disassemble SM120a SASS; do not trust C++ source alone under CUDA PDL.** On Blackwell (`sm_120a`), combining Programmatic Dependent Launch (PDL) with `__restrict__` allowed the compiler to emit `LDG.E.CONSTANT` and prefetch mutable activation/state loads before `ACQBULK`. Every PDL kernel was gated via `cuobjdump --dump-sass` (`ACQBULK < LDG < STG`, `0` `LDG.E.CONSTANT` on dynamic inputs, and native `STG.E.STRONG.GPU` / `LDG.E.STRONG.GPU` in L2-coherent deterministic split-K).
- **Six `nsys`-falsified optimizations were explicitly reverted.** Larger SMEM weight staging in `dsv4_hc_up_pre_gated_v8` (`430–503 us` vs `424 us` register-direct), `topk_moe` 1-row/block (`265 us` vs `215 us`), `--spec-draft-n-max 7` (`+10.4%` step time hurting low-AL daily chat), and three custom matmul variants regressed on SM120a and were backed out before release.
- **Independent adversarial auditing catches silent regressions that self-review misses.** Separating optimization from a read-only cross-model auditor over 7 rounds uncovered a `Q8_0` dot-product precision bug masked by R4 atomic-reduction variance, split-K scratch races across streams, `uint16` calibration clamping swapping 59 vocab IDs, and dedented Python stdlib (`calendar.py`) leakage into calibration data.
- **Set an explicit engineering stopping line.** After Round 7 passed every production gate (speed, quality, SM120a SASS, zero leakage, VRAM, rollback) and left only synthetic overlapping-snapshot GGML graphs that also failed on baseline R4, production R5 was frozen at `f2a55999b` while the Round 8 alias fix was preserved cleanly in git.

---

## Repository Contents

| Path | Description |
|---|---|
| [`docs/optimization-notes.md`](docs/optimization-notes.md) | Complete technical notes: `HQ-D4` 20-chunk KLD ablation matrix, DFlash2 `Q3_K` head & Clean131K `float64` calibration, SM120a CUDA kernel fusions, SASS checks, and reverted negative experiments. |
| [`docs/multi-agent-workflow.md`](docs/multi-agent-workflow.md) | Cross-model Producer–Auditor architecture, deterministic verification contract, and full Round 1 → Round 7 defect ledger. |
| [`patches/qwen4-r5-sm120.patch`](patches/qwen4-r5-sm120.patch) | Frozen R5 `llama.cpp` patch (`32 files, +5,013 / -447`) against base commit [`027b85b47555`](patches/base-commit.txt). |
| [`scripts/build-qwen4-r5.sh`](scripts/build-qwen4-r5.sh) | Reproducible offline CMake/Ninja SM120a build script producing relocatable `$ORIGIN` binaries. |
| [`scripts/quantize-hq-d4.sh`](scripts/quantize-hq-d4.sh) | Reproducible `HQ-D4` mixed-precision quantization recipe (100% D4 layout). |
| [`scripts/build-dflash2-headq3k.py`](scripts/build-dflash2-headq3k.py) | Decoupled `Q3_K` LM-head DFlash2 draft GGUF builder. |
| [`scripts/exact_prob_mass.cpp`](scripts/exact_prob_mass.cpp) | Full-248,320-vocab uncensored `float64` softmax probability accumulator for compact draft vocabulary calibration. |

---

## Reproducibility

```bash
# 1. Build relocatable SM120a binaries from an isolated detached worktree
LLAMA_REPO=/path/to/llama.cpp \
CUDA_TOOLKIT_ROOT=/usr/local/cuda \
INSTALL=1 \
  bash scripts/build-qwen4-r5.sh

# 2. Quantize Qwen4-35B-A3B Q8_0 source into HQ-D4 (100% D4 MMQ layout)
BIN_DIR=./out/qwen4-r5 \
MODELS_DIR=/path/to/qwen4-35b-a3b \
  bash scripts/quantize-hq-d4.sh

# 3. Build decoupled Q3_K-head DFlash2 draft GGUF
python3 scripts/build-dflash2-headq3k.py \
  --llama-repo /path/to/llama.cpp \
  --bin-dir ./out/qwen4-r5 \
  --draft-q8 /path/to/dflash2-Qwen4-35B-A3B-Q8_0.gguf \
  --src-q8-shard /path/to/Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf \
  --out /path/to/dflash2-Qwen4-35B-A3B-Fast-IQ4NL-HeadQ3K.gguf
```

Model weights, evaluation corpora, and host-specific serving configs are intentionally excluded from this repository.

## License

MIT — see [`LICENSE`](LICENSE).
