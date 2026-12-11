# Multi-Agent Producer–Auditor Workflow for Systems & ML Optimization

## Problem Statement

When a single coding agent optimizes low-level CUDA kernels, quantization recipes, and serving stacks—and then writes its own verification scripts and release report—three predictable failure modes emerge:

1. **Confirmation bias in benchmarks:** Reporting pooled short-prompt wins while missing longer full-completion regressions, or evaluating against small-sample seeds masked by baseline atomic-reduction noise.
2. **Source-level illusions vs compiled hardware reality:** C++ code that looks synchronized can compile to reordered SM120a SASS under CUDA Programmatic Dependent Launch (PDL) and `__restrict__`.
3. **Hidden evaluation contamination and packaging drift:** Calibration corpora accidentally sharing dedented stdlib modules with test fixtures, or staged binaries silently resolving shared libraries from the mutable build tree via absolute `RUNPATH`s.

To eliminate self-grading blind spots during the Qwen4-35B-A3B R5 push (`429–448 → 502–524 tok/s`), we designed a **cross-model Producer–Auditor loop** anchored by deterministic verification oracles.

---

## Role Separation & Contract Architecture

```mermaid
sequenceDiagram
    participant Owner as Human Owner
    participant Prod as Producer Agent (Optimizer)
    participant Oracles as Deterministic Harness (C++ / Python / NVML / SASS)
    participant Audit as Independent Auditor Agent (Cross-Model, Read-Only)

    Owner->>Prod: Define hard invariants (294K ctx, >=500 tok/s, zero quality loss, <32 GiB VRAM, rollback)
    loop Adversarial Audit Rounds (1..7)
        Prod->>Oracles: Freeze commit, stage $ORIGIN bundle, run pre-registered suites & capture receipts
        Oracles-->>Audit: Raw JSONL streams, SHA-256 manifests, binary ELFs, 40 Hz NVML CSV, source patch
        Audit->>Audit: Independent replay (re-grade raw JSONL, cuobjdump SASS, write custom GGML reproducers)
        Audit-->>Owner: Binary Verdict (PASS / FAIL) + Line-Cited Defect Report
        Audit-->>Prod: Blocking defects + executable reproducers
        Prod->>Prod: Root-cause fix + new regression test + re-freeze commit
    end
    Owner->>Owner: Apply Stopping-Line Criterion (Accept Production R5, Preserve Synthetic Edge Fix in Git)
```

### Design Invariants of the Workflow

1. **Strict Read-Only Isolation for the Auditor:** The auditing agent (running on a distinct frontier model family) had **zero write access** to the source tree or serving registry and was forbidden from starting/restarting production daemons. Every audit claim had to cite exact file paths, line numbers, SHA-256 digests, or an executable standalone reproducer.
2. **Pre-Registered Acceptance Contracts:** Before executing the final holdout (`6,144` paired requests/arm across `512` distinct prompts × `12` fresh seeds), the evaluation script SHA-256 and exact statistical gates (`mean_diff >= -0.25 pp`, clustered `u95 <= 1.00 pp`, `u99 <= 1.50 pp`, per-domain Bonferroni `p >= 0.01`, `nodraft_exact768`, `compact_draft_iso1024`) were committed to an immutable `preregistration.json`.
3. **Independent Re-Computation from Raw Logs:** The auditor never trusted summary tables in `REPORT.md`. It independently re-parsed raw `.jsonl` streams to recompute pooled decode throughput, re-graded raw answer strings from scratch, re-hashed every binary/weight artifact, re-packed the compact draft GGUF in memory, and disassembled all 153 `sm_120a` cubins in `libggml-cuda.so` via `cuobjdump --dump-sass`.
4. **Deterministic Oracles Over LLM Judges:** Quality parity, graph-fusion correctness, vocabulary leakage, VRAM headroom, and binary relocatability were enforced exclusively by deterministic scripts and C++ test harnesses—never subjective LLM self-grading.

---

## 7-Round Adversarial Audit Ledger (What the Loop Actually Caught)

Every round below was an actual independent audit pass against a frozen candidate build:

| Round | Candidate Commit | Auditor Verdict | Critical Defects Caught by Independent Auditor | Root-Cause Fix Verified in Subsequent Round |
|---|---|---|---|---|
| **Round 1** | `78cb9c7cc` | **FAIL** | 1. Strict quality dropped `252 → 236/512` (`7.81 pp` upper99 bound) & `decode_b5` drifted (`65/2,040` top-1 flips).<br>2. **4 CUDA defects:** split-K 2-slot global scratch race across streams; `mmq_few` buffer UAF inside captured CUDA graphs; PDL scatter missing wait; `__restrict__` emitting read-only loads on mutable activations; unaligned `float4` router loads.<br>3. Post-HTTP VRAM polling missed transient prefill/capture spikes.<br>4. Absolute ELF `RUNPATH`s pointed back to the mutable build tree; rollback drill unexecuted. | Moved split-K scratch per-context with 4 fixed pre-capture slots; repaired `Q8_0` full 32-elem integer dot product; switched to nominal 40 Hz continuous NVML monitor; built `$ORIGIN`-only ELFs; executed live `R5 → R4 → R5` rollback drill. |
| **Round 2** | `aa0fd5c51` | **FAIL** | 1. Disassembly (`cuobjdump`) caught **78 `LDG.E.CONSTANT` instructions** still present in scalar `moe_weighted_reduction_f32` fallback.<br>2. Standalone shared-expert matcher admitted a valid `4 mod 16`-byte-aligned GGML F32 view into `float4` loads.<br>3. Split-K counter init used default-stream `cudaMemset` unsynchronized with GGML's non-blocking stream 0.<br>4. Build receipt logged wrong `nvcc` version (`13.1` vs actual `13.4.92`); `atomic_switch_profile` lacked lost-response compensation. | Removed `__restrict__` on dynamic scalar MoE reduction (`0` `LDG.E.CONSTANT` verified in SASS); added 16-byte base-address guards; moved split-K init to `cudaMemsetAsync(..., s0)`; fixed build-receipt capture and compensating reload on lost response. |
| **Round 3** | `1793aca85` | **FAIL** | 1. **SASS caught 16 GDN state `LDG` loads (`0x0250–0x03b0`) executing before `ACQBULK` (`0x03d0`)** on 1-token `S_v=128` path.<br>2. DFlash2 selector fusion checked `PAD` output shape while ignoring padding side/mode.<br>3. Clean build fetched mutable `latest` web UI assets (non-reproducible offline build).<br>4. Post-fix holdout reused earlier JSON prompts without an immutable pre-registration record. | Enforced `ACQBULK` before all `LDG` across all 24 GDN specializations (verified in SASS); validated all 9 `PAD` parameters; built strictly offline (`-DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF`, `0` fetches); added SHA-256-pinned `preregistration.json`. |
| **Round 4** | `90aee983e` | **FAIL** | 1. **Caught subtle eval leakage:** Dedented 169-token span from Python stdlib `calendar.py` (`TextCalendar.formatyear`) appeared in both technical calibration and boundary eval fixtures (invisible to naive 64-token overlap checks!).<br>2. Two GGML graph matcher bugs: DFlash2 selector hardcoded 16-element stride on strided candidate views; `ADD(conv, conv)` read a skipped intermediate as an external residual.<br>3. 6-prompt holdout still left `1.03 pp` 95% upper loss bound. | Excluded all shared stdlib sources and added normalized 8-gram zero-leakage gate across `2,616` eval files; fixed strided view and residual-aliasing matchers; upgraded holdout to `512` distinct prompts × `12` fresh seeds (`6,144` paired reqs/arm). |
| **Round 5** | `eb7e581f6` | **FAIL** | 1. **Independent calibration replay caught `uint16` truncation bias:** Exporting target logits through `llama-perplexity`'s quantized floor replaced **59 of 131,072** selected draft vocab IDs.<br>2. Two more synthetic GGML graph bugs (weighted RMS self-gating; SSM `hist_dst` aliasing conv taps).<br>3. Report-accuracy catch: SM120a PTX emitted `st.global.cg` / `ld.global.cg`, but SM120a SASS lowers those to `STG.E.STRONG.GPU` / `LDG.E.STRONG.GPU` (not literal `.CG` SASS mnemonics). | Built [`scripts/exact_prob_mass.cpp`](../scripts/exact_prob_mass.cpp) for uncensored `float64` full-248,320 softmax (`full_sum = 1.0`); fixed both RMS self-gate and SSM history aliasing; corrected SASS documentation to exact `STG.E.STRONG.GPU` mnemonics. |
| **Round 6** | `0aa8c4339` | **FAIL** | 1. Auditor constructed a scaled-matmul DFlash2 selector graph returning `1` instead of `2` (matcher omitted scale check) plus 5 legacy graph-edge cases shared with baseline R4.<br>2. Dead unreachable `cont_sigmoid_mul_q8` symbol remained in binary.<br>3. Three minor report arithmetic/hash discrepancies caught against raw artifacts. | Explicitly rejected scaled matmuls across all 10 custom fusion matchers; removed dead `cont_sigmoid_mul_q8` (`0` symbols in `nm`/PTX/SASS); compiled & archived **28-output C++ fusion regression suite (`28/28 PASS, max diff = 0.000e+00`)**; reconciled every report digest. |
| **Round 7** | `f2a55999b` | **Production Ready** *(Synthetic FAIL)* | **All production gates passed:** 6/6 speed suites (`502.6–524.3 tok/s`), 9/9 quality gates (`+0.667 pp` on `6,144` pairs, `u95 = 0.187 pp`, `u99 = 0.545 pp`), `28/28` fusion tests, SM120a SASS, `float64` calibration, `0` leakage across `2,616` files, `269K` cache restore, `30,873 MiB` 40 Hz peak VRAM, and live rollback.<br>Sole failure: 3 synthetic overlapping-snapshot GGML graphs that **also failed on shipped R4**. | **Owner Stopping Line Activated:** Froze `f2a55999b` as production R5 release; preserved the Round 8 deferred pending-input alias fix (`94b89213a`, passing `12/12` synthetic snapshot-alias tests) cleanly in git without disrupting live serving. |

---

## Takeaways for Applied AI Engineering

- **Speed without adversarial correctness auditing is fragile:** Round 1 already hit `512.43 tok/s`, yet carried 4 genuine CUDA correctness bugs, a `Q8_0` precision error, build-tree `RUNPATH` coupling, and blind-spot VRAM telemetry. All of those would have shipped silently without an independent read-only auditor.
- **Cross-model diversity outperforms self-reflection:** Pairing a producer agent with a separate model family restricted to read-only inspection and forced to write runnable reproducers (`graphs.cpp`, `snapshot-alias.cpp`) eliminated shared blind spots.
- **Explicit stopping criteria prevent infinite audit loops:** Adversarial auditors will rightly continue finding narrower synthetic edge cases forever (by Round 7, bugs that didn't occur in Qwen4's graph and already existed in baseline R4). Pre-registered production gates give the human owner a principled, auditable moment to freeze and ship.
