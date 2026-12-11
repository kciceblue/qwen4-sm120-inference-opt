#!/usr/bin/env bash
# Reproducible quantization recipe for Qwen4-35B-A3B-HQ-D4.gguf (~30,017 MiB, 4.5355 BPW).
# Enforces 100% unified MMQ_Q8_1_DS_LAYOUT_D4 tensor layout while preserving Q8_0 precision on
# Hyper-Connections, attention/SSM projections, shared experts, routers, and indexers.
set -euo pipefail

BIN_DIR="${BIN_DIR:?Set BIN_DIR to the directory containing patched llama-quantize}"
MODELS_DIR="${MODELS_DIR:?Set MODELS_DIR to the Qwen4-35B-A3B working directory}"
SRC_Q8="${SRC_Q8:-$MODELS_DIR/src-q8/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf}"
IMATRIX="${IMATRIX:-$MODELS_DIR/src-q8/imatrix_unsloth.gguf_file}"
OUT_GGUF="${OUT_GGUF:-$MODELS_DIR/Qwen4-35B-A3B-HQ-D4.gguf}"
THREADS="${THREADS:-$(nproc)}"

LD_LIBRARY_PATH="$BIN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$BIN_DIR/llama-quantize" \
  --imatrix "$IMATRIX" \
  --allow-requantize \
  --token-embedding-type q8_0 \
  --output-tensor-type q6_k \
  --tensor-type "per_layer_token_embd\.weight=iq4_nl" \
  --tensor-type "output_hc_.*=q8_0" \
  --tensor-type "hc_.*=q8_0" \
  --tensor-type "ffn_.*_shexp\.weight=q8_0" \
  --tensor-type "attn_(q|k|v|output)\.weight=q8_0" \
  --tensor-type "ssm_out\.weight=q8_0" \
  --tensor-type "attn_qkv_gate\.weight=iq4_nl" \
  --tensor-type "ffn_down_exps\.weight=iq4_nl" \
  --tensor-type "ffn_gate_inp\.weight=q8_0" \
  --tensor-type "indexer\.(q|k)_proj\.weight=q8_0" \
  --tensor-type "ssm_beta_alpha\.weight=q8_0" \
  --tensor-type "ple_(key|value)\.weight=q8_0" \
  "$SRC_Q8" "$OUT_GGUF" IQ4_XS "$THREADS"
