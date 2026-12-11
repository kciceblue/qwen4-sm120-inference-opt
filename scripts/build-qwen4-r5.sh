#!/usr/bin/env bash
# Reproducible offline SM120a (Blackwell / RTX 5090) build for llama.cpp + qwen4-r5-sm120.patch.
# Uses an isolated detached git worktree and $ORIGIN-only RUNPATHs so packaged binaries are relocatable.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

LLAMA_REPO="${LLAMA_REPO:?Set LLAMA_REPO to a local llama.cpp checkout containing the base commit}"
BASE_COMMIT="${BASE_COMMIT:-$(cat "$ROOT_DIR/patches/base-commit.txt")}"
PATCH_FILE="${PATCH_FILE:-$ROOT_DIR/patches/qwen4-r5-sm120.patch}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/out/qwen4-r5}"
WORKTREE="${WORKTREE:-/tmp/qwen4-r5-build}"
CUDA_ARCH="${CUDA_ARCH:-120a}"
CUDA_TOOLKIT_ROOT="${CUDA_TOOLKIT_ROOT:-/usr/local/cuda}"
NVML_HEADER="${NVML_HEADER:-/usr/local/cuda/targets/x86_64-linux/include/nvml.h}"
JOBS="${JOBS:-$(nproc)}"

cleanup() {
  git -C "$LLAMA_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || rm -rf "$WORKTREE"
  git -C "$LLAMA_REPO" worktree prune
}
trap cleanup EXIT

git -C "$LLAMA_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || rm -rf "$WORKTREE"
git -C "$LLAMA_REPO" worktree add --detach "$WORKTREE" "$BASE_COMMIT"
git -C "$WORKTREE" apply --check "$PATCH_FILE"
git -C "$WORKTREE" apply "$PATCH_FILE"

CMAKE_EXTRA_CUDA_FLAGS=""
if [ -f "$NVML_HEADER" ]; then
  # Isolate nvml.h so older system CUDA include dirs cannot shadow a newer toolkit's math_functions.h on glibc 2.41+
  mkdir -p "$WORKTREE/nvml_inc"
  ln -sf "$NVML_HEADER" "$WORKTREE/nvml_inc/nvml.h"
  CMAKE_EXTRA_CUDA_FLAGS="-isystem $WORKTREE/nvml_inc"
fi

cmake -S "$WORKTREE" -B "$WORKTREE/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DGGML_NATIVE=ON \
  -DGGML_CCACHE=OFF \
  -DGGML_CUDA_NCCL=OFF \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DCMAKE_CUDA_COMPILER="$CUDA_TOOLKIT_ROOT/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CUDA_TOOLKIT_ROOT" \
  -DCMAKE_CUDA_FLAGS="$CMAKE_EXTRA_CUDA_FLAGS" \
  -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF \
  -DBUILD_SHARED_LIBS=ON \
  -DCMAKE_BUILD_RPATH='$ORIGIN' \
  -DCMAKE_INSTALL_RPATH='$ORIGIN' \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON

ninja -C "$WORKTREE/build" -j "$JOBS" llama-server llama-perplexity llama-quantize

if [ "${INSTALL:-0}" = "1" ]; then
  mkdir -p "$OUT_DIR"
  cp -a "$WORKTREE/build/bin/llama-server" \
        "$WORKTREE/build/bin/llama-perplexity" \
        "$WORKTREE/build/bin/llama-quantize" \
        "$OUT_DIR/"
  cp -a "$WORKTREE/build/bin"/libggml*.so* \
        "$WORKTREE/build/bin"/libllama*.so* \
        "$WORKTREE/build/bin"/libmtmd*.so* \
        "$OUT_DIR/"
  echo "Staged relocatable R5 binaries into $OUT_DIR"
else
  echo "Build succeeded in $WORKTREE/build/bin (re-run with INSTALL=1 to stage into $OUT_DIR)"
fi
