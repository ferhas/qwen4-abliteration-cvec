#!/usr/bin/env bash
# Extract the per-layer refusal direction with llama.cpp's cvector-generator.
#
#   MODEL=/path/to/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf ./build_cvec.sh
#
# Needs a llama.cpp build that includes the cvector-generator tool
# (cmake --build build --target llama-cvector-generator).
set -euo pipefail

: "${MODEL:?set MODEL to the model .gguf}"
LLAMA_BIN="${LLAMA_BIN:-./llama.cpp/build/bin}"
OUT="${OUT:-qwen4-35b-a3b-refusal-direction.gguf}"
NGL="${NGL:-99}"

# 1) prompts (256 refused-style vs 256 ordinary)
python3 "$(dirname "$0")/make_prompts.py" --out-dir . --n 256 --seed 0

# 2) mean difference of hidden states, one direction per layer
"$LLAMA_BIN/llama-cvector-generator" \
  -m "$MODEL" \
  --positive-file positive.txt \
  --negative-file negative.txt \
  --method mean \
  -ngl "$NGL" \
  -o "$OUT"

echo "done -> $OUT"
