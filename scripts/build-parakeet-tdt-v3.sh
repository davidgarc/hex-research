#!/usr/bin/env bash
set -euo pipefail

# Reproducible end-to-end build of NVIDIA Parakeet TDT 0.6B v3 (multilingual, 25 European
# languages) from NVIDIA's official weights:
#   - models/parakeet-tdt-0.6b-v3/parakeet-tdt-0.6b-v3-Q8_0.gguf   (desktop Hex / transcribe.cpp)
#   - models/parakeet-tdt-0.6b-v3/coreml/*.mlmodelc                 (FluidAudio parakeetV3 layout)
#
# Requires: macOS with Xcode, uv, cmake, ninja, git, curl.

NVIDIA_REPO="nvidia/parakeet-tdt-0.6b-v3"
NVIDIA_REV="541d1f99c6b0c3cd0b11a95167540bb8edefd82b"
NVIDIA_FILE="parakeet-tdt-0.6b-v3.nemo"
NVIDIA_SHA256="3cbdc85877e668ca7b82d0d56770eb1fac76691f55d6b97545e8d61ca588d10d"

TRANSCRIBE_REPO="https://github.com/anomalyco/transcribe.cpp.git"
TRANSCRIBE_REV="5c01a045f55ba0068b61f1a82a2628aa7bf8919f"
MOBIUS_REPO="https://github.com/FluidInference/mobius.git"
MOBIUS_REV="1582afa3e67eca73240cf06df8aad1c63aa8d46c"
MOBIUS_SUBDIR="models/stt/parakeet-tdt-v3-0.6b/coreml"

EXPECTED_GGUF_SHA256="b01f684310cfb166c9ae3583118b5bb39fd9e85c1d2753b846aa04b708afb511"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS_DIR="$ROOT_DIR/scripts/parakeet-tdt-v3"
WORK_DIR="${WORK_DIR:-$ROOT_DIR/.build-work/parakeet-tdt-v3}"
OUT_DIR="$ROOT_DIR/models/parakeet-tdt-0.6b-v3"
SLUG="parakeet-tdt-0.6b-v3"

mkdir -p "$WORK_DIR/src" "$WORK_DIR/gguf/$SLUG" "$WORK_DIR/audio" "$OUT_DIR"

# 1. Official NVIDIA weights, pinned by commit and checked against NVIDIA's SHA-256.
NEMO_PATH="$WORK_DIR/src/$NVIDIA_FILE"
if [[ ! -f "$NEMO_PATH" ]]; then
  echo "==> Downloading $NVIDIA_REPO @ $NVIDIA_REV"
  curl -fSL -o "$NEMO_PATH" "https://huggingface.co/$NVIDIA_REPO/resolve/$NVIDIA_REV/$NVIDIA_FILE"
fi
ACTUAL_SHA="$(shasum -a 256 "$NEMO_PATH" | awk '{print $1}')"
if [[ "$ACTUAL_SHA" != "$NVIDIA_SHA256" ]]; then
  echo "ERROR: .nemo checksum mismatch: expected $NVIDIA_SHA256, got $ACTUAL_SHA" >&2
  exit 1
fi
echo "OK: NVIDIA .nemo $ACTUAL_SHA"

fetch_pinned() { # <dir> <repo> <rev> [sparse path]
  if [[ ! -d "$1/.git" ]]; then
    git init -q "$1"
    git -C "$1" remote add origin "$2"
    if [[ -n "${4:-}" ]]; then
      git -C "$1" config core.sparseCheckout true
      echo "$4" > "$1/.git/info/sparse-checkout"
    fi
    git -C "$1" fetch -q --depth 1 origin "$3"
    git -C "$1" checkout -q FETCH_HEAD
  fi
}

# 2. GGUF: build transcribe.cpp's tools from Hex's pinned source, convert, quantize.
TC_DIR="$WORK_DIR/transcribe-cpp"
fetch_pinned "$TC_DIR" "$TRANSCRIBE_REPO" "$TRANSCRIBE_REV"
cmake -S "$TC_DIR" -B "$TC_DIR/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTRANSCRIBE_BUILD_TOOLS=ON -DTRANSCRIBE_BUILD_TESTS=OFF
cmake --build "$TC_DIR/build" --target transcribe-quantize transcribe-cli -j

F32_OUT="$WORK_DIR/gguf/$SLUG/$SLUG-F32.gguf"
Q8_OUT="$OUT_DIR/$SLUG-Q8_0.gguf"
echo "==> Converting .nemo -> F32 GGUF (direct archive read, no network)"
(cd "$TOOLS_DIR" && uv run --python 3.12 \
  --with torch --with numpy --with pyyaml --with omegaconf --with sentencepiece --with gguf \
  python convert_gguf.py "$TC_DIR/scripts/convert-parakeet.py" "$NEMO_PATH" "$F32_OUT" \
  "$SLUG" "$NVIDIA_REPO" "$NVIDIA_REV")
"$TC_DIR/build/bin/transcribe-quantize" "$F32_OUT" "$Q8_OUT" --quant Q8_0

ACTUAL_GGUF_SHA="$(shasum -a 256 "$Q8_OUT" | awk '{print $1}')"
echo "GGUF SHA-256: $ACTUAL_GGUF_SHA"
if [[ "$ACTUAL_GGUF_SHA" != "$EXPECTED_GGUF_SHA256" ]]; then
  echo "NOTE: differs from the recorded build ($EXPECTED_GGUF_SHA256); compare tensors with" >&2
  echo "      scripts/parakeet-tdt-v3/compare_gguf.py before trusting either file." >&2
fi

# 3. Core ML: FluidInference's pinned converter, run from its own locked environment.
MOBIUS_DIR="$WORK_DIR/mobius"
fetch_pinned "$MOBIUS_DIR" "$MOBIUS_REPO" "$MOBIUS_REV" "$MOBIUS_SUBDIR"
COREML_DIR="$MOBIUS_DIR/$MOBIUS_SUBDIR"
cd "$COREML_DIR"
uv sync
echo "==> Exporting FP16 Core ML packages"
uv run --no-sync python convert-parakeet.py --nemo-path "$NEMO_PATH" --output-dir "$WORK_DIR/coreml-fp16"
echo "==> Quantizing the encoder (int8 linear per-channel, 6-bit palettized)"
uv run --no-sync python "$TOOLS_DIR/quantize_v3_encoders.py" \
  --encoder "$WORK_DIR/coreml-fp16/parakeet_encoder.mlpackage" --output-dir "$WORK_DIR/coreml-quantized"
echo "==> Compiling .mlmodelc bundles"
rm -rf "$OUT_DIR/coreml"
uv run --no-sync python "$TOOLS_DIR/compile_bundles.py" --export-dir "$WORK_DIR/coreml-fp16" \
  --quantized-dir "$WORK_DIR/coreml-quantized" --out-dir "$OUT_DIR/coreml"
uv run --no-sync python "$TOOLS_DIR/export_vocab.py" "$NEMO_PATH" "$OUT_DIR/coreml/parakeet_vocab.json"

# 4. Verify both builds against NVIDIA's NeMo reference on English, Spanish and accented English.
say -o "$WORK_DIR/audio/en.aiff" "Hello from NVIDIA Parakeet version three, built end to end from source."
say -v Paulina -o "$WORK_DIR/audio/es.aiff" "Hola, esta es una prueba de transcripción en español con el modelo Parakeet."
say -v Rishi -o "$WORK_DIR/audio/en_in.aiff" "I am testing whether this multilingual model handles accented English speech correctly."
for name in en es en_in; do
  afconvert -f WAVE -d LEI16@16000 -c 1 "$WORK_DIR/audio/$name.aiff" "$WORK_DIR/audio/$name.wav"
done
cp "$COREML_DIR/audio/yc_first_minute_16k_15s.wav" "$WORK_DIR/audio/real15.wav"
WAVS=("$WORK_DIR/audio/en.wav" "$WORK_DIR/audio/es.wav" "$WORK_DIR/audio/en_in.wav" "$WORK_DIR/audio/real15.wav")

uv run --no-sync python "$TOOLS_DIR/verify_coreml_v3.py" --bundle-dir "$OUT_DIR/coreml" \
  --nemo "$NEMO_PATH" --report "$OUT_DIR/coreml-verification.json" "${WAVS[@]}"
for wav in "${WAVS[@]}"; do
  "$TC_DIR/build/bin/transcribe-cli" -q -m "$Q8_OUT" "$wav" | tail -1
done

echo "==> Done: $OUT_DIR"
du -sh "$OUT_DIR"/* "$OUT_DIR"/coreml/*
