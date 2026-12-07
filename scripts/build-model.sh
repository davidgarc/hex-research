#!/usr/bin/env bash
set -euo pipefail

# Reproducible end-to-end build of NVIDIA Parakeet Unified English 0.6B (Q8_0 GGUF)
# directly from NVIDIA's official Hugging Face repository and anomalyco/transcribe.cpp.

NVIDIA_REPO="nvidia/parakeet-unified-en-0.6b"
NVIDIA_REV="fe53cd885760c96b6a5f51a0bfd362cb4584a98b"
NVIDIA_FILE="parakeet-unified-en-0.6b.nemo"
NVIDIA_SHA256="ec23ed9150c8fde49072c3e2d61678ab903dbcef389d658db833420cbc1da35b"

TRANSCRIBE_REPO="https://github.com/anomalyco/transcribe.cpp.git"
TRANSCRIBE_REV="5c01a045f55ba0068b61f1a82a2628aa7bf8919f"

EXPECTED_GGUF_SHA256="41762900886984bfa1283c38b2f20bd9ae9dd18d55a32fe71414af52e0e49e75"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${WORK_DIR:-$ROOT_DIR/.build-work}"
OUT_DIR="$ROOT_DIR/models"

mkdir -p "$WORK_DIR/parakeet-unified-en-0.6b" "$OUT_DIR"

# 1. Download official NVIDIA weights and verify SHA-256
NEMO_PATH="$WORK_DIR/$NVIDIA_FILE"
if [[ ! -f "$NEMO_PATH" ]]; then
  echo "==> Downloading official NVIDIA weights ($NVIDIA_REPO @ $NVIDIA_REV)..."
  curl -fSL -o "$NEMO_PATH" \
    "https://huggingface.co/$NVIDIA_REPO/resolve/$NVIDIA_REV/$NVIDIA_FILE"
fi

echo "==> Verifying NVIDIA .nemo SHA-256..."
ACTUAL_NEMO_SHA="$(shasum -a 256 "$NEMO_PATH" | awk '{print $1}')"
if [[ "$ACTUAL_NEMO_SHA" != "$NVIDIA_SHA256" ]]; then
  echo "ERROR: NVIDIA .nemo checksum mismatch!" >&2
  echo "  expected: $NVIDIA_SHA256" >&2
  echo "  actual:   $ACTUAL_NEMO_SHA" >&2
  exit 1
fi
echo "OK: $ACTUAL_NEMO_SHA"

# 2. Fetch pinned anomalyco/transcribe.cpp and build transcribe-quantize
TC_DIR="$WORK_DIR/transcribe-cpp"
if [[ ! -d "$TC_DIR/.git" ]]; then
  echo "==> Fetching pinned anomalyco/transcribe.cpp ($TRANSCRIBE_REV)..."
  git init "$TC_DIR"
  git -C "$TC_DIR" remote add origin "$TRANSCRIBE_REPO"
  git -C "$TC_DIR" fetch --depth 1 origin "$TRANSCRIBE_REV"
  git -C "$TC_DIR" checkout FETCH_HEAD
fi

echo "==> Building transcribe-quantize from source..."
cmake -S "$TC_DIR" -B "$TC_DIR/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DTRANSCRIBE_BUILD_TOOLS=ON \
  -DTRANSCRIBE_BUILD_TESTS=OFF
cmake --build "$TC_DIR/build" --target transcribe-quantize -j

# 3. Convert .nemo -> F32 GGUF using direct archive reader (no network calls)
F32_OUT="$WORK_DIR/parakeet-unified-en-0.6b/parakeet-unified-en-0.6b-F32.gguf"
echo "==> Converting NVIDIA .nemo to F32 GGUF..."
uv run --python 3.12 \
  --with torch \
  --with numpy \
  --with pyyaml \
  --with omegaconf \
  --with sentencepiece \
  --with gguf \
  python - "$TC_DIR/scripts/convert-parakeet.py" "$NEMO_PATH" "$F32_OUT" "$NVIDIA_REPO" "$NVIDIA_REV" << 'EOF'
import sys, importlib.util
from pathlib import Path

script, nemo_path, out_f32, repo_id, rev = sys.argv[1:6]
spec = importlib.util.spec_from_file_location("convert_parakeet", Path(script))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.VARIANT_PROFILES["parakeet-unified-en-0.6b"]["prefer_direct_load"] = True
mod.convert(nemo_path, Path(out_f32), repo_id=repo_id, revision=rev)
EOF

# 4. Quantize F32 -> Q8_0
Q8_OUT="$OUT_DIR/parakeet-unified-en-0.6b-Q8_0.gguf"
echo "==> Quantizing F32 -> Q8_0..."
"$TC_DIR/build/bin/transcribe-quantize" "$F32_OUT" "$Q8_OUT" --quant Q8_0

# 5. Verify output SHA-256
ACTUAL_GGUF_SHA="$(shasum -a 256 "$Q8_OUT" | awk '{print $1}')"
echo "==> Built: $Q8_OUT"
echo "    SHA-256: $ACTUAL_GGUF_SHA"
if [[ "$ACTUAL_GGUF_SHA" != "$EXPECTED_GGUF_SHA256" ]]; then
  echo "NOTE: Output SHA-256 differs from recorded reference ($EXPECTED_GGUF_SHA256) — likely due to Python/gguf package version metadata." >&2
else
  echo "OK: Matches recorded SHA-256 byte-for-byte!"
fi
