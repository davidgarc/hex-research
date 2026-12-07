#!/usr/bin/env bash
set -euo pipefail

# Reproducible end-to-end build of FluidInference-compatible Apple Core ML (.mlmodelc)
# bundles for NVIDIA Parakeet Unified English 0.6B (offline + streaming [70,13,13], INT8).

NVIDIA_REPO="nvidia/parakeet-unified-en-0.6b"
NVIDIA_REV="fe53cd885760c96b6a5f51a0bfd362cb4584a98b"
NVIDIA_FILE="parakeet-unified-en-0.6b.nemo"
NVIDIA_SHA256="ec23ed9150c8fde49072c3e2d61678ab903dbcef389d658db833420cbc1da35b"

MOBIUS_REPO="https://github.com/FluidInference/mobius.git"
MOBIUS_REV="1582afa3e67eca73240cf06df8aad1c63aa8d46c"
NEMO_REV="95f92737cfb8ee0123bb328b07a2d24c6d859aff"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${WORK_DIR:-$ROOT_DIR/.build-work}"
OUT_DIR="$ROOT_DIR/models/coreml"

mkdir -p "$WORK_DIR" "$OUT_DIR"

# 1. Download and SHA-256 verify NVIDIA's official .nemo weights
NEMO_PATH="$WORK_DIR/$NVIDIA_FILE"
if [[ ! -f "$NEMO_PATH" ]]; then
  echo "==> Downloading official NVIDIA weights ($NVIDIA_REPO @ $NVIDIA_REV)..."
  curl -fSL -o "$NEMO_PATH" \
    "https://huggingface.co/$NVIDIA_REPO/resolve/$NVIDIA_REV/$NVIDIA_FILE"
fi

echo "==> Verifying NVIDIA .nemo SHA-256..."
ACTUAL_SHA="$(shasum -a 256 "$NEMO_PATH" | awk '{print $1}')"
if [[ "$ACTUAL_SHA" != "$NVIDIA_SHA256" ]]; then
  echo "ERROR: Checksum mismatch! Expected $NVIDIA_SHA256, got $ACTUAL_SHA" >&2
  exit 1
fi
echo "OK: $ACTUAL_SHA"

# 2. Fetch pinned FluidInference/mobius parakeet-unified-en-0.6b converter
MOBIUS_DIR="$WORK_DIR/mobius"
if [[ ! -d "$MOBIUS_DIR/.git" ]]; then
  echo "==> Sparse-cloning FluidInference/mobius @ $MOBIUS_REV..."
  git init "$MOBIUS_DIR"
  git -C "$MOBIUS_DIR" remote add origin "$MOBIUS_REPO"
  git -C "$MOBIUS_DIR" config core.sparseCheckout true
  echo "models/stt/parakeet-unified-en-0.6b/coreml" > "$MOBIUS_DIR/.git/info/sparse-checkout"
  git -C "$MOBIUS_DIR" fetch --depth 1 origin "$MOBIUS_REV"
  git -C "$MOBIUS_DIR" checkout FETCH_HEAD
fi

COREML_DIR="$MOBIUS_DIR/models/stt/parakeet-unified-en-0.6b/coreml"
cd "$COREML_DIR"
ln -sf "$NEMO_PATH" "./$NVIDIA_FILE"

# 3. Sync Python environment + overlay pinned NVIDIA NeMo
echo "==> Setting up uv environment + pinned NVIDIA NeMo ($NEMO_REV)..."
uv sync
uv pip install --no-deps --force-reinstall \
  "nemo_toolkit @ git+https://github.com/NVIDIA-NeMo/NeMo.git@$NEMO_REV"

# 4. Convert to Core ML FP16 .mlpackage + quantize encoders to INT8
echo "==> Converting to Core ML..."
uv run --no-sync python convert-coreml.py --output-dir ./build/parakeet_unified_coreml
echo "==> Quantizing encoders to per-channel INT8..."
uv run --no-sync python quantize_int8.py \
  --coreml-dir ./build/parakeet_unified_coreml \
  --output-dir ./build/parakeet_unified_coreml_int8

# 5. Compile to .mlmodelc bundles matching FluidAudio UnifiedConfig layout
echo "==> Compiling .mlmodelc bundles into $OUT_DIR..."
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"
uv run --no-sync python - "$OUT_DIR" << 'EOF'
import shutil, subprocess, sys, tempfile
from pathlib import Path
from stage_hf import export_vocab

int8_dir = Path("build/parakeet_unified_coreml_int8")
out_dir = Path(sys.argv[1])

jobs = [
    (int8_dir / "parakeet_unified_encoder.mlpackage", "parakeet_unified_encoder_int8"),
    (int8_dir / "parakeet_unified_encoder_streaming_70_13_13.mlpackage", "parakeet_unified_encoder_streaming_70_13_13_int8"),
    (int8_dir / "parakeet_unified_decoder.mlpackage", "parakeet_unified_decoder"),
    (int8_dir / "parakeet_unified_joint_decision_single_step.mlpackage", "parakeet_unified_joint_decision_single_step"),
    (int8_dir / "parakeet_unified_preprocessor.mlpackage", "parakeet_unified_preprocessor"),
]

for pkg, stem in jobs:
    target = out_dir / f"{stem}.mlmodelc"
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), tmp], check=True)
        shutil.move(str(next(Path(tmp).glob("*.mlmodelc"))), str(target))

export_vocab(Path("parakeet-unified-en-0.6b.nemo"), out_dir / "vocab.json")
shutil.copy(int8_dir / "metadata.json", out_dir / "metadata.json")
EOF

echo "==> Done! Compiled FluidInference Core ML bundles in $OUT_DIR"
du -sh "$OUT_DIR"/*
