#!/usr/bin/env python3
"""Compile the Parakeet TDT v3 .mlpackage exports into FluidAudio's v3 .mlmodelc names."""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--export-dir", type=Path, required=True, help="convert-parakeet.py output (FP16 packages)")
p.add_argument("--quantized-dir", type=Path, required=True, help="quantize_v3_encoders.py output")
p.add_argument("--out-dir", type=Path, required=True)
args = p.parse_args()
args.out_dir.mkdir(parents=True, exist_ok=True)

jobs = [
    (args.export_dir / "parakeet_preprocessor.mlpackage", "Preprocessor"),
    (args.quantized_dir / "Encoder_v2.mlpackage", "Encoder_v2"),
    (args.quantized_dir / "Encoder.mlpackage", "Encoder"),
    (args.export_dir / "parakeet_decoder.mlpackage", "Decoder"),
    (args.export_dir / "parakeet_joint_decision_single_step.mlpackage", "JointDecisionv3"),
]
for pkg, stem in jobs:
    target = args.out_dir / f"{stem}.mlmodelc"
    if not pkg.exists():
        print(f"missing, skipping: {pkg}")
        continue
    if target.exists():
        shutil.rmtree(target)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), tmp], check=True)
        shutil.move(str(next(Path(tmp).glob("*.mlmodelc"))), str(target))
    print(f"compiled {pkg.name} -> {target.name}")

meta = json.loads((args.export_dir / "metadata.json").read_text())
components = meta["components"]
bundles = {
    "Preprocessor.mlmodelc": {**components["preprocessor"], "weights": "FP16"},
    "Encoder_v2.mlmodelc": {**components["encoder"], "weights": "int8 linear per-channel"},
    "Encoder.mlmodelc": {**components["encoder"], "weights": "6-bit k-means palettized"},
    "Decoder.mlmodelc": {**components["decoder"], "weights": "FP16"},
    "JointDecisionv3.mlmodelc": {**components["joint_decision_single_step"], "weights": "FP16"},
}
for entry in bundles.values():
    entry.pop("path", None)
out = {
    "model_id": "nvidia/parakeet-tdt-0.6b-v3",
    "checkpoint": "parakeet-tdt-0.6b-v3.nemo",
    "sample_rate": meta["sample_rate"],
    "max_audio_seconds": meta["max_audio_seconds"],
    "max_audio_samples": meta["max_audio_samples"],
    "vocab_size": meta["vocab_size"],
    "blank_idx": meta["vocab_size"],
    "tdt_durations": [0, 1, 2, 3, 4],
    "max_symbols_per_step": 10,
    "vocabulary": "parakeet_vocab.json",
    # coremltools' mlprogram default; the converter's own metadata mislabels it FLOAT32.
    "coreml": {"compute_precision": "FLOAT16", "deployment_target": "iOS17"},
    "bundles": {name: entry for name, entry in bundles.items() if (args.out_dir / name).exists()},
}
(args.out_dir / "metadata.json").write_text(json.dumps(out, indent=2) + "\n")
