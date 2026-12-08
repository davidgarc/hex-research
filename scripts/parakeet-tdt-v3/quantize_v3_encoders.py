#!/usr/bin/env python3
"""Quantize the Parakeet TDT v3 FP16 Core ML encoder into FluidAudio's two v3 encoder builds.

  Encoder_v2  int8 linear, per-channel   (FluidAudio `ParakeetEncoderPrecision.int8V2`)
  Encoder     6-bit k-means palettized   (FluidAudio default `.int8`, see FluidAudio#760)

The recipes are the ones in FluidInference/mobius `quantize_coreml.py`
(`int8-linear` and `enc6bit-palettize`), applied to the encoder only.
"""
import argparse
from pathlib import Path

import coremltools as ct
from coremltools.optimize.coreml import (
    OpLinearQuantizerConfig,
    OpPalettizerConfig,
    OptimizationConfig,
    linear_quantize_weights,
    palettize_weights,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--encoder", type=Path, required=True, help="FP16 parakeet_encoder.mlpackage")
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--only", choices=["int8", "lut6"], default=None)
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)

jobs = {
    "int8": (
        "Encoder_v2.mlpackage",
        lambda m: linear_quantize_weights(
            m,
            OptimizationConfig(
                global_config=OpLinearQuantizerConfig(mode="linear", granularity="per_channel")
            ),
        ),
    ),
    "lut6": (
        "Encoder.mlpackage",
        lambda m: palettize_weights(
            m, OptimizationConfig(global_config=OpPalettizerConfig(mode="kmeans", nbits=6))
        ),
    ),
}

for key, (name, fn) in jobs.items():
    if args.only and key != args.only:
        continue
    dst = args.output_dir / name
    if dst.exists():
        print(f"exists, skipping: {dst}")
        continue
    print(f"quantizing {key} -> {name}", flush=True)
    model = ct.models.MLModel(str(args.encoder), compute_units=ct.ComputeUnit.CPU_ONLY)
    fn(model).save(str(dst))
    print(f"saved {dst}", flush=True)
