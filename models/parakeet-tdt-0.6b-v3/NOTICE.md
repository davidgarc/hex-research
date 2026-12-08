# Attribution

The files in this directory are format conversions of **Parakeet TDT 0.6B v3** by **NVIDIA**,
published at <https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3> (revision
`541d1f99c6b0c3cd0b11a95167540bb8edefd82b`) under the
[Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/legalcode.en).

Changes made: the weights were converted from NVIDIA's `.nemo` checkpoint to GGUF (Q8_0) and to
Apple Core ML (`.mlmodelc`; encoder weights quantized to int8 or 6-bit, other parts FP16). The
model was not retrained or fine-tuned. NVIDIA does not endorse these conversions.
