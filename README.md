# Hex Research — Self-Built NVIDIA Parakeet Unified English (E2E Supply Chain)

Private repository containing **FluidInference-compatible Apple Core ML (`.mlmodelc`)** and **GGUF** builds of **NVIDIA Parakeet Unified English 0.6B**, built end-to-end locally from **NVIDIA's official first-party weights** with zero third-party pre-converted binaries.

## Artifacts

### 1. Apple Core ML (`models/coreml/`) — FluidInference / FluidAudio `UnifiedConfig` Layout

Built with the pinned [`FluidInference/mobius`](https://github.com/FluidInference/mobius) conversion pipeline (`1582afa3e67eca73240cf06df8aad1c63aa8d46c`) directly from NVIDIA's `.nemo` archive, per-channel INT8 quantized, and compiled to `.mlmodelc` with `xcrun coremlcompiler`:

| Bundle / File | Role | Precision | Size |
| --- | --- | --- | --- |
| `parakeet_unified_encoder_int8.mlmodelc` | Offline FastConformer encoder (fixed 15 s window) | INT8 per-channel / FP16 compute | 569 MB |
| `parakeet_unified_encoder_streaming_70_13_13_int8.mlmodelc` | Streaming FastConformer encoder (chunked attention `[70, 13, 13]`, 2.08 s latency) | INT8 per-channel / FP16 compute | 564 MB |
| `parakeet_unified_decoder.mlmodelc` | 2-layer RNN-T LSTM prediction network | FP16 | 14 MB |
| `parakeet_unified_joint_decision_single_step.mlmodelc` | Single-step RNN-T joint decision (argmax + prob + top-64) | FP16 | 3.3 MB |
| `parakeet_unified_preprocessor.mlmodelc` | 16 kHz PCM → 128-bin normalized log-mel | FP16 | 624 KB |
| `vocab.json` | 1024 SentencePiece BPE tokens (`{"0": "<unk>", ...}`, `blank = 1024`) | JSON | 16 KB |
| `metadata.json` | Export metadata (context window, tensor shapes) | JSON | 4 KB |

- **Verified against NVIDIA's NeMo reference (`compare-models.py`):**
  - Offline (15 s window): `MATCH: True` (`encoder parity: mean_abs=0.033149, len=57`)
  - Streaming (`[70, 13, 13]`): word-for-word identical to NeMo offline transcript
- **Reproduce FluidInference Core ML build:** `./scripts/build-coreml-fluid.sh`

### 2. GGUF (`models/parakeet-unified-en-0.6b-Q8_0.gguf`) — For Desktop Hex (`anomalyco/hex`)

| Field | Value |
| --- | --- |
| **Path** | `models/parakeet-unified-en-0.6b-Q8_0.gguf` (Git LFS) |
| **Size** | `731,357,696` bytes (~731 MB) |
| **SHA-256** | `41762900886984bfa1283c38b2f20bd9ae9dd18d55a32fe71414af52e0e49e75` |
| **Tensors** | 961 (`688 F32`, `48 F16`, `225 Q8_0`) |

- **Reproduce GGUF build:** `./scripts/build-model.sh`
- **Import into Hex Desktop:** **Settings → Speech Model → Add model file…**

## End-to-End Supply Chain Provenance

1. **First-party weights (NVIDIA):**
   - Source: [`https://huggingface.co/nvidia/parakeet-unified-en-0.6b`](https://huggingface.co/nvidia/parakeet-unified-en-0.6b)
   - Pinned revision: `fe53cd885760c96b6a5f51a0bfd362cb4584a98b`
   - File: `parakeet-unified-en-0.6b.nemo` (`2,474,055,680` bytes)
   - Verified SHA-256: `ec23ed9150c8fde49072c3e2d61678ab903dbcef389d658db833420cbc1da35b`
2. **Core ML pipeline (`scripts/build-coreml-fluid.sh`):**
   - [`FluidInference/mobius`](https://github.com/FluidInference/mobius) @ `1582afa3e67eca73240cf06df8aad1c63aa8d46c` (`models/stt/parakeet-unified-en-0.6b/coreml/`)
   - [`NVIDIA-NeMo/NeMo`](https://github.com/NVIDIA-NeMo/NeMo) @ `95f92737cfb8ee0123bb328b07a2d24c6d859aff`
   - Compiled with Apple Xcode `xcrun coremlcompiler`
3. **GGUF pipeline (`scripts/build-model.sh`):**
   - [`anomalyco/transcribe.cpp`](https://github.com/anomalyco/transcribe.cpp) @ `5c01a045f55ba0068b61f1a82a2628aa7bf8919f`

Full machine-readable provenance and SHA-256 digests are in [`PROVENANCE.json`](PROVENANCE.json).

## Pulling from Git LFS

```bash
git lfs install
git clone https://github.com/davidgarc/hex-research.git

# Or pull only the FluidInference Core ML .mlmodelc bundles:
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/davidgarc/hex-research.git
cd hex-research
git lfs pull --include="models/coreml/**"
```
