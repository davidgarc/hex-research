# Hex Research — Self-Built NVIDIA Parakeet Unified English (E2E Supply Chain)

Private repository containing **Apple Core ML** and **GGUF** builds of **NVIDIA Parakeet Unified English 0.6B**, converted and quantized locally from **NVIDIA's official first-party weights** with zero third-party pre-converted binaries.

## Artifacts

### 1. Apple Core ML (`models/coreml/`) — Native Apple Silicon / Zero External Dependencies

Four standalone `.mlpackage` bundles (macOS 15+ `MLProgram`, ~603 MB total) + `vocab.json` for direct Swift `CoreML` integration with no C++ or Python runtime:

| Package | Role | Precision | Size | Inputs → Outputs |
| --- | --- | --- | --- | --- |
| `ParakeetPreprocessor.mlpackage` | 16 kHz PCM → 128-bin normalized log-mel | FP32 | 1.1 MB | `audio [1, 1600..480000]` → `mel [1, 128, T]` |
| `ParakeetEncoder.mlpackage` | 24-layer FastConformer encoder | INT8 weights / FP16 compute | 585 MB | `mel [1, 128, 16..3008]` → `encoder_out [1, 1024, T_enc]` |
| `ParakeetDecoder.mlpackage` | 2-layer RNN-T LSTM prediction network | FP16 | 14 MB | `target [1, 1]`, `h_in [2, 1, 640]`, `c_in [2, 1, 640]` → `decoder_out [1, 640, 1]`, `h_out`, `c_out` |
| `ParakeetJoint.mlpackage` | RNN-T joint network | FP16 | 3.3 MB | `encoder_step [1, 1024, 1]`, `decoder_step [1, 640, 1]` → `logits [1, 1, 1025]` |
| `vocab.json` | 1024 SentencePiece BPE tokens (`blank = 1024`) | JSON | 12 KB | Replace `▁` with space to decode |

- **Core ML live verification** (Apple M1 Max, loading all 4 `.mlpackage`s from disk):
  - Preprocessor: `18.1 ms`, Decode: `33.1 ms`
  - Input: `"Hello from NVIDIA Parakeet Unified English, built end to end from source."`
  - Output: `"Hello from NVIDIA Parakeet Unified English, built end-to-end from source."`
- **Reproduce Core ML export:**
  ```bash
  uv run --python 3.12 --with coremltools==9.0 --with torch==2.7.0 --with "numpy<2.3" --with pyyaml \
    python scripts/export-coreml.py path/to/parakeet-unified-en-0.6b.nemo models/coreml
  ```
- **Compiling to `.mlmodelc` (optional, Xcode does this automatically when added to an app target):**
  ```bash
  xcrun coremlcompiler compile models/coreml/ParakeetEncoder.mlpackage build/
  ```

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
2. **Core ML exporter (`scripts/export-coreml.py`):**
   - 100% self-contained pure-PyTorch reconstruction of NVIDIA's preprocessor, 24-layer FastConformer encoder, 2-layer RNN-T LSTM decoder, and joint network, exported via `coremltools==9.0` directly from NVIDIA's `.nemo` archive (zero NeMo runtime or third-party model dependencies).
3. **GGUF converter & quantizer (`scripts/build-model.sh`):**
   - Built locally from Hex's pinned [`anomalyco/transcribe.cpp`](https://github.com/anomalyco/transcribe.cpp) commit `5c01a045f55ba0068b61f1a82a2628aa7bf8919f`.

Full machine-readable provenance and SHA-256 digests are in [`PROVENANCE.json`](PROVENANCE.json).

## Pulling from Git LFS

```bash
git lfs install
git clone https://github.com/davidgarc/hex-research.git

# Or pull only the Core ML models (skipping the 731 MB GGUF):
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/davidgarc/hex-research.git
cd hex-research
git lfs pull --include="models/coreml/**"
```
