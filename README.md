# Hex Research — Self-Built NVIDIA Parakeet Unified English (E2E Supply Chain)

Private repository containing a single, end-to-end self-built GGUF speech model for **[Hex by Anomaly](https://github.com/anomalyco/hex)**, converted and quantized locally from **NVIDIA's official first-party weights** with zero third-party pre-converted binaries.

## Artifact

| Field | Value |
| --- | --- |
| **Model** | NVIDIA Parakeet Unified English 0.6B (`Q8_0` GGUF) |
| **Path** | `models/parakeet-unified-en-0.6b-Q8_0.gguf` (Git LFS) |
| **Size** | `731,357,696` bytes (~731 MB) |
| **SHA-256** | `41762900886984bfa1283c38b2f20bd9ae9dd18d55a32fe71414af52e0e49e75` |
| **Tensors** | 961 (`688 F32`, `48 F16`, `225 Q8_0`) |

## End-to-End Supply Chain Provenance

1. **First-party weights (NVIDIA):**
   - Source: [`https://huggingface.co/nvidia/parakeet-unified-en-0.6b`](https://huggingface.co/nvidia/parakeet-unified-en-0.6b)
   - Pinned revision: `fe53cd885760c96b6a5f51a0bfd362cb4584a98b`
   - File: `parakeet-unified-en-0.6b.nemo` (`2,474,055,680` bytes)
   - Verified SHA-256: `ec23ed9150c8fde49072c3e2d61678ab903dbcef389d658db833420cbc1da35b`
2. **Converter & quantizer (built locally from source):**
   - Source: [`https://github.com/anomalyco/transcribe.cpp`](https://github.com/anomalyco/transcribe.cpp) (the exact fork and commit pinned by `anomalyco/hex`'s `Cargo.toml`)
   - Pinned revision: `5c01a045f55ba0068b61f1a82a2628aa7bf8919f`
   - Conversion: `scripts/convert-parakeet.py` reading the local `.nemo` archive directly (`tarfile` + `torch` + `sentencepiece` + `gguf`, no network calls) to produce F32 GGUF
   - Quantization: Locally compiled `transcribe-quantize --quant Q8_0`
3. **Verification:**
   - **Live inference test** (`transcribe-cli` on Apple Silicon Metal): transcribed `"Hello from NVIDIA Parakeet Unified English, built end to end from source."` cleanly at 8x realtime (590 ms for 4.5 s audio).
   - **Tensor parity audit:** All `961/961` quantized tensors match the weights produced by `transcribe.cpp` byte-for-byte (`diffs=0`); only 3 extra boolean capability metadata keys (`stt.capability.lang_detect`, `stt.capability.speaker_diarization`, `stt.capability.translate`) are written by the newer converter.

Full machine-readable provenance is recorded in [`PROVENANCE.json`](PROVENANCE.json).

## Pulling the Model

```bash
git lfs install
git clone https://github.com/davidgarc/hex-research.git
shasum -a 256 hex-research/models/parakeet-unified-en-0.6b-Q8_0.gguf
```

## Reproducing the Build Yourself

Run [`scripts/build-model.sh`](scripts/build-model.sh) to download NVIDIA's pinned `.nemo` archive, verify its SHA-256, compile `transcribe-quantize` from `anomalyco/transcribe.cpp`, convert and quantize locally, and verify the resulting GGUF:

```bash
./scripts/build-model.sh
```

## Using in Hex

In Hex Desktop, open **Settings → Speech Model → Add model file…** and select `models/parakeet-unified-en-0.6b-Q8_0.gguf`.
