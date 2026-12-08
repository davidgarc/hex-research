# Hex Research — Self-Built NVIDIA Parakeet Models (E2E Supply Chain)

Speech-to-text models from the [Hex](https://github.com/anomalyco/hex) catalog, each built locally from **the vendor's official first-party weights**. No third-party pre-converted binaries are stored here.

| Model | Languages | Licence | GGUF (desktop Hex) | Core ML (FluidAudio layout) |
| --- | --- | --- | --- | --- |
| [Parakeet Unified English 0.6B](#parakeet-unified-english-06b) | English | NVIDIA Open Model License | `models/parakeet-unified-en-0.6b-Q8_0.gguf` | `models/coreml/` |
| [Parakeet TDT 0.6B v3](#parakeet-tdt-06b-v3-multilingual) | 25 European languages, auto-detected | CC-BY-4.0 | `models/parakeet-tdt-0.6b-v3/parakeet-tdt-0.6b-v3-Q8_0.gguf` | `models/parakeet-tdt-0.6b-v3/coreml/` |

Machine-readable pins and SHA-256 digests for everything below are in [`PROVENANCE.json`](PROVENANCE.json).

## Download one model

Each block is self-contained: it clones without downloading any weights, then fetches only that model's Core ML files from Git LFS. Everything else stays a small pointer file. Requires [Git LFS](https://git-lfs.com) (`brew install git-lfs`).

**Parakeet TDT 0.6B v3 (multilingual)** — about 1 GB, lands in `parakeet-tdt-v3/models/parakeet-tdt-0.6b-v3/coreml/`:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --sparse https://github.com/davidgarc/hex-research.git parakeet-tdt-v3 \
  && cd parakeet-tdt-v3 \
  && git lfs install --local --skip-smudge \
  && git sparse-checkout set models/parakeet-tdt-0.6b-v3/coreml \
  && git lfs pull --include="models/parakeet-tdt-0.6b-v3/coreml/**"
```

**Parakeet Unified English 0.6B** — about 1.1 GB, lands in `parakeet-unified-en/models/coreml/`:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --sparse https://github.com/davidgarc/hex-research.git parakeet-unified-en \
  && cd parakeet-unified-en \
  && git lfs install --local --skip-smudge \
  && git sparse-checkout set models/coreml \
  && git lfs pull --include="models/coreml/**"
```

Variations:

- **Skip v3's 6-bit encoder (saves 425 MB):** append `--exclude="models/parakeet-tdt-0.6b-v3/coreml/Encoder.mlmodelc/**"` to the v3 `git lfs pull`. `Encoder_v2.mlmodelc` is the recommended one.
- **GGUF instead of Core ML:** change the last line to `git lfs pull --include="models/parakeet-tdt-0.6b-v3/*.gguf"` (v3) or `git lfs pull --include="models/*.gguf"` (Unified English).
- **Everything (about 3 GB):** `git lfs install && git clone https://github.com/davidgarc/hex-research.git`

Licence notices come along with either download: [`models/parakeet-tdt-0.6b-v3/NOTICE.md`](models/parakeet-tdt-0.6b-v3/NOTICE.md) (CC-BY-4.0) and [`models/NOTICE-parakeet-unified-en.md`](models/NOTICE-parakeet-unified-en.md) (NVIDIA Open Model License).

## Parakeet TDT 0.6B v3 (multilingual)

### Why this model

Chosen from Hex's catalog (`src/transcription/models.rs` at `c79b65e`) as the next model after Unified English:

- **Hex recommends it.** It is Hex's `Recommended` model for most of the European languages it covers (German, French, Spanish, Italian, Portuguese and others) and its `Fastest` pick for Finnish, Danish and Swedish. Hex's figures: ~33x realtime, 1.94% WER.
- **Multilingual with no language setting.** It covers Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish, Swedish and Ukrainian, and detects the language from the audio.
- **Official release, permissive licence.** NVIDIA publishes it ungated at [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) under CC-BY-4.0, and its card states it is ready for commercial use. Attribution is required: see [`models/parakeet-tdt-0.6b-v3/NOTICE.md`](models/parakeet-tdt-0.6b-v3/NOTICE.md).
- **Not multi-gigabyte.** 740 MB as GGUF; 604 MB as Core ML with the recommended encoder.
- **Same toolchains as the first model.** It converts with the pinned `transcribe.cpp` and `FluidInference/mobius` already used here, and shares the Unified model's mel front end and decoder shapes.

Alternatives from the catalog that were passed over:

| Candidate | Why not |
| --- | --- |
| Whisper large-v3-turbo (OpenAI, MIT, 886 MB) | Hex's pick for auto-language and for vocabulary hints, and the widest language coverage (99+). FluidInference has no Core ML conversion for it, so it would need a second, different Core ML runtime path. The best follow-up if a language outside the 25 is needed. |
| Nemotron 3.5 ASR Streaming 0.6B (NVIDIA, OpenMDW-1.1, 751 MB) | 27 languages including Arabic, Hindi, Japanese, Korean and Chinese, but never a recommended model in Hex, and it needs a language prompt. |
| Cohere Transcribe 2.0 Nano (Apache-2.0, 528 MB) | Smaller, but FluidInference has no Core ML converter for it. |
| Qwen3-ASR 0.6B (Apache-2.0, 850 MB) | Hex's pick for Chinese and other Asian languages; an LLM-decoder architecture with a very different Core ML host. |
| Orukeet, Fluid Speech Pro, Parakeet Ultra, Underdog Bark | Third-party fine-tunes of this same model, never badged by Hex. |

Whether it beats Unified English on a particular accent has not been measured here: the only accented sample tested is a synthetic one. Compare the two on your own recordings.

### Core ML — `models/parakeet-tdt-0.6b-v3/coreml/`

FluidAudio's `parakeetV3` bundle names, built with [`FluidInference/mobius`](https://github.com/FluidInference/mobius) at `1582afa` (`models/stt/parakeet-tdt-v3-0.6b/coreml`) and compiled with `xcrun coremlcompiler`.

| Bundle / File | Role | Weights | Size |
| --- | --- | --- | --- |
| `Preprocessor.mlmodelc` | 16 kHz PCM (up to 240,000 samples) → 128-bin log-mel `[1, 128, 1501]` | FP16 | 620 KB |
| `Encoder_v2.mlmodelc` | FastConformer encoder, fixed 15 s window → `[1, 1024, 188]`. **Use this one.** | int8 linear per-channel | 568 MB |
| `Encoder.mlmodelc` | Same encoder, the build FluidAudio loads by default | 6-bit palettized | 425 MB |
| `Decoder.mlmodelc` | 2-layer LSTM prediction network, one token per call | FP16 | 23 MB |
| `JointDecisionv3.mlmodelc` | Single-step TDT joint: `token_id`, `token_prob`, `duration`, `top_k_ids`, `top_k_logits` | FP16 | 12 MB |
| `parakeet_vocab.json` | 8,192 SentencePiece pieces as `{"<id>": "<piece>"}`; blank is id `8192` | JSON | 152 KB |
| `metadata.json` | Tensor shapes and decoding constants | JSON | 4 KB |

Only one encoder is needed. `Encoder_v2` reproduced NVIDIA's NeMo transcript character for character on all four test clips. `Encoder` is smaller but lossier: it changed one word on the Spanish clip and dropped a comma on another, and FluidAudio documents token corruption with this recipe ([FluidAudio#760](https://github.com/FluidInference/FluidAudio/issues/760)). It is included because `Encoder.mlmodelc` is the name FluidAudio's default precision loads.

Differences from the Unified English bundles that a host has to handle:

- **TDT, not plain RNN-T.** The joint returns a `duration` (0–4 frames). Advance the encoder frame by `duration` after each step; if it is 0 on a blank, or after 10 symbols on one frame, advance by 1. Feed the decoder only on non-blank tokens.
- **Blank and start token are `8192`**, not `1024`.
- **The vocabulary keeps SentencePiece's `▁` word marker**, like the Unified `vocab.json`. FluidInference's own published v3 file has a space in its place; the two are otherwise identical.
- **No streaming encoder.** Audio longer than 15 s has to be chunked by the host.
- **The preprocessor accepts any length from 1 to 240,000 samples**; padding to 240,000 also works.

[`scripts/parakeet-tdt-v3/verify_coreml_v3.py`](scripts/parakeet-tdt-v3/verify_coreml_v3.py) is a complete reference decode loop in about 40 lines of Python.

### GGUF — `models/parakeet-tdt-0.6b-v3/parakeet-tdt-0.6b-v3-Q8_0.gguf`

| Field | Value |
| --- | --- |
| **Size** | `739,508,704` bytes |
| **SHA-256** | `b01f684310cfb166c9ae3583118b5bb39fd9e85c1d2753b846aa04b708afb511` |
| **Tensors** | 697 (`424 F32`, `48 F16`, `225 Q8_0`) |

Import into desktop Hex with **Settings → Speech Model → Add model file…**.

All 697 tensors are byte-identical to the file Hex itself downloads (`handy-computer/parakeet-tdt-0.6b-v3-gguf` at `85ac09ea`). The two files differ only in three metadata capability flags that the newer converter writes as `false`, which is why the SHA-256 differs. That file was fetched for the comparison only and is not stored here.

### Verification

| Clip | NVIDIA NeMo reference | Core ML `Encoder_v2` | Core ML `Encoder` | GGUF Q8_0 |
| --- | --- | --- | --- | --- |
| English (TTS) | Hello from NVIDIA Parakeet version 3, built end to end from source. | identical | identical | identical |
| Spanish (TTS) | Hola, esta es una prueba de transcripción en español con el modelo para que ET. | identical | …con el modelo para KEET. | …con el modelo para KET. |
| Indian-accented English (TTS) | I am testing whether this multilingual model handles accented English speech correctly. | identical | identical | identical |
| 15 s real English speech | In the last seven days, we've signed the same number of contracts… | identical | one comma dropped | "HoloQ4" for "Hall of Q4", two commas dropped |

The clips are short, and three of them are synthetic speech. This checks that the conversions are faithful to NVIDIA's model, not how accurate the model is. The full Core ML transcripts are in [`coreml-verification.json`](models/parakeet-tdt-0.6b-v3/coreml-verification.json).

### Provenance

1. **Weights:** [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) at `541d1f99c6b0c3cd0b11a95167540bb8edefd82b`, file `parakeet-tdt-0.6b-v3.nemo` (`2,509,332,480` bytes), SHA-256 `3cbdc85877e668ca7b82d0d56770eb1fac76691f55d6b97545e8d61ca588d10d`, matching the digest NVIDIA's repository records.
2. **GGUF:** [`anomalyco/transcribe.cpp`](https://github.com/anomalyco/transcribe.cpp) at `5c01a045f55ba0068b61f1a82a2628aa7bf8919f`, built from source; its converter reads the `.nemo` archive directly.
3. **Core ML:** [`FluidInference/mobius`](https://github.com/FluidInference/mobius) at `1582afa3e67eca73240cf06df8aad1c63aa8d46c`, run in its locked environment (Python 3.10.12, nemo-toolkit 2.3.1, coremltools 9.0b1, torch 2.7.0), then Xcode 27.1's `coremlcompiler`.

Reproduce both with `./scripts/build-parakeet-tdt-v3.sh`.

The chain is pinned and checksummed from NVIDIA's file onward, but it is not hermetic: the conversions run third-party code (`transcribe.cpp`, `mobius`, NeMo, PyTorch, coremltools) fetched from GitHub and PyPI. The source repositories are pinned by commit and mobius's Python packages by its `uv.lock`; the GGUF converter's Python packages are not version-pinned.

## Parakeet Unified English 0.6B

### Core ML — `models/coreml/`

FluidAudio's `UnifiedConfig` layout, built with [`FluidInference/mobius`](https://github.com/FluidInference/mobius) at `1582afa` directly from NVIDIA's `.nemo` archive, per-channel INT8 quantized, and compiled with `xcrun coremlcompiler`:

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
- **Reproduce:** `./scripts/build-coreml-fluid.sh`

### GGUF — `models/parakeet-unified-en-0.6b-Q8_0.gguf`

| Field | Value |
| --- | --- |
| **Size** | `731,357,696` bytes (~731 MB) |
| **SHA-256** | `41762900886984bfa1283c38b2f20bd9ae9dd18d55a32fe71414af52e0e49e75` |
| **Tensors** | 961 (`688 F32`, `48 F16`, `225 Q8_0`) |

- **Reproduce:** `./scripts/build-model.sh`
- **Import into Hex Desktop:** **Settings → Speech Model → Add model file…**

### Provenance

1. **Weights:** [`nvidia/parakeet-unified-en-0.6b`](https://huggingface.co/nvidia/parakeet-unified-en-0.6b) at `fe53cd885760c96b6a5f51a0bfd362cb4584a98b`, file `parakeet-unified-en-0.6b.nemo` (`2,474,055,680` bytes), SHA-256 `ec23ed9150c8fde49072c3e2d61678ab903dbcef389d658db833420cbc1da35b`.
2. **Core ML:** [`FluidInference/mobius`](https://github.com/FluidInference/mobius) at `1582afa3e67eca73240cf06df8aad1c63aa8d46c` with [`NVIDIA-NeMo/NeMo`](https://github.com/NVIDIA-NeMo/NeMo) at `95f92737cfb8ee0123bb328b07a2d24c6d859aff`, then `xcrun coremlcompiler`.
3. **GGUF:** [`anomalyco/transcribe.cpp`](https://github.com/anomalyco/transcribe.cpp) at `5c01a045f55ba0068b61f1a82a2628aa7bf8919f`.
