#!/usr/bin/env python3
"""End-to-end check of the compiled Parakeet TDT v3 Core ML bundles.

Runs each WAV through Preprocessor -> Encoder -> Decoder + JointDecisionv3 with a TDT
greedy decode (the loop a Swift host runs) and compares the transcript with NVIDIA's
NeMo reference loaded from the same .nemo archive.
"""
import argparse
import json
import re
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import soundfile as sf

WINDOW = 240_000  # 15 s at 16 kHz
MAX_SYMBOLS_PER_STEP = 10


def load(bundle_dir: Path, name: str):
    return ct.models.CompiledMLModel(str(bundle_dir / name), compute_units=ct.ComputeUnit.CPU_AND_NE)


def transcribe(models, vocab, blank, wav: Path):
    pre, enc, dec, joint = models
    audio, sr = sf.read(str(wav), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    assert sr == 16000, f"{wav}: expected 16 kHz, got {sr}"
    n = min(len(audio), WINDOW)
    padded = np.zeros((1, WINDOW), dtype=np.float32)
    padded[0, :n] = audio[:n]

    mel = pre.predict({"audio_signal": padded, "audio_length": np.array([n], dtype=np.int32)})
    out = enc.predict({"mel": mel["mel"], "mel_length": mel["mel_length"].astype(np.int32)})
    encoder, enc_len = out["encoder"], int(out["encoder_length"][0])

    def step_decoder(token, h, c):
        d = dec.predict({
            "targets": np.array([[token]], dtype=np.int32),
            "target_length": np.array([1], dtype=np.int32),
            "h_in": h,
            "c_in": c,
        })
        return d["decoder"], d["h_out"], d["c_out"]

    h = np.zeros((2, 1, 640), dtype=np.float32)
    c = np.zeros((2, 1, 640), dtype=np.float32)
    dec_out, h, c = step_decoder(blank, h, c)

    tokens, t, emitted = [], 0, 0
    while t < enc_len:
        j = joint.predict({
            "encoder_step": np.ascontiguousarray(encoder[:, :, t : t + 1]),
            "decoder_step": dec_out,
        })
        token = int(j["token_id"].reshape(-1)[0])
        duration = int(j["duration"].reshape(-1)[0])
        if token != blank:
            tokens.append(token)
            dec_out, h, c = step_decoder(token, h, c)
            emitted += 1
        if duration == 0 and (token == blank or emitted >= MAX_SYMBOLS_PER_STEP):
            duration = 1
        if duration > 0:
            emitted = 0
        t += duration
    text = "".join(vocab[str(tok)] for tok in tokens).replace("▁", " ").strip()
    return text


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle-dir", type=Path, required=True)
    p.add_argument("--nemo", type=Path, required=True)
    p.add_argument("--encoders", nargs="+", default=["Encoder_v2.mlmodelc", "Encoder.mlmodelc"])
    p.add_argument("--report", type=Path)
    p.add_argument("wavs", nargs="+", type=Path)
    args = p.parse_args()

    vocab = json.loads((args.bundle_dir / "parakeet_vocab.json").read_text(encoding="utf-8"))
    blank = len(vocab)

    import nemo.collections.asr as nemo_asr

    ref_model = nemo_asr.models.EncDecRNNTBPEModel.restore_from(str(args.nemo), map_location="cpu").eval()
    refs = [h.text if hasattr(h, "text") else h for h in ref_model.transcribe([str(w) for w in args.wavs], verbose=False)]
    del ref_model

    pre = load(args.bundle_dir, "Preprocessor.mlmodelc")
    dec = load(args.bundle_dir, "Decoder.mlmodelc")
    joint = load(args.bundle_dir, "JointDecisionv3.mlmodelc")

    report, ok = [], True
    for enc_name in args.encoders:
        if not (args.bundle_dir / enc_name).exists():
            continue
        enc = load(args.bundle_dir, enc_name)
        print(f"\n=== {enc_name} ===")
        for wav, ref in zip(args.wavs, refs):
            start = time.perf_counter()
            hyp = transcribe((pre, enc, dec, joint), vocab, blank, wav)
            ms = (time.perf_counter() - start) * 1000
            exact = hyp == ref
            words = normalize(hyp) == normalize(ref)
            ok &= words
            print(f"[{wav.name}] {ms:.0f} ms  exact={exact} words={words}\n  NeMo  : {ref}\n  CoreML: {hyp}")
            report.append({"encoder": enc_name, "audio": wav.name, "nemo": ref, "coreml": hyp,
                           "exact_match": exact, "word_match": words})
    if args.report:
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nALL WORD-MATCH:", ok)


if __name__ == "__main__":
    main()
