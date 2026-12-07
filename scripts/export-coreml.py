#!/usr/bin/env python3
"""
End-to-end pure-PyTorch -> Apple Core ML exporter for NVIDIA's
nvidia/parakeet-unified-en-0.6b (.nemo archive).

Zero third-party model weights or NeMo runtime dependencies:
reads NVIDIA's official .nemo tar archive directly, loads all weights into
auditable PyTorch modules, verifies live transcription in PyTorch AND in
Apple Core ML, and exports 4 standalone .mlpackage models + vocab.json:

  1. ParakeetPreprocessor.mlpackage  (16 kHz PCM -> 128-bin normalized log-mel)
  2. ParakeetEncoder.mlpackage       (FastConformer 24-layer, INT8 weight-quantized)
  3. ParakeetDecoder.mlpackage       (2-layer RNN-T LSTM prediction network, FP16)
  4. ParakeetJoint.mlpackage         (RNN-T joint network -> 1025 logits, FP16)
  5. vocab.json                      (1024 SentencePiece BPE tokens; blank = 1024)
"""

from __future__ import annotations

import argparse
import io
import json
import math
import tarfile
import wave
from pathlib import Path

import coremltools as ct
import coremltools.optimize as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


# ---------------------------------------------------------------------------
# 1. Pure-PyTorch reconstruction of NVIDIA Parakeet Unified English 0.6B
# ---------------------------------------------------------------------------

class ParakeetPreprocessor(nn.Module):
    """Exact NeMo AudioToMelSpectrogramPreprocessor using Conv1d DFT basis."""

    def __init__(self, window: torch.Tensor, fb: torch.Tensor):
        super().__init__()
        self.n_fft = 512
        self.win_length = 400
        self.hop_length = 160
        self.preemph = 0.97
        self.log_zero_guard = float(2 ** -24)

        # Center 400-sample Hann window inside 512-sample FFT frame (matches torch.stft)
        pad_left = (self.n_fft - self.win_length) // 2
        win_padded = torch.zeros(self.n_fft, dtype=torch.float32)
        win_padded[pad_left : pad_left + self.win_length] = window.float()

        # Real and imaginary DFT basis matrices: [257, 1, 512]
        n_freqs = self.n_fft // 2 + 1
        k = torch.arange(n_freqs, dtype=torch.float32).unsqueeze(1)
        n = torch.arange(self.n_fft, dtype=torch.float32).unsqueeze(0)
        angles = 2.0 * math.pi * k * n / self.n_fft
        cos_basis = (torch.cos(angles) * win_padded.unsqueeze(0)).unsqueeze(1)
        sin_basis = (-torch.sin(angles) * win_padded.unsqueeze(0)).unsqueeze(1)

        self.register_buffer("cos_basis", cos_basis)
        self.register_buffer("sin_basis", sin_basis)
        self.register_buffer("fb", fb.squeeze(0).float())  # [128, 257]

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        # audio: [1, S] float32 in [-1, 1]
        # Pre-emphasis: y[0] = x[0], y[t] = x[t] - 0.97 * x[t-1]
        x = torch.cat([audio[:, :1], audio[:, 1:] - self.preemph * audio[:, :-1]], dim=1)
        # Center padding for STFT (n_fft // 2 = 256)
        x = F.pad(x.unsqueeze(1), (self.n_fft // 2, self.n_fft // 2), mode="constant", value=0.0)
        real = F.conv1d(x, self.cos_basis, stride=self.hop_length)  # [1, 257, T]
        imag = F.conv1d(x, self.sin_basis, stride=self.hop_length)  # [1, 257, T]
        power = real * real + imag * imag                           # [1, 257, T]
        mel = torch.matmul(self.fb, power)                          # [1, 128, T]
        log_mel = torch.log(mel + self.log_zero_guard)

        # Per-feature normalization (matching NeMo's Bessel-corrected std)
        mean = log_mel.mean(dim=-1, keepdim=True)
        diff = log_mel - mean
        t_len = log_mel.shape[-1]
        var = (diff * diff).sum(dim=-1, keepdim=True) / torch.clamp(
            torch.tensor(t_len, dtype=log_mel.dtype, device=log_mel.device) - 1.0, min=1.0
        )
        std = torch.sqrt(var) + 1e-5
        return diff / std


class ConvSubsampling(nn.Module):
    """FastConformer 8x depthwise-striding Conv2d subsampling."""

    def __init__(self, feat_in: int = 128, d_model: int = 1024, conv_channels: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, conv_channels, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(conv_channels, conv_channels, kernel_size=3, stride=2, padding=1, groups=conv_channels),
            nn.Conv2d(conv_channels, conv_channels, kernel_size=1, stride=1, padding=0),
            nn.ReLU(),
            nn.Conv2d(conv_channels, conv_channels, kernel_size=3, stride=2, padding=1, groups=conv_channels),
            nn.Conv2d(conv_channels, conv_channels, kernel_size=1, stride=1, padding=0),
            nn.ReLU(),
        )
        out_freq = feat_in // 8
        self.out = nn.Linear(conv_channels * out_freq, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, 128]
        x = self.conv(x.unsqueeze(1))  # [B, 256, T_enc, 16]
        b, c, t, f = x.shape
        x = x.transpose(1, 2).reshape(b, t, c * f)
        return self.out(x)


class FeedForward(nn.Module):
    def __init__(self, d_model: int = 1024, d_ff: int = 4096):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.silu(self.linear1(x)))


class RelPosMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int = 1024, n_heads: int = 8):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.s_d_k = math.sqrt(self.d_k)
        self.linear_q = nn.Linear(d_model, d_model)
        self.linear_k = nn.Linear(d_model, d_model)
        self.linear_v = nn.Linear(d_model, d_model)
        self.linear_out = nn.Linear(d_model, d_model)
        self.linear_pos = nn.Linear(d_model, d_model, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(n_heads, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.zeros(n_heads, self.d_k))

    def rel_shift(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, T, 2T-1]
        b, h, qlen, pos_len = x.shape
        x = F.pad(x, (1, 0))                # [B, H, T, 2T]
        x = x.reshape(b, h, pos_len + 1, qlen)
        x = x[:, :, 1:, :].reshape(b, h, qlen, pos_len)
        return x[:, :, :, :qlen]

    def forward(self, x: torch.Tensor, pos_emb: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.linear_q(x).reshape(b, t, self.n_heads, self.d_k)
        k = self.linear_k(x).reshape(b, t, self.n_heads, self.d_k).transpose(1, 2)
        v = self.linear_v(x).reshape(b, t, self.n_heads, self.d_k).transpose(1, 2)
        p = self.linear_pos(pos_emb).reshape(1, -1, self.n_heads, self.d_k).transpose(1, 2)

        q_u = (q + self.pos_bias_u).transpose(1, 2)
        q_v = (q + self.pos_bias_v).transpose(1, 2)

        ac = torch.matmul(q_u, k.transpose(-2, -1))
        bd = self.rel_shift(torch.matmul(q_v, p.transpose(-2, -1)))
        scores = (ac + bd) / self.s_d_k
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, self.n_heads * self.d_k)
        return self.linear_out(out)


class ConformerConvModule(nn.Module):
    def __init__(self, d_model: int = 1024, kernel_size: int = 9):
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.depthwise_conv = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, groups=d_model
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        x = x.transpose(1, 2)
        x = self.pointwise_conv1(x)
        x = F.glu(x, dim=1)
        x = self.depthwise_conv(x)
        x = self.batch_norm(x)
        x = F.silu(x)
        x = self.pointwise_conv2(x)
        return x.transpose(1, 2)


class ConformerLayer(nn.Module):
    def __init__(self, d_model: int = 1024, d_ff: int = 4096, n_heads: int = 8, conv_kernel: int = 9):
        super().__init__()
        self.norm_feed_forward1 = nn.LayerNorm(d_model)
        self.feed_forward1 = FeedForward(d_model, d_ff)
        self.norm_self_att = nn.LayerNorm(d_model)
        self.self_attn = RelPosMultiHeadAttention(d_model, n_heads)
        self.norm_conv = nn.LayerNorm(d_model)
        self.conv = ConformerConvModule(d_model, conv_kernel)
        self.norm_feed_forward2 = nn.LayerNorm(d_model)
        self.feed_forward2 = FeedForward(d_model, d_ff)
        self.norm_out = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, pos_emb: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), pos_emb)
        x = x + self.conv(self.norm_conv(x))
        x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        return self.norm_out(x)


class FastConformerEncoder(nn.Module):
    def __init__(self, n_layers: int = 24, d_model: int = 1024, max_len: int = 1024):
        super().__init__()
        self.d_model = d_model
        self.xscale = math.sqrt(d_model)
        self.max_len = max_len
        self.pre_encode = ConvSubsampling(128, d_model, 256)
        self.layers = nn.ModuleList([ConformerLayer(d_model, 4096, 8, 9) for _ in range(n_layers)])

        # Precompute NeMo RelPositionalEncoding table of length 2*max_len - 1
        pos_pos = torch.arange(max_len - 1, -1, -1, dtype=torch.float32).unsqueeze(1)
        pos_neg = torch.arange(-1, -max_len, -1, dtype=torch.float32).unsqueeze(1)
        positions = torch.cat([pos_pos, pos_neg], dim=0)  # [2*max_len - 1, 1]
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(2 * max_len - 1, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(positions * div_term)
        pe[:, 1::2] = torch.cos(positions * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, 2*max_len - 1, d_model]

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: [1, 128, T]
        x = self.pre_encode(mel.transpose(1, 2))  # [1, T_enc, 1024]
        x = x * self.xscale
        t = x.shape[1]
        pos_emb = self.pe[:, self.max_len - t : self.max_len + t - 1, :]
        for layer in self.layers:
            x = layer(x, pos_emb)
        return x.transpose(1, 2)  # [1, 1024, T_enc]


class RNNTDecoder(nn.Module):
    """Single-step RNN-T prediction network (2-layer LSTM)."""

    def __init__(self, vocab_size: int = 1024, pred_hidden: int = 640, num_layers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size + 1, pred_hidden, padding_idx=vocab_size)
        self.lstm = nn.LSTM(pred_hidden, pred_hidden, num_layers=num_layers, batch_first=True)

    def forward(
        self, target: torch.Tensor, h_in: torch.Tensor, c_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # target: [1, 1] int32, h_in/c_in: [2, 1, 640]
        emb = self.embed(target.long())  # [1, 1, 640]
        out, (h_out, c_out) = self.lstm(emb, (h_in, c_in))
        return out.transpose(1, 2), h_out, c_out  # [1, 640, 1], [2, 1, 640], [2, 1, 640]


class RNNTJoint(nn.Module):
    """Single-step RNN-T joint network."""

    def __init__(self, enc_hidden: int = 1024, pred_hidden: int = 640, joint_hidden: int = 640, num_classes: int = 1025):
        super().__init__()
        self.enc = nn.Linear(enc_hidden, joint_hidden)
        self.pred = nn.Linear(pred_hidden, joint_hidden)
        self.out = nn.Linear(joint_hidden, num_classes)

    def forward(self, encoder_step: torch.Tensor, decoder_step: torch.Tensor) -> torch.Tensor:
        # encoder_step: [1, 1024, 1], decoder_step: [1, 640, 1]
        e = self.enc(encoder_step.transpose(1, 2))   # [1, 1, 640]
        p = self.pred(decoder_step.transpose(1, 2))  # [1, 1, 640]
        return self.out(F.relu(e + p))               # [1, 1, 1025]


# ---------------------------------------------------------------------------
# 2. Load weights directly from NVIDIA's .nemo archive
# ---------------------------------------------------------------------------

def load_from_nemo(nemo_path: Path):
    with tarfile.open(nemo_path) as tf:
        cfg = yaml.safe_load(tf.extractfile("./model_config.yaml").read())
        sd = torch.load(
            io.BytesIO(tf.extractfile("./model_weights.ckpt").read()),
            map_location="cpu",
            weights_only=False,
        )

    vocab: list[str] = list(cfg["joint"]["vocabulary"])
    assert len(vocab) == 1024, f"Expected 1024 vocab tokens, got {len(vocab)}"

    preprocessor = ParakeetPreprocessor(
        sd["preprocessor.featurizer.window"],
        sd["preprocessor.featurizer.fb"],
    ).eval()

    encoder = FastConformerEncoder(n_layers=24, d_model=1024, max_len=1024).eval()
    enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    missing, unexpected = encoder.load_state_dict(enc_sd, strict=False)
    assert not unexpected, f"Unexpected encoder keys: {unexpected}"
    assert missing == ["pe"], f"Missing encoder keys: {missing}"

    decoder = RNNTDecoder(vocab_size=1024, pred_hidden=640, num_layers=2).eval()
    dec_sd = {
        "embed.weight": sd["decoder.prediction.embed.weight"],
        "lstm.weight_ih_l0": sd["decoder.prediction.dec_rnn.lstm.weight_ih_l0"],
        "lstm.weight_hh_l0": sd["decoder.prediction.dec_rnn.lstm.weight_hh_l0"],
        "lstm.bias_ih_l0": sd["decoder.prediction.dec_rnn.lstm.bias_ih_l0"],
        "lstm.bias_hh_l0": sd["decoder.prediction.dec_rnn.lstm.bias_hh_l0"],
        "lstm.weight_ih_l1": sd["decoder.prediction.dec_rnn.lstm.weight_ih_l1"],
        "lstm.weight_hh_l1": sd["decoder.prediction.dec_rnn.lstm.weight_hh_l1"],
        "lstm.bias_ih_l1": sd["decoder.prediction.dec_rnn.lstm.bias_ih_l1"],
        "lstm.bias_hh_l1": sd["decoder.prediction.dec_rnn.lstm.bias_hh_l1"],
    }
    decoder.load_state_dict(dec_sd, strict=True)
    # Ensure blank_as_pad row (1024) is exact zeros
    with torch.no_grad():
        decoder.embed.weight[1024].zero_()

    joint = RNNTJoint(1024, 640, 640, 1025).eval()
    joint_sd = {
        "enc.weight": sd["joint.enc.weight"],
        "enc.bias": sd["joint.enc.bias"],
        "pred.weight": sd["joint.pred.weight"],
        "pred.bias": sd["joint.pred.bias"],
        "out.weight": sd["joint.joint_net.2.weight"],
        "out.bias": sd["joint.joint_net.2.bias"],
    }
    joint.load_state_dict(joint_sd, strict=True)

    return preprocessor, encoder, decoder, joint, vocab


# ---------------------------------------------------------------------------
# 3. Greedy RNN-T decoding helper (for PyTorch & Core ML verification)
# ---------------------------------------------------------------------------

def load_wav_16k_mono(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getframerate() == 16000 and wf.getsampwidth() == 2
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    return (pcm.astype(np.float32) / 32768.0)[None, :]


def decode_tokens(ids: list[int], vocab: list[str]) -> str:
    return "".join(vocab[i] for i in ids).replace("▁", " ").strip()


@torch.no_grad()
def transcribe_pytorch(audio_np: np.ndarray, pre, enc, dec, jnt, vocab: list[str]) -> str:
    audio = torch.from_numpy(audio_np)
    mel = pre(audio)
    enc_out = enc(mel)  # [1, 1024, T_enc]
    t_enc = enc_out.shape[2]

    blank = 1024
    h = torch.zeros(2, 1, 640, dtype=torch.float32)
    c = torch.zeros(2, 1, 640, dtype=torch.float32)
    dec_out, h, c = dec(torch.tensor([[blank]], dtype=torch.int32), h, c)

    tokens: list[int] = []
    for t in range(t_enc):
        enc_step = enc_out[:, :, t : t + 1]
        for _ in range(10):
            logits = jnt(enc_step, dec_out)
            pred = int(logits[0, 0].argmax().item())
            if pred == blank:
                break
            tokens.append(pred)
            dec_out, h, c = dec(torch.tensor([[pred]], dtype=torch.int32), h, c)
    return decode_tokens(tokens, vocab)


def transcribe_coreml(audio_np: np.ndarray, pre_ml, enc_ml, dec_ml, jnt_ml, vocab: list[str]) -> str:
    mel = pre_ml.predict({"audio": audio_np.astype(np.float32)})["mel"]
    enc_out = enc_ml.predict({"mel": mel.astype(np.float32)})["encoder_out"]
    t_enc = enc_out.shape[2]

    blank = 1024
    h = np.zeros((2, 1, 640), dtype=np.float32)
    c = np.zeros((2, 1, 640), dtype=np.float32)
    res = dec_ml.predict({"target": np.array([[blank]], dtype=np.int32), "h_in": h, "c_in": c})
    dec_out, h, c = res["decoder_out"], res["h_out"], res["c_out"]

    tokens: list[int] = []
    for t in range(t_enc):
        enc_step = enc_out[:, :, t : t + 1].astype(np.float32)
        for _ in range(10):
            logits = jnt_ml.predict({"encoder_step": enc_step, "decoder_step": dec_out.astype(np.float32)})["logits"]
            pred = int(np.argmax(logits[0, 0]))
            if pred == blank:
                break
            tokens.append(pred)
            res = dec_ml.predict({"target": np.array([[pred]], dtype=np.int32), "h_in": h, "c_in": c})
            dec_out, h, c = res["decoder_out"], res["h_out"], res["c_out"]
    return decode_tokens(tokens, vocab)


# ---------------------------------------------------------------------------
# 4. Core ML conversion
# ---------------------------------------------------------------------------

def export_coreml(nemo_path: Path, out_dir: Path, test_wav: Path | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"==> Loading NVIDIA weights from {nemo_path}...")
    pre, enc, dec, jnt, vocab = load_from_nemo(nemo_path)

    if test_wav is not None:
        audio_np = load_wav_16k_mono(test_wav)
        pt_text = transcribe_pytorch(audio_np, pre, enc, dec, jnt, vocab)
        print(f"==> PyTorch verification transcript: {pt_text!r}")

    # Save vocab.json
    vocab_path = out_dir / "vocab.json"
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"==> Wrote {vocab_path} ({len(vocab)} tokens)")

    target_os = ct.target.macOS15

    # 1. Preprocessor
    print("==> Exporting ParakeetPreprocessor.mlpackage...")
    ex_audio = torch.randn(1, 16000 * 5, dtype=torch.float32)
    traced_pre = torch.jit.trace(pre, (ex_audio,))
    pre_ml = ct.convert(
        traced_pre,
        inputs=[
            ct.TensorType(
                name="audio",
                shape=ct.Shape(shape=(1, ct.RangeDim(lower_bound=1600, upper_bound=480000, default=80000))),
                dtype=np.float32,
            )
        ],
        outputs=[ct.TensorType(name="mel", dtype=np.float32)],
        minimum_deployment_target=target_os,
        compute_precision=ct.precision.FLOAT32,
    )
    pre_ml.short_description = "NVIDIA Parakeet Unified EN 0.6B — 128-bin log-mel preprocessor"
    pre_path = out_dir / "ParakeetPreprocessor.mlpackage"
    pre_ml.save(str(pre_path))

    # 2. Encoder (INT8 linear symmetric weight quantization -> ~600 MB)
    print("==> Exporting ParakeetEncoder.mlpackage (tracing + INT8 weight quantization)...")
    ex_mel = torch.randn(1, 128, 500, dtype=torch.float32)
    traced_enc = torch.jit.trace(enc, (ex_mel,))
    enc_ml = ct.convert(
        traced_enc,
        inputs=[
            ct.TensorType(
                name="mel",
                shape=ct.Shape(shape=(1, 128, ct.RangeDim(lower_bound=16, upper_bound=3008, default=500))),
                dtype=np.float32,
            )
        ],
        outputs=[ct.TensorType(name="encoder_out", dtype=np.float32)],
        minimum_deployment_target=target_os,
        compute_precision=ct.precision.FLOAT16,
    )
    op_cfg = cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", weight_threshold=512)
    q_cfg = cto.coreml.OptimizationConfig(global_config=op_cfg)
    enc_ml = cto.coreml.linear_quantize_weights(enc_ml, config=q_cfg)
    enc_ml.short_description = "NVIDIA Parakeet Unified EN 0.6B — FastConformer 24L encoder (INT8)"
    enc_path = out_dir / "ParakeetEncoder.mlpackage"
    enc_ml.save(str(enc_path))

    # 3. Decoder (FP16)
    print("==> Exporting ParakeetDecoder.mlpackage...")
    ex_tok = torch.tensor([[1024]], dtype=torch.int32)
    ex_h = torch.zeros(2, 1, 640, dtype=torch.float32)
    ex_c = torch.zeros(2, 1, 640, dtype=torch.float32)
    traced_dec = torch.jit.trace(dec, (ex_tok, ex_h, ex_c))
    dec_ml = ct.convert(
        traced_dec,
        inputs=[
            ct.TensorType(name="target", shape=(1, 1), dtype=np.int32),
            ct.TensorType(name="h_in", shape=(2, 1, 640), dtype=np.float32),
            ct.TensorType(name="c_in", shape=(2, 1, 640), dtype=np.float32),
        ],
        outputs=[
            ct.TensorType(name="decoder_out", dtype=np.float32),
            ct.TensorType(name="h_out", dtype=np.float32),
            ct.TensorType(name="c_out", dtype=np.float32),
        ],
        minimum_deployment_target=target_os,
        compute_precision=ct.precision.FLOAT16,
    )
    dec_ml.short_description = "NVIDIA Parakeet Unified EN 0.6B — RNN-T 2-layer LSTM decoder (FP16)"
    dec_path = out_dir / "ParakeetDecoder.mlpackage"
    dec_ml.save(str(dec_path))

    # 4. Joint (FP16)
    print("==> Exporting ParakeetJoint.mlpackage...")
    ex_es = torch.randn(1, 1024, 1, dtype=torch.float32)
    ex_ds = torch.randn(1, 640, 1, dtype=torch.float32)
    traced_jnt = torch.jit.trace(jnt, (ex_es, ex_ds))
    jnt_ml = ct.convert(
        traced_jnt,
        inputs=[
            ct.TensorType(name="encoder_step", shape=(1, 1024, 1), dtype=np.float32),
            ct.TensorType(name="decoder_step", shape=(1, 640, 1), dtype=np.float32),
        ],
        outputs=[ct.TensorType(name="logits", dtype=np.float32)],
        minimum_deployment_target=target_os,
        compute_precision=ct.precision.FLOAT16,
    )
    jnt_ml.short_description = "NVIDIA Parakeet Unified EN 0.6B — RNN-T joint network (FP16)"
    jnt_path = out_dir / "ParakeetJoint.mlpackage"
    jnt_ml.save(str(jnt_path))

    if test_wav is not None:
        print("==> Running live Apple Core ML inference verification...")
        pre_disk = ct.models.MLModel(str(pre_path))
        enc_disk = ct.models.MLModel(str(enc_path))
        dec_disk = ct.models.MLModel(str(dec_path))
        jnt_disk = ct.models.MLModel(str(jnt_path))
        cm_text = transcribe_coreml(audio_np, pre_disk, enc_disk, dec_disk, jnt_disk, vocab)
        print(f"==> Core ML verification transcript: {cm_text!r}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("nemo_path", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--test-wav", type=Path, default=None)
    args = p.parse_args()
    export_coreml(args.nemo_path, args.out_dir, args.test_wav)


if __name__ == "__main__":
    main()
