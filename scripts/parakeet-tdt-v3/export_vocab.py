#!/usr/bin/env python3
"""Write FluidAudio's `parakeet_vocab.json` ({"<id>": "<piece>"}) from the SentencePiece
model inside NVIDIA's .nemo archive. The blank token is id == vocab size and is not listed."""
import json
import sys
import tarfile
from pathlib import Path

import sentencepiece as spm

nemo_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
with tarfile.open(nemo_path) as tar:
    members = [m for m in tar.getmembers() if m.name.endswith("tokenizer.model")]
    if len(members) != 1:
        raise SystemExit(f"expected one tokenizer.model in {nemo_path}, found {[m.name for m in members]}")
    proto = tar.extractfile(members[0]).read()

sp = spm.SentencePieceProcessor(model_proto=proto)
vocab = {str(i): sp.id_to_piece(i) for i in range(sp.get_piece_size())}
out_path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"wrote {out_path} ({len(vocab)} pieces)")
