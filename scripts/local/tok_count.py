#!/usr/bin/env python3
"""Count tokens of a text with a model's Hugging Face tokenizer (no special tokens).

Source is a model directory with tokenizer.json, or a .qnm file whose embedded
metadata holds tokenizer.json (read directly, no downloaded code is run).
Prints one integer. Used by ppl_session.py as a tokenizer sanity check.

Usage: python tok_count.py <model_dir | model.qnm> <text_file>
"""
import struct, sys
from pathlib import Path

from tokenizers import Tokenizer


def qnm_tokenizer_json(path):
    with open(path, "rb") as f:
        if f.read(4) != b"QNM1":
            raise SystemExit("not a QNM1 file")
        blob = f.read(struct.unpack("<Q", f.read(8))[0])
    n, off = struct.unpack("<I", blob[:4])[0], 4
    for _ in range(n):
        ln = struct.unpack("<Q", blob[off:off + 8])[0]; off += 8
        name = blob[off:off + ln].decode("utf-8"); off += ln
        ld = struct.unpack("<Q", blob[off:off + 8])[0]; off += 8
        if name == "tokenizer.json":
            return blob[off:off + ld].decode("utf-8")
        off += ld
    raise SystemExit("tokenizer.json not embedded")


def main():
    src, text = Path(sys.argv[1]), Path(sys.argv[2]).read_text(encoding="utf-8")
    tok = (Tokenizer.from_str(qnm_tokenizer_json(src)) if src.suffix == ".qnm"
           else Tokenizer.from_file(str(src / "tokenizer.json")))
    print(len(tok.encode(text, add_special_tokens=False).ids))


if __name__ == "__main__":
    main()
