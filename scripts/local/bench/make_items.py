#!/usr/bin/env python3
"""Build one token file per model family. Every runtime scores exactly these token ids.

  hellaswag  500 validation questions drawn with a fixed seed, zero-shot, scored by log-likelihood,
             prompt as in lm-evaluation-harness
  wiki       16 windows of [BOS] + 512 WikiText-2 tokens

File format, one item per 2 + K lines:
  I <id> <n_ctx> <K>
  <ctx ids>
  <ids of choice k>          (K lines)
Scorers print "R <id> <k> lp,argmax lp,argmax ..." with one pair per choice token.
<family>.meta.json holds the answer, the first scored token and the byte length of each choice.

Usage: PQ_ROOT=~/pqbench python make_items.py     (needs pyarrow and tokenizers)
"""
import json, os, random, re, sys, urllib.request
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tok_count import qnm_tokenizer_json  # noqa: E402

ROOT = Path(os.environ.get("PQ_ROOT", Path.home() / "pqbench"))
OUT = ROOT / "data/bench"
N, SEED, WINDOWS, WIN = 500, 20261222, 16, 512
HF = "https://huggingface.co/datasets/{}/resolve/refs%2Fconvert%2Fparquet/{}/0000.parquet"
SET, SPLIT = "Rowan/hellaswag", "default/validation"
FAMILIES = {"gemma": (ROOT / "models/gemma-3-270m-it-qnm-4bit/tokenizer.json", "<bos>"),
            "lfm3": (ROOT / "models/LFM3-1.7B-qnm/model.qnm", "<|startoftext|>")}


def hs(t):
    t = t.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", t).replace("  ", " ")


def questions():
    """-> list of ([(context, continuation), ...], index of the right answer)"""
    f = OUT / "hellaswag.parquet"
    if not f.exists():
        urllib.request.urlretrieve(HF.format(SET, SPLIT), f)
    out = []
    for r in random.Random(SEED).sample(pq.read_table(f).to_pylist(), 1000)[:N]:
        c = hs(f"{r['activity_label']}: {r['ctx_a']} {r['ctx_b'].capitalize()}")
        out.append(([(c, " " + hs(e)) for e in r["endings"]], int(r["label"])))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    qs = questions()
    text = (ROOT / "data/wikitext2_test_sample.txt").read_text(encoding="utf-8")
    for fam, (src, bos_tok) in FAMILIES.items():
        tok = Tokenizer.from_str(qnm_tokenizer_json(src)) if src.suffix == ".qnm" else Tokenizer.from_file(str(src))
        bos = tok.token_to_id(bos_tok)
        assert bos is not None, (fam, bos_tok)
        enc = lambda t: tok.encode(t, add_special_tokens=False).ids  # noqa: E731
        lines, meta, total = [], {}, 0

        def add(iid, ctx, choices):
            nonlocal total
            lines.append(f"I {iid} {len(ctx)} {len(choices)}")
            lines.extend(" ".join(map(str, x)) for x in [ctx] + choices)
            total += len(ctx) + sum(map(len, choices))

        ids = enc(text)
        for w in range(WINDOWS):
            add(f"wiki-{w}", [bos], [ids[w * WIN:(w + 1) * WIN]])
        for i, (pairs, gold) in enumerate(qs):
            full = [[bos] + enc(c + t) for c, t in pairs]
            start = [min(1 + len(enc(c)), len(f) - 1) for (c, _), f in zip(pairs, full)]
            n = min(start)  # shared prefix, never past the first scored token
            while any(f[:n] != full[0][:n] for f in full):
                n -= 1
            add(f"hellaswag-{i}", full[0][:n], [f[n:] for f in full])
            meta[f"hellaswag-{i}"] = {"gold": gold, "skip": [s - n for s in start],
                                   "bytes": [len(t.encode()) for _, t in pairs]}
        (OUT / f"{fam}.items").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        (OUT / f"{fam}.meta.json").write_text(json.dumps(meta), encoding="utf-8")
        print(fam, "bos", bos, "items", len(meta) + WINDOWS, "tokens", total)


if __name__ == "__main__":
    main()
