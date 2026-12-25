#!/usr/bin/env python3
"""Why the 16-bit winner changes: Gemma-1B 16-bit speed per thread count, per amount of foreign load, and RAM read speed.

Usage: PQ_ROOT=~/pqbench python3 summarize_threads.py OUT.json NAME=RAM.txt:SESSION[,SESSION...] [NAME=...]
RAM.txt holds the output of membw.c. Only clean blocks count. Every session is one row, with its own thread count.
"""
import json, os, re, statistics as st, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_local import add_sampling  # noqa: E402

RES = Path(os.environ.get("PQ_ROOT", str(Path.home() / "pqbench"))) / "results"
NAMES = ("QNM_16bit_softmax", "GGUF_F16", "GGUF_BF16")


def row(session):
    d = json.loads((RES / session / "speed_session.json").read_text())
    add_sampling(d["runs"], RES / session)
    runs = [r for r in d["runs"] if r["clean_block"] and r["variant"] in NAMES]
    tok = {v: round(st.mean(r["avg_decode_tok_s"] for r in runs if r["variant"] == v), 2) for v in NAMES}
    return {"threads": d["protocol"]["threads"], "clean_blocks": len({r["block"] for r in runs}),
            "foreign_pct_mean": round(st.mean(r["foreign_pct"] for r in runs), 1), "tok_s": tok,
            "gguf_file_gb": round(max(r["file_bytes"] for r in runs if r["variant"] == "GGUF_BF16") / 1e9, 3)}


def main():
    out = {}
    for arg in sys.argv[2:]:
        name, _, rest = arg.partition("=")
        ram, _, sessions = rest.partition(":")
        gb = re.findall(r"threads (\d+) baca RAM ([\d.]+) GB/s", (RES / ram).read_text())
        out[name] = {"ram_read_gb_s": {t: float(v) for t, v in gb}, "sessions": [row(s) for s in sessions.split(",")]}
    p = Path(__file__).resolve().parents[2] / "data" / sys.argv[1]
    p.write_text(json.dumps({"generated": time.strftime("%Y-%m-%d"), "machines": out}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
