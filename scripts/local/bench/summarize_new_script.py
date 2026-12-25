#!/usr/bin/env python3
"""The newer 16-bit script (chat_runtime_int16_split4.py) next to the one used in the main results.

Reads the speed session of pair gemma1b_16bit_new and the 16 WikiText windows scored by score_gemma.py with
kinds v2_avx2, v2_int4 and v2_vnni-int8, and writes data/local_16bit_new_script.json.
vnni-int8 needs a CPU with AVX-VNNI. Without one, only its quality is known, from int8_without_vnni.py.

Usage: PQ_ROOT=~/pqbench python summarize_new_script.py [speed session name] [output file name]
With an output name only the speed is written, for a second machine.
"""
import json, math, os, statistics as st, sys, time
from pathlib import Path

ROOT = Path(os.environ.get("PQ_ROOT", Path.home() / "pqbench"))
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts/local"))
from summarize_local import add_sampling  # noqa: E402


def windows(f):
    rows = {}
    for ln in f.read_text(encoding="utf-8").splitlines():
        p = ln.split()
        if p and p[0] == "R" and p[1].startswith("wiki-"):
            rows[p[1]] = [(float(a), int(b)) for a, b in (x.split(",") for x in p[3:])]
    return rows


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "speed_paired_16bit_new"
    runs = json.loads((ROOT / f"results/{name}/speed_session.json").read_text())["runs"]
    add_sampling(runs, ROOT / "results" / name)  # same timing rule as the main table
    blocks = {}
    for r in runs:
        if r["clean_block"]:
            blocks.setdefault(r["block"], {}).setdefault(r["variant"], []).append(r["avg_decode_tok_s"])
    mean = {b: {v: st.mean(x) for v, x in q.items()} for b, q in blocks.items()}
    speed = {v: {"mean_tok_s": round(st.mean(q[v] for q in mean.values()), 2),
                 "gguf_over_qnm": round(st.median(q["GGUF_F16"] / q[v] for q in mean.values()), 3)}
             for v in next(iter(mean.values()))}
    out = {"generated": time.strftime("%Y-%m-%d"), "script": "chat_runtime_int16_split4.py", "attention": "softmax",
           "clean_blocks": len(blocks), "all_blocks": len({r["block"] for r in runs}), "speed": speed, "quality": {}}
    if len(sys.argv) > 2:
        del out["quality"]
        (REPO / "data" / sys.argv[2]).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
        return
    ref = windows(ROOT / "results/bench/gemma1b__REF.txt")
    for mode in ("avx2", "int4", "vnni-int8"):
        f = ROOT / f"results/bench/gemma1b__QNM_16bit_new_{mode}.txt"
        got = windows(f) if f.exists() else {}
        if set(got) != set(ref):
            print(f"[lewati] {mode}, baru {len(got)} dari {len(ref)} jendela")
            continue
        same = [a[1] == b[1] for w in ref for a, b in zip(got[w], ref[w], strict=True)]
        out["quality"][mode] = {"ppl": round(math.exp(-st.mean(st.mean(a for a, _ in got[w]) for w in ref)), 4),
                                "same_next_word_pct": round(100 * st.mean(same), 2), "wiki_tokens": len(same)}
    (REPO / "data/local_16bit_new_script.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
