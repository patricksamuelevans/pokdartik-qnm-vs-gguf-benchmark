#!/usr/bin/env python3
"""Turn the R lines of bench_session.py into data/local_bench.json.

Rules fixed before any accuracy was looked at:
  * A HellaSwag question is right when the right ending gets the highest score. Score = log-likelihood of the
    ending divided by its length in bytes, the lm-evaluation-harness convention.
  * GGUF and QNM answer the same questions, so differences are paired. The 95% interval comes from 10,000
    bootstrap draws over questions, or over WikiText windows. "better" names a side only when the
    interval leaves out zero. The report also shows who is ahead when it does not, marked "belum pasti".
  * wiki gives PPL over 16 windows and "same next word as the 16-bit model" (top-1 agreement).

Usage: PQ_ROOT=~/pqbench python summarize_bench.py [output.json]     (needs numpy)
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_session import CASES, DATA, OUT, read_items  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
TASKS = {"hellaswag": True}  # score per byte?
PAIRS = [  # label, qnm, gguf, reference. Same QNM mode as in the speed chart.
    ("LFM3-1.7B 4-bit", "lfm3__QNM_q4m", "lfm3__GGUF_Q4_0_matched", "lfm3__REF"),
    ("Gemma-270M 4-bit", "gemma270m__QNM_4bit_softmax", "gemma270m__GGUF_Q4_0_mirror", "gemma270m__REF"),
    ("Gemma-270M 4-bit-2m", "gemma270m__QNM_4bit_2m_softmax", "gemma270m__GGUF_Q4_0_mirror_2m", "gemma270m__REF"),
    ("Gemma-1B 4-bit", "gemma1b__QNM_4bit_softmax", "gemma1b__GGUF_Q4_0_mirror", "gemma1b__REF"),
    ("Gemma-1B file 16-bit", "gemma1b__QNM_16bit_softmax", "gemma1b__GGUF_BF16", "gemma1b__REF"),
]
DRAWS = 10000


def load(tag, meta, items):
    f = OUT / f"{tag}.txt"
    if not f.exists():
        return None
    got = {}
    for ln in f.read_text(encoding="utf-8").splitlines():
        p = ln.split()
        got.setdefault(p[1], []).append([x.split(",") for x in p[3:]])
    if len(got) != len(items):
        return None
    r = {"right": {}, "pick": {}}
    for t, per_byte in TASKS.items():
        pick, gold = [], []
        for i in sorted((i for i in meta if i.rsplit("-", 1)[0] == t), key=lambda i: int(i.rsplit("-", 1)[1])):
            m = meta[i]
            sc = [sum(float(a) for a, _ in ch[sk:]) / (b if per_byte else 1)
                  for ch, sk, b in zip(got[i], m["skip"], m["bytes"])]
            pick.append(int(np.argmax(sc)))
            gold.append(m["gold"])
        r["pick"][t], r["right"][t] = np.array(pick), (np.array(pick) == np.array(gold)).astype(float)
    wiki = [got[i][0] for i in items if i.startswith("wiki-")]
    r["nll"] = np.array([-np.mean([float(a) for a, _ in w]) for w in wiki])
    r["top"] = np.array([[int(b) for _, b in w] for w in wiki])
    return r


def interval(groups, rng):
    """95% interval of the mean over groups of each group's mean, resampling inside every group."""
    d = np.mean([g[rng.integers(0, len(g), (DRAWS, len(g)))].mean(1) for g in groups], axis=0)
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


def verdict(ci):
    return "gguf" if ci[0] > 0 else "qnm" if ci[1] < 0 else "unclear"


def main():
    rng, out = np.random.default_rng(20261222), {"generated": time.strftime("%Y-%m-%d"), "models": {}, "pairs": []}
    R = {}
    for tag, (fam, *_) in CASES.items():
        meta = json.loads((DATA / f"{fam}.meta.json").read_text())
        R[tag] = load(tag, meta, read_items(DATA / f"{fam}.items"))
    out["questions"] = {t: next((len(r["right"][t]) for r in R.values() if r), None) for t in TASKS}
    for tag, r in R.items():
        if not r:
            continue
        ref = R.get(tag.split("__")[0] + "__REF")
        acc = {t: round(100 * v.mean(), 2) for t, v in r["right"].items()}
        out["models"][tag] = {
            "accuracy": acc, "accuracy_mean": round(100 * np.mean([v.mean() for v in r["right"].values()]), 2),
            "ppl": round(float(np.exp(r["nll"].mean())), 4), "wiki_tokens": int(r["top"].size),
            "same_next_word_pct": round(100 * float((r["top"] == ref["top"]).mean()), 2) if ref else None,
            "same_answer_pct": round(100 * float(np.mean([(r["pick"][t] == ref["pick"][t]).mean() for t in TASKS])), 2)
            if ref else None}
    keep = {}
    for label, q, g, ref in PAIRS:
        a, b, c = R.get(q), R.get(g), R.get(ref)
        if not (a and b and c):
            out.setdefault("missing_pairs", []).append(label)
            continue
        acc = [b["right"][t] - a["right"][t] for t in TASKS]
        nll = a["nll"] - b["nll"]
        top = (b["top"] == c["top"]).mean(1) - (a["top"] == c["top"]).mean(1)
        p = {"label": label, "qnm": q, "gguf": g, "reference": ref}
        # every difference is written so that above zero means GGUF is better
        for name, groups, scale in (("accuracy_points", acc, 100), ("ppl_pct", [nll], None), ("same_next_word_points", [top], 100)):
            ci, mid = interval(groups, rng), float(np.mean([x.mean() for x in groups]))
            f = (lambda x: 100 * float(np.expm1(x))) if scale is None else (lambda x: scale * x)
            p[name] = {"gguf_minus_qnm": round(f(mid), 2), "ci95": [round(f(x), 2) for x in ci], "better": verdict(ci)}
        alt = R.get(ref + "_QNM_runtime")
        if alt and g != ref:  # same question, original model run by PokDarTIK's runtime (check added later)
            t2 = (b["top"] == alt["top"]).mean(1) - (a["top"] == alt["top"]).mean(1)
            p["same_next_word_points_ref_in_qnm_runtime"] = {
                "gguf_minus_qnm": round(100 * float(t2.mean()), 2),
                "ci95": [round(100 * x, 2) for x in interval([t2], rng)]}
        keep[label] = {"accuracy_points": np.concatenate(acc), "ppl_pct": nll}
        p["accuracy_by_task"] = {t: round(100 * x.mean(), 2) for t, x in zip(TASKS, acc)}
        out["pairs"].append(p)
    # Average over the pairs (added after the first results). The pairs share the same questions and text, so one
    # draw picks the same questions or windows for every pair.
    for name, labels in (("all_pairs", list(keep)), ("four_bit_pairs", [x for x in keep if "16-bit" not in x])):
        if out.get("missing_pairs"):
            break
        o = out.setdefault("overall", {}).setdefault(name, {"pairs": len(labels)})
        for k, f in (("accuracy_points", lambda x: 100 * x), ("ppl_pct", lambda x: 100 * float(np.expm1(x)))):
            d = np.mean([keep[x][k] for x in labels], axis=0)
            ci = interval([d], rng)
            o[k] = {"gguf_minus_qnm": round(f(float(d.mean())), 2), "ci95": [round(f(x), 2) for x in ci], "better": verdict(ci)}
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data/local_bench.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    for p in out["pairs"]:
        print(p["label"], *(f"{k} {p[k]['gguf_minus_qnm']:+} {p[k]['ci95']} {p[k]['better']}" for k in
                            ("accuracy_points", "ppl_pct", "same_next_word_points")), sep=" | ")
    print(json.dumps(out.get("overall")))
    print("models", len(out["models"]), "of", len(CASES), "missing pairs", out.get("missing_pairs"))


if __name__ == "__main__":
    main()
