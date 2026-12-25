#!/usr/bin/env python3
"""Merge the local speed, PPL and byte-check results into data/local_results.json.

Reads only files under $PQ_ROOT/results, the download manifests under
$PQ_ROOT/models, and GGUF headers (for parameter counts). The output holds
relative file names and numbers, no machine paths, user names or host names.

Inputs follow the session scripts: PQ_SESSION (speed dir under results/, default
speed_paired when it exists, else speed_local; "a,b" replaces the pairs of a that b measured again, "a,+b" adds the blocks of b), PQ_PPL_OUT (PPL json under results/, default ppl_local.json),
PQ_BYTES_OUT (byte check json under results/, default qnm_vs_q4_0_bytes_lfm3.json)
and PQ_OMP_SESSION (OMP ablation dir under results/, default omp_ablation).
PQ_SUMMARY_OUT names the output under data/, for example local_results_arm.json for a run on another machine.
Variants that were missing or produced nothing are listed under "missing";
pairs that could not be formed are listed under "missing_pairs".
"""
import hashlib, json, os, re, statistics as st, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pq_common import ROOT, cpuset  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / os.environ.get("PQ_SUMMARY_OUT", "local_results.json")
RES = ROOT / "results"
_default = "speed_paired" if (RES / "speed_paired/speed_session.json").exists() else "speed_local"
SESSIONS = os.environ.get("PQ_SESSION", _default).split(",")  # a later session replaces a pair, "+name" adds its blocks
SPEEDS = [RES / x.lstrip("+") / "speed_session.json" for x in SESSIONS]
SPEED = SPEEDS[0]
PPL = RES / os.environ.get("PQ_PPL_OUT", "ppl_local.json")
BYTES = RES / os.environ.get("PQ_BYTES_OUT", "qnm_vs_q4_0_bytes_lfm3.json")
OMP = RES / os.environ.get("PQ_OMP_SESSION", "omp_ablation") / "speed_session.json"
sys.path.insert(0, str(ROOT / "src/llama.cpp/gguf-py"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_models import REVISIONS  # noqa: E402

GM = "models/gemma-3-270m-it-gguf/"
G1 = "models/gemma-3-1b-it-gguf/"
LF = "models/LFM3-1.7B-gguf/"
GROUPS = {
    "lfm3": {"label": "LFM3-1.7B 4-bit", "fam": "lfm3", "ref_tag": "lfm3__REF_BF16", "ref_label": "BF16 GGUF",
             "param_file": [LF + "LFM3-1.7B-BF16.gguf", LF + "LFM3-1.7B-QAD-Q4_0.gguf", LF + "LFM3-1.7B-Q4_K_M.gguf"]},
    "gemma270m": {"label": "Gemma-3-270M", "fam": "gemma270m", "ref_tag": "gemma270m__REF_F16", "ref_label": "F16 GGUF",
                  "param_file": [GM + "gemma-3-270m-it-F16.gguf", GM + "gemma-3-270m-it-Q8_0.gguf"]},
    "gemma1b_4bit": {"label": "Gemma-3-1B 4-bit", "fam": "gemma1b", "ref_tag": "gemma1b__REF_F16", "ref_label": "F16 GGUF",
                     "param_file": [G1 + "gemma-3-1b-it-f16.gguf", G1 + "gemma-3-1b-it-Q8_0.gguf"]},
    "gemma1b_16bit": {"label": "Gemma-3-1B file 16-bit", "fam": "gemma1b", "ref_tag": "gemma1b__REF_F16",
                      "ref_label": "F16 GGUF",
                      "param_file": [G1 + "gemma-3-1b-it-f16.gguf", G1 + "gemma-3-1b-it-Q8_0.gguf"]},
}
# The five standard QNM/GGUF pairs. QNM side: the fastest measured setting of the
# runtime. GGUF side: first measured entry (the size-matched --pure Q4_0 first).
PAIRS = [
    ("lfm3", "LFM3-1.7B 4-bit", ["QNM_q4m", "QNM_q4m_act_q8", "QNM_q4m_hugepage", "QNM_q4m_act_q8_hugepage"],
     ["GGUF_Q4_0_matched", "GGUF_Q4_0_official"]),
    # Gemma: the mirror GGUF (same per-tensor precision as the QNM file) first
    ("gemma270m", "Gemma-270M 4-bit", ["QNM_4bit", "QNM_4bit_softmax"],
     ["GGUF_Q4_0_mirror", "GGUF_Q4_0_pure", "GGUF_Q4_0"]),
    ("gemma270m", "Gemma-270M 4-bit-2m", ["QNM_4bit_2m", "QNM_4bit_2m_softmax"], ["GGUF_Q4_0_mirror_2m", "GGUF_Q8_0"]),
    ("gemma1b_4bit", "Gemma-1B 4-bit", ["QNM_4bit", "QNM_4bit_softmax"],
     ["GGUF_Q4_0_mirror", "GGUF_Q4_0_pure", "GGUF_Q4_0"]),
    ("gemma1b_16bit", "Gemma-1B file 16-bit", ["QNM_16bit", "QNM_16bit_softmax", "QNM_16bit_bf16", "QNM_16bit_bf16_softmax"],
     ["GGUF_BF16", "GGUF_F16"]),  # same weights, the faster file on this machine is used, see best_16bit
]
# Speed variants that share weights and math with a PPL tag.
PPL_ALIAS = {"QNM_q4m_hugepage": "lfm3__QNM_q4m", "QNM_q4m_act_q8_hugepage": "lfm3__QNM_q4m_act_q8"}
PURE_TOOL = "llama-quantize --pure <16-bit gguf> <out> Q4_0 (llama.cpp 40bf364)"
MIRROR_TOOL = "make_mirror_gguf.py, llama-quantize per-tensor Q4_0 sesuai peta presisi QNM (llama.cpp 40bf364)"
DERIVED = [  # files this pipeline makes with stock llama-quantize
    (GM + "gemma-3-270m-it-Q4_0-mirror-qnm4bit.gguf", GM + "gemma-3-270m-it-F16.gguf"),
    (GM + "gemma-3-270m-it-Q4_0-mirror-qnm4bit2m.gguf", GM + "gemma-3-270m-it-F16.gguf"),
    (G1 + "gemma-3-1b-it-Q4_0-mirror-qnm4bit.gguf", G1 + "gemma-3-1b-it-f16.gguf"),
    (LF + "LFM3-1.7B-Q4_0-pure-matched.gguf", LF + "LFM3-1.7B-BF16.gguf"),
    (GM + "gemma-3-270m-it-Q4_0-pure.gguf", GM + "gemma-3-270m-it-F16.gguf"),
    (G1 + "gemma-3-1b-it-Q4_0-pure.gguf", G1 + "gemma-3-1b-it-f16.gguf"),
]
EARLY = 60


def n_params(cands):
    """Parameter count from the first finished GGUF of the family (counts do not depend on the quant type)."""
    try:
        import gguf
    except ImportError:  # gguf-py comes with the llama.cpp checkout from setup.sh
        return None
    for rel in cands:
        p = ROOT / rel
        if p.is_file():
            return int(sum(int(t.n_elements) for t in gguf.GGUFReader(str(p)).tensors))
    return None


def load(p):
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except json.JSONDecodeError:
        return None


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def provenance():
    files = {}
    for mf in sorted((ROOT / "models").glob("manifest*.json")):
        for e in load(mf) or []:
            if isinstance(e, dict) and e.get("file") and e.get("repo") in REVISIONS:  # models of this test only
                files[(e["repo"], e["file"])] = {k: e.get(k) for k in ("repo", "revision", "file", "size", "sha256")}
    derived = []
    for dst, src in DERIVED:
        p = ROOT / dst
        if p.is_file():
            rec = {"file": Path(dst).name, "from": Path(src).name,
                   "tool": MIRROR_TOOL if "-mirror-" in dst else PURE_TOOL,
                   "size": p.stat().st_size, "sha256": sha256(p)}
            side = load(Path(str(p) + ".json"))
            if side:  # mirror sidecar, file names and counts only
                rec["mirror"] = {k: side.get(k) for k in (
                    "qnm_model", "qnm_tensors", "qnm_tensors_4bit", "tensors_mirrored_q4_0", "unmapped",
                    "tied_output", "qnm_bytes", "gguf_bytes", "qnm_bpw", "gguf_bpw", "qnm_tensor_bytes",
                    "gguf_tensor_bytes", "gguf_over_qnm_tensor_bytes")}
            derived.append(rec)
    return {"downloads": sorted(files.values(), key=lambda e: (e["repo"], e["file"])), "derived": derived}


def variant_stats(vr, cores):
    avgs = [r["avg_decode_tok_s"] for r in vr if r.get("avg_decode_tok_s")]
    ps = [p for r in vr for p in r["prompts"].values()]
    vals = [p["decode_tok_s"] for p in ps if p.get("decode_tok_s")]
    affs = [p.get("affinity") for p in ps]
    want = cpuset(cores)
    early = [p.get("decode_tokens") for p in ps
             if isinstance(p.get("decode_tokens"), int) and p["decode_tokens"] < EARLY]
    return {"mean_tok_s": round(st.mean(vals), 2) if vals else None,
            "round_means": [round(a, 2) for a in avgs],
            "sd_between_rounds": round(st.stdev(avgs), 2) if len(avgs) > 1 else None,
            "min_tok_s": min(vals) if vals else None, "max_tok_s": max(vals) if vals else None,
            "n_runs": len(vals), "affinity": sorted({a for a in affs if a}),
            "affinity_ok": bool(want) and bool(affs) and all(cpuset(a) == want for a in affs),
            "early_stop_runs": len(early), "early_stop_tokens": early,
            "timeouts": sum(1 for r in vr if r.get("error") == "timeout")
                        + sum(1 for p in ps if p.get("rc") == "timeout"),
            "failed_prompts": sum(1 for p in ps if not p.get("decode_tok_s"))}


def ppl_rec(pr, ref_ppl, note=None):
    return {"ppl": pr["ppl"], "se": pr.get("se"), "windows": pr.get("windows"), "seconds": pr.get("seconds"),
            "runtime_mode": pr.get("runtime_mode"),
            "fold_vs_ref": round(pr["ppl"] / ref_ppl, 4) if ref_ppl else None, "note": note}


def block_ratios(runs, group, qnm, gguf):
    """GGUF/QNM speed ratio inside each block of a paired session, {block: ratio}."""
    b = {}
    for r in runs:
        if r["group"] == group and r["variant"] in (qnm, gguf) and r.get("avg_decode_tok_s"):
            b.setdefault((r["pair"], r["block"]), {}).setdefault(r["variant"], []).append(r["avg_decode_tok_s"])
    return {k: st.mean(v[gguf]) / st.mean(v[qnm]) for k, v in b.items() if qnm in v and gguf in v}


def block_speeds(runs, group, qnm, gguf):
    """Mean token/s of both sides over the blocks that hold both, so the two numbers come from the same minutes."""
    b = {}
    for r in runs:
        if r["group"] == group and r["variant"] in (qnm, gguf) and r.get("avg_decode_tok_s"):
            b.setdefault((r["pair"], r["block"]), {}).setdefault(r["variant"], []).append(r["avg_decode_tok_s"])
    both = [v for v in b.values() if qnm in v and gguf in v]
    return [round(st.mean(x for v in both for x in v[k]), 2) for k in (qnm, gguf)]


def best_16bit(runs):
    """BF16 or F16, whichever llama.cpp runs faster here, from the blocks that hold both. None when they were not compared."""
    r = block_ratios(runs, "gemma1b_16bit", "GGUF_F16", "GGUF_BF16")
    return None if not r else "GGUF_BF16" if st.median(r.values()) > 1 else "GGUF_F16"


def add_sampling(runs, session_dir):
    """llama.cpp's eval time leaves out sampling, the QNM timers include it. Count it for GGUF as well:
    64 tokens / (63 forward passes scaled to 64 + sampling time). Both numbers come from the same run log."""
    logs = {}
    for r in runs:
        if r.get("kind") != "llama":
            continue
        for name, p in r["prompts"].items():
            if p.get("sampling_ms") is None:
                key = (r["group"], r["variant"], name)
                if key not in logs:  # match a run with its log by the eval time printed in it
                    logs[key] = {}
                    for f in (session_dir / "logs").glob(f"{r['group']}__r*__{r['variant']}__{name}.log"):
                        t = f.read_text(encoding="utf-8", errors="replace")
                        ev = re.findall(r"(?<!prompt )\beval time =\s*([\d.]+) ms", t)
                        sa = re.findall(r"\bsampling time =\s*([\d.]+) ms", t)
                        if ev and sa:
                            logs[key][float(ev[-1])] = float(sa[-1])
                p["sampling_ms"] = logs[key].get(p.get("decode_ms"))
            k = p.get("decode_tokens")
            if p.get("decode_ms") and p["sampling_ms"] is not None and k:
                p["eval_only_tok_s"] = p["decode_tok_s"]
                p["decode_tok_s"] = 1000 * (k + 1) / (p["decode_ms"] * (k + 1) / k + p["sampling_ms"])
            elif p.get("decode_tok_s"):
                sys.exit(f"waktu sampling tidak ketemu untuk {r['group']} {r['variant']} {name}")
        v = [p["decode_tok_s"] for p in r["prompts"].values() if p.get("decode_tok_s")]
        r["avg_eval_only_tok_s"] = r.get("avg_decode_tok_s")
        r["avg_decode_tok_s"] = st.mean(v) if r.get("avg_decode_tok_s") and v else None


def omp_summary(paired_runs=None):
    d = load(OMP)
    if not d and paired_runs:
        runs = [r for r in paired_runs if r["group"] == "omp_ablation"]
        d = {"runs": runs, "protocol": {"rounds": len({r["block"] for r in runs})}} if runs else None
    if not d:
        return None
    out = {}
    for v in ("GGUF_Q4_0_omp_unset", "GGUF_Q4_0_omp_passive"):
        vals = [p["decode_tok_s"] for r in d["runs"] if r["variant"] == v
                for p in r["prompts"].values() if p.get("decode_tok_s")]
        out[v] = {"mean_tok_s": round(st.mean(vals), 2) if vals else None, "n_runs": len(vals)}
    a, b = out["GGUF_Q4_0_omp_unset"]["mean_tok_s"], out["GGUF_Q4_0_omp_passive"]["mean_tok_s"]
    out["unset_over_passive"] = round(a / b, 2) if a and b else None
    out["file"] = "gemma-3-270m-it-Q4_0.gguf"
    out["rounds"] = (d.get("protocol") or {}).get("rounds")
    return out


def main():
    speed = load(SPEED) or {"runs": []}
    add_sampling(speed["runs"], SPEED.parent)
    remeasured = []
    for name, f in zip(SESSIONS[1:], SPEEDS[1:]):
        more = load(f)
        add_sampling(more["runs"], f.parent)
        again = {r["pair"] for r in more["runs"]}
        remeasured += sorted(again)
        if name.startswith("+"):
            for r in more["runs"]:  # keep the block numbers of the two sessions apart
                r["block"] += 1000 * len(remeasured)
            speed["runs"] += more["runs"]
            continue
        speed["runs"] = [r for r in speed["runs"] if r["pair"] not in again] + more["runs"]
    paired, all_runs = speed.get("paired"), speed["runs"]
    if paired:  # only blocks that passed the foreign-load rule; the others are reported as a check
        speed["runs"] = [r for r in all_runs if r["clean_block"]]
    pplj = load(PPL) or {}
    ppl = {t: r for t, r in pplj.get("results", {}).items() if r.get("ppl")}
    ppl_by_file = {}
    for tag, r in ppl.items():
        if r.get("kind") == "gguf":
            ppl_by_file.setdefault(Path(r["file"]).name, r | {"tag": tag})  # name only, folders differ per machine
    proto = dict(speed.get("protocol") or {})
    proto.setdefault("timers", {})["llama"] = "eval time of 63 forward passes scaled to 64, plus sampling time"
    proto["ppl"] = {"probe": pplj.get("probe"), "wiki_sha256": pplj.get("wiki_sha256"),
                    "scored_tokens": 2048, "windows": 4, "window": "[BOS] + 512 tokens"}
    out = {"generated": time.strftime("%Y-%m-%d"), "machine": speed.get("machine"),
           "protocol": proto, "groups": {}, "pairs": [], "missing_pairs": [],
           "sources": {"speed": ", ".join("+" * s.startswith("+") + f.relative_to(ROOT).as_posix() for s, f in zip(SESSIONS, SPEEDS)), "ppl": PPL.relative_to(ROOT).as_posix()},
           "bytes_check_lfm3": load(BYTES), "omp_ablation": omp_summary(all_runs if paired else None),
           "token_check": pplj.get("token_check"), "provenance": provenance()}
    if out["bytes_check_lfm3"]:
        out["bytes_check_lfm3"].pop("tensors", None)
    cores = proto.get("cores")
    out["ppl_arch"] = pplj.get("arch")
    if paired:
        mine = {g for g, *_ in PAIRS}
        fl = [r["foreign_pct"] for r in speed["runs"] if r["group"] in mine]
        out["paired"] = dict(paired, clean_blocks=len({(r["pair"], r["block"]) for r in speed["runs"] if r["group"] in mine}),
                             all_blocks=len({(r["pair"], r["block"]) for r in all_runs if r["group"] in mine}),
                             remeasured_pairs=remeasured,
                             foreign_pct_mean=round(st.mean(fl), 1) if fl else None)
    for gid, g in GROUPS.items():
        runs = [r for r in speed["runs"] if r["group"] == gid]
        npar = n_params(g["param_file"])
        ref = ppl.get(g["ref_tag"])
        ref_ppl = ref["ppl"] if ref else None
        grp = {"label": g["label"], "n_params": npar, "reference": g["ref_label"],
               "reference_ppl": ref_ppl, "variants": {}, "missing": []}
        for v in dict.fromkeys(r["variant"] for r in runs):
            vr = [r for r in runs if r["variant"] == v and r.get("error") != "missing" and r["prompts"]]
            if not vr:  # not downloaded yet, or the runtime produced nothing
                grp["missing"].append(v)
                continue
            fb = vr[0].get("file_bytes")
            rec = {"format": "QNM" if v.startswith("QNM") else "GGUF", "file": Path(vr[0]["file"]).name,
                   "sidecar": (vr[0]["file"] + ".json") if "_mirror" in v else None,
                   "env": vr[0].get("env") or {}, "worker_mode": vr[0].get("worker_mode"),
                   "file_mb": round(fb / 1e6, 2) if fb else None,
                   "bpw": round(fb * 8 / npar, 5) if fb and npar else None,
                   "speed": variant_stats(vr, cores)}
            miss = sorted({m for r in vr for m in (r.get("worker") or {}).get("load_missing", [])})
            if miss:
                rec["load_missing"] = miss
            tag = PPL_ALIAS.get(v) or f"{g['fam']}__{v}"
            pr = ppl.get(tag)
            if not pr and rec["format"] == "GGUF":  # e.g. GGUF_F16 is the family's REF tag
                pr = ppl_by_file.get(Path(vr[0]["file"]).name)
            if pr:
                rec["ppl"] = ppl_rec(pr, ref_ppl, "same weights and math as " + tag.split("__")[1]
                                     if v in PPL_ALIAS else None)
            grp["variants"][v] = rec
        used = {r["ppl"]["ppl"] for r in grp["variants"].values() if r.get("ppl")} | {ref_ppl}
        grp["ppl_only"] = {t.split("__")[1]: {"file": Path(r["file"]).name, **ppl_rec(r, ref_ppl)}
                           for t, r in ppl.items()
                           if t.split("__")[0] == g["fam"] and r["ppl"] not in used and "QNM" not in t}
        out["groups"][gid] = grp

    for gid, label, qn, gn in PAIRS:
        V = out["groups"][gid]["variants"]
        qc = [k for k in qn if (V.get(k) or {}).get("speed", {}).get("mean_tok_s")]
        gc = [k for k in gn if (V.get(k) or {}).get("speed", {}).get("mean_tok_s")]
        if not qc or not gc:
            out["missing_pairs"].append({"group": gid, "label": label,
                                         "missing": " dan ".join(x for x, ok in (("QNM", qc), ("GGUF", gc)) if not ok)})
            continue
        gsel = (paired and gid == "gemma1b_16bit" and best_16bit(speed["runs"])) or gc[0]
        if paired:  # only QNM modes measured in the same blocks as this GGUF
            near = [k for k in qc if block_ratios(speed["runs"], gid, k, gsel)]
        qbest = max(qc, key=lambda k: V[k]["speed"]["mean_tok_s"])
        if paired and near:  # the QNM mode with the lowest GGUF/QNM ratio inside those blocks is the fastest
            qbest = min(near, key=lambda k: st.median(block_ratios(speed["runs"], gid, k, gsel).values()))
        qv, gv = V[qbest], V[gsel]
        ratio = round(gv["speed"]["mean_tok_s"] / qv["speed"]["mean_tok_s"], 3)
        blk = {"tok_s": [qv["speed"]["mean_tok_s"], gv["speed"]["mean_tok_s"]]}
        if paired:
            clean = block_ratios(speed["runs"], gid, qbest, gsel)
            every = block_ratios(all_runs, gid, qbest, gsel)
            if len(clean) < paired["clean_blocks_wanted"]:
                out["missing_pairs"].append({"group": gid, "label": label, "missing":
                                             f"blok kecepatan bersih, baru {len(clean)} dari {paired['clean_blocks_wanted']}"})
                continue
            ratio = round(st.median(clean.values()), 3)
            blk = {"tok_s": block_speeds(speed["runs"], gid, qbest, gsel), "blocks": len(clean),
                   "blocks_qnm_ahead": sum(v < 1 for v in clean.values()), "ratio_min": round(min(clean.values()), 3),
                   "ratio_max": round(max(clean.values()), 3), "blocks_all": len(every),
                   "ratio_all_blocks": round(st.median(every.values()), 3),
                   "ratio_min_all_blocks": round(min(every.values()), 3), "ratio_max_all_blocks": round(max(every.values()), 3)}
        mirror = "_mirror" in gsel
        side = load(ROOT / gv["sidecar"]) if mirror and gv.get("sidecar") else None
        out["pairs"].append({
            "group": gid, "label": label, "qnm": qbest, "qnm_measured": qc, "gguf": gsel,
            "gguf_preferred": gn[0], "gguf_fallback": gsel != gn[0] and gn[0] not in gc, "gguf_mirror": mirror,
            "mirror_tensor_bytes_ratio": (side or {}).get("gguf_over_qnm_tensor_bytes"),
            # a mirror carries the tokenizer inside the file, so whole-file bpw is not the size test there
            "gguf_bigger": bool(not mirror and qv["bpw"] and gv["bpw"] and gv["bpw"] > qv["bpw"] * 1.02),
            "gguf_smaller": bool(not mirror and qv["bpw"] and gv["bpw"] and gv["bpw"] < qv["bpw"] / 1.02),
            "speedup_gguf_over_qnm": ratio, **blk,
            "verdict": "gguf" if round(ratio, 2) > 1 else "qnm" if round(1 / ratio, 2) > 1 else "same",
            # mirror pairs: bpw from tensor data on both sides (the GGUF file also carries the tokenizer)
            "bpw": ([round(side["qnm_tensor_bytes"] * 8 / side["n_params_gguf"], 5),
                     round(side["gguf_tensor_bytes"] * 8 / side["n_params_gguf"], 5)]
                    if side and side.get("n_params_gguf") else [qv["bpw"], gv["bpw"]]),
            "bpw_basis": "tensor data" if side and side.get("n_params_gguf") else "whole file",
            "fold": [qv.get("ppl", {}).get("fold_vs_ref"), gv.get("ppl", {}).get("fold_vs_ref")],
            "qnm_ppl_by_mode": {k: V[k]["ppl"]["fold_vs_ref"] for k in qc if V[k].get("ppl")}})
    out["standard_pairs"] = len(PAIRS)
    g16 = "gemma1b_16bit"
    q16 = next((p["qnm"] for p in out["pairs"] if p["group"] == g16), None)
    if q16 and best_16bit(speed["runs"]):  # both 16-bit GGUF files next to QNM, inside the same blocks
        same = {(r["pair"], r["block"]) for r in speed["runs"] if r["variant"] == "GGUF_BF16"}
        runs = [r for r in speed["runs"] if (r["pair"], r["block"]) in same]
        out["f16_check"] = {"blocks": len(same)} | {k: round(st.median(block_ratios(runs, g16, *v).values()), 3) for k, v in (
            ("bf16_over_f16", ("GGUF_F16", "GGUF_BF16")), ("f16_over_qnm", (q16, "GGUF_F16")),
            ("bf16_over_qnm", (q16, "GGUF_BF16")))}
        full = block_ratios(speed["runs"], g16, "QNM_16bit_bf16_softmax", best_16bit(speed["runs"]))
        if full:  # the QNM mode that computes in 16-bit, so both sides keep the quality of the original
            out["full_16bit_check"] = {"qnm": "QNM_16bit_bf16_softmax", "gguf": best_16bit(speed["runs"]), "blocks": len(full),
                                       "gguf_over_qnm": round(st.median(full.values()), 3), "ratio_min": round(min(full.values()), 3)}

    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", OUT.relative_to(REPO))
    for p in out["pairs"]:
        print(f"{p['label']:22s} {p['qnm']} vs {p['gguf']}: GGUF/QNM {p['speedup_gguf_over_qnm']}x ({p['verdict']}), "
              f"bpw {p['bpw']}, fold {p['fold']}")
    for p in out["missing_pairs"]:
        print(f"{p['label']:22s} belum lengkap, kurang {p['missing']}")


if __name__ == "__main__":
    main()
