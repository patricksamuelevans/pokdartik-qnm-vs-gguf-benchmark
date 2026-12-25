#!/usr/bin/env python3
"""Native-runtime WikiText-2 PPL on one CPU, same windows for every format.

Windows: 4 x ([BOS] + 512 tokens) from data/wikitext2_test_sample.txt, so 2048
scored tokens per model.
  * GGUF: llama-perplexity with the exact-window patch
    (scripts/native/patch_llama_exact_window.py), -c 513 -b 513 --chunks 4.
  * QNM LFM3 (C): runtime with the measurement-only PPL hook
    (scripts/native/patch_qnm_ppl.py), QNM_PPL_FILE + QNM_PPL_CHUNKS=4.
  * QNM Gemma (Python): scripts/native/native_gemma_ppl.py with the runtime's
    attention (dr9 default, or its softmax option) and, for 16-bit, the
    weight mode (int4 repack default, or bf16).
  * Reference: the 16-bit GGUF of each family (BF16 for LFM3, F16 for Gemma) run by llama.cpp on the same windows.
Every process is pinned with taskset to the same CPUs and thread count.
"windows" holds the per-window PPL for every format (llama-perplexity prints a
running estimate; it is kept as "running_ppl" and converted).
"token_check" compares the WikiText token count of llama.cpp's tokenizer
(llama-tokenize, no BOS) with the model's HF tokenizer (no special tokens).

Usage: PQ_ROOT=~/pqbench python3 ppl_session.py [tag ...]
  tag = full tag (gemma270m__GGUF_Q4_0) or family prefix (gemma270m). Named tags
  are always re-run; with no tags, tags that already have a PPL are skipped.
  PQ_PPL_OUT names the output json under results/ (default ppl_local.json).
"""
import hashlib, json, math, os, platform, re, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pq_common import CORES, REPO, ROOT, THREADS, child_env, ready, rel, run_capture, scrub  # noqa: E402

M = ROOT / "models"
HERE = Path(__file__).resolve().parent
OUT = ROOT / "results" / os.environ.get("PQ_PPL_OUT", "ppl_local.json")
JOB_TIMEOUT = int(os.environ.get("PQ_JOB_TIMEOUT", "7200"))
WIKI = ROOT / "data/wikitext2_test_sample.txt"
WIKI_SHA256 = "f272c48e6f82943ebb31bb07616c28ef80314c290724f4399d299cae042197ff"
BIN = ROOT / "src/llama.cpp/build/bin"
PERP = BIN / "llama-perplexity"
TOKENIZE = BIN / "llama-tokenize"
QNM_LFM3_PPL = ROOT / "bin/qnm_lfm3/qnm_chat_LFM3_ppl"
PY = ROOT / ".venv/bin/python"
GEMMA_PPL = REPO / "scripts/native/native_gemma_ppl.py"
TOK_COUNT = HERE / "tok_count.py"
RT4 = ROOT / "src/runtime_chat/chat_runtime_public.py"
RT16 = ROOT / "src/runtime-gemma-3-1b-it-qnm-16bit/chat_runtime_int16_split4_only.py"
G270 = M / "gemma-3-270m-it-gguf"
G1B = M / "gemma-3-1b-it-gguf"
LF = M / "LFM3-1.7B-gguf"

CASES = [
    ("gemma270m__REF_F16", "gguf", G270 / "gemma-3-270m-it-F16.gguf"),
    ("gemma270m__QNM_4bit", "qnm_py4", M / "gemma-3-270m-it-qnm-4bit"),
    ("gemma270m__QNM_4bit_softmax", "qnm_py4_softmax", M / "gemma-3-270m-it-qnm-4bit"),
    ("gemma270m__QNM_4bit_2m", "qnm_py4", M / "gemma-3-270m-it-qnm-4bit-2m"),
    ("gemma270m__QNM_4bit_2m_softmax", "qnm_py4_softmax", M / "gemma-3-270m-it-qnm-4bit-2m"),
    ("gemma270m__GGUF_Q4_0_mirror", "gguf", G270 / "gemma-3-270m-it-Q4_0-mirror-qnm4bit.gguf"),
    ("gemma270m__GGUF_Q4_0_mirror_2m", "gguf", G270 / "gemma-3-270m-it-Q4_0-mirror-qnm4bit2m.gguf"),
    ("gemma270m__GGUF_Q4_0_pure", "gguf", G270 / "gemma-3-270m-it-Q4_0-pure.gguf"),
    ("gemma270m__GGUF_Q4_0", "gguf", G270 / "gemma-3-270m-it-Q4_0.gguf"),
    ("gemma270m__GGUF_Q3_K_M", "gguf", G270 / "gemma-3-270m-it-Q3_K_M.gguf"),
    ("gemma270m__GGUF_Q4_K_M", "gguf", G270 / "gemma-3-270m-it-Q4_K_M.gguf"),
    ("gemma270m__GGUF_Q8_0", "gguf", G270 / "gemma-3-270m-it-Q8_0.gguf"),
    ("lfm3__REF_BF16", "gguf", LF / "LFM3-1.7B-BF16.gguf"),
    ("lfm3__QNM_q4m", "qnm_c", M / "LFM3-1.7B-qnm/model.qnm"),
    ("lfm3__QNM_q4m_act_q8", "qnm_c_act_q8", M / "LFM3-1.7B-qnm/model.qnm"),
    ("lfm3__GGUF_Q4_0_matched", "gguf", LF / "LFM3-1.7B-Q4_0-pure-matched.gguf"),
    ("lfm3__GGUF_Q4_0_official", "gguf", LF / "LFM3-1.7B-QAD-Q4_0.gguf"),
    ("lfm3__GGUF_Q4_K_M_official", "gguf", LF / "LFM3-1.7B-Q4_K_M.gguf"),
    ("gemma1b__REF_F16", "gguf", G1B / "gemma-3-1b-it-f16.gguf"),
    ("gemma1b__QNM_4bit", "qnm_py4", M / "gemma-3-1b-it-qnm-4bit"),
    ("gemma1b__QNM_4bit_softmax", "qnm_py4_softmax", M / "gemma-3-1b-it-qnm-4bit"),
    ("gemma1b__QNM_16bit", "qnm_py16", M / "gemma-3-1b-it-qnm-16bit"),
    ("gemma1b__QNM_16bit_softmax", "qnm_py16_softmax", M / "gemma-3-1b-it-qnm-16bit"),
    ("gemma1b__QNM_16bit_bf16", "qnm_py16_bf16", M / "gemma-3-1b-it-qnm-16bit"),
    ("gemma1b__QNM_16bit_bf16_softmax", "qnm_py16_bf16_softmax", M / "gemma-3-1b-it-qnm-16bit"),
    ("gemma1b__GGUF_Q4_0_mirror", "gguf", G1B / "gemma-3-1b-it-Q4_0-mirror-qnm4bit.gguf"),
    ("gemma1b__GGUF_Q4_0_pure", "gguf", G1B / "gemma-3-1b-it-Q4_0-pure.gguf"),
    ("gemma1b__GGUF_Q4_0", "gguf", G1B / "gemma-3-1b-it-Q4_0.gguf"),
    ("gemma1b__GGUF_Q3_K_M", "gguf", G1B / "gemma-3-1b-it-Q3_K_M.gguf"),
    ("gemma1b__GGUF_Q4_K_M", "gguf", G1B / "gemma-3-1b-it-Q4_K_M.gguf"),
    ("gemma1b__GGUF_Q8_0", "gguf", G1B / "gemma-3-1b-it-Q8_0.gguf"),
    ("gemma1b__GGUF_BF16", "gguf", G1B / "gemma-3-1b-it-BF16.gguf"),
]

# family -> (GGUF files for llama-tokenize, HF tokenizer sources), first ready one is used
TOKEN_SOURCES = {
    "gemma270m": ([G270 / "gemma-3-270m-it-F16.gguf", G270 / "gemma-3-270m-it-Q4_0.gguf"],
                  [M / "gemma-3-270m-it-qnm-4bit-2m", M / "gemma-3-270m-it-qnm-4bit"]),
    "gemma1b": ([G1B / "gemma-3-1b-it-f16.gguf", G1B / "gemma-3-1b-it-Q4_0.gguf"],
                [M / "gemma-3-1b-it-qnm-4bit", M / "gemma-3-1b-it-qnm-16bit"]),
    "lfm3": ([LF / "LFM3-1.7B-BF16.gguf", LF / "LFM3-1.7B-QAD-Q4_0.gguf"], [M / "LFM3-1.7B-qnm/model.qnm"]),
}


def pinned(cmd):
    return ["taskset", "-c", CORES] + [str(c) for c in cmd]


def token_check():
    """WikiText token count per family, llama.cpp tokenizer vs HF tokenizer."""
    if not TOKENIZE.exists():
        return {"skipped": "llama-tokenize not built"}
    res = {}
    for fam, (ggufs, hfs) in TOKEN_SOURCES.items():
        g = next((p for p in ggufs if p.is_file()), None)
        h = next((p for p in hfs if (p.is_file() if p.suffix == ".qnm" else (p / "tokenizer.json").is_file())), None)
        if not g or not h:
            continue
        r = {"gguf": rel(g), "hf_source": rel(h)}
        try:
            # --ids keeps the output short; byte tokens are not valid UTF-8, so decode leniently
            out = subprocess.run([str(TOKENIZE), "-m", str(g), "-f", str(WIKI), "--ids", "--show-count",
                                  "--no-bos", "--log-disable"], capture_output=True, text=True,
                                 encoding="utf-8", errors="replace", timeout=600).stdout
            m = re.search(r"Total number of tokens:\s*(\d+)", out)
            r["llama_cpp_no_bos"] = int(m.group(1)) if m else None
            out = subprocess.run([str(PY), str(TOK_COUNT), str(h), str(WIKI)], capture_output=True,
                                 text=True, timeout=600, env=child_env()).stdout.strip().splitlines()
            r["hf_no_special"] = int(out[-1]) if out and out[-1].isdigit() else None
        except Exception as ex:
            r["error"] = scrub(repr(ex))[:300]
        r["match"] = (r.get("llama_cpp_no_bos") is not None and r.get("llama_cpp_no_bos") == r.get("hf_no_special"))
        res[fam] = r
    return res


def main():
    only = set(sys.argv[1:])
    got = hashlib.sha256(WIKI.read_bytes()).hexdigest() if WIKI.exists() else "missing"
    if got != WIKI_SHA256:
        sys.exit(f"WikiText sample {rel(WIKI)} sha256 {got} != {WIKI_SHA256}; jalankan setup.sh lagi")
    d = json.loads(OUT.read_text()) if OUT.exists() else {
        "probe": "native runtime PPL, 4 windows of [BOS]+512 tokens, 2048 scored tokens",
        "wiki_sha256": WIKI_SHA256, "results": {}}
    d.update(cores=CORES, threads=THREADS, arch=platform.machine())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    logdir = OUT.parent / (OUT.stem + "_logs")
    logdir.mkdir(parents=True, exist_ok=True)
    env = child_env()
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(THREADS), QNM_EVAL_ROOT=str(ROOT))
    for tag, kind, path in CASES:
        if only and tag not in only and tag.split("__")[0] not in only:
            continue
        if not only and d["results"].get(tag, {}).get("ppl") is not None:
            continue
        if not ready(path):
            print(f"[missing] {tag}", flush=True)
            continue
        if kind == "gguf":
            cmd = [PERP, "-m", path, "-f", WIKI, "-c", "513", "-b", "513", "--chunks", "4",
                   "-t", THREADS, "-ngl", "0", "--no-warmup"]
            e = env
        elif kind.startswith("qnm_c"):
            cmd = [QNM_LFM3_PPL, path, "--ctx", "1024", "--threads", THREADS]
            e = dict(env, QNM_PPL_FILE=str(WIKI), QNM_PPL_CHUNKS="4")
            if kind == "qnm_c_act_q8":  # the speed knob changes the math, so score it too
                e["QNM_CHAT_ACT"] = "q8"
        else:
            four = kind.startswith("qnm_py4")
            cmd = [PY, GEMMA_PPL, "--kind", "4bit" if four else "16bit",
                   "--tag", tag, "--model-dir", path, "--runtime", RT4 if four else RT16,
                   "--windows", "4", "--threads", THREADS,
                   "--attention", "softmax" if kind.endswith("_softmax") else "dr9"]
            if not four:
                cmd += ["--weight-mode", "bf16" if "_bf16" in kind else "int4"]
            e = env
        t0 = time.perf_counter()
        rc, out = run_capture(pinned(cmd), e, JOB_TIMEOUT)
        dt = time.perf_counter() - t0
        (logdir / f"{tag}.log").write_text(scrub(out), encoding="utf-8")
        rec = {"kind": kind, "file": rel(path), "rc": rc, "seconds": round(dt, 1)}
        if rc == "timeout":
            rec["error"] = "timeout"
        if kind == "gguf":
            m = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", out)
            if m:
                rec.update(ppl=float(m.group(1)), se=float(m.group(2)))
            # llama-perplexity prints the running estimate after k windows,
            # exp(mean nll of windows 1..k); turn it into per-window PPL like the QNM runs
            run = [float(x) for x in re.findall(r"\[\d+\]([0-9.]+)", out)]
            rec["running_ppl"] = run
            rec["windows"] = [round(math.exp(k * math.log(c) - (k - 1) * math.log(run[k - 2]) if k > 1
                                             else math.log(c)), 4)
                              for k, c in enumerate(run, 1)]
        elif kind.startswith("qnm_c"):
            m = re.search(r"\[ppl\] windows=(\d+) tokens=(\d+) nll=([0-9.]+) ppl=([0-9.]+)", out)
            if m:
                rec.update(ppl=float(m.group(4)), nll=float(m.group(3)), tokens=int(m.group(2)))
            rec["windows"] = [float(x) for x in re.findall(r"\[ppl-window\] \d+ tokens=\d+ nll=[0-9.]+ ppl=([0-9.]+)", out)]
        else:
            m = re.search(r"RESULT_JSON=(.*)", out)
            if m:
                j = json.loads(m.group(1))
                rec.update(ppl=j["ppl"], nll=j["nll"], windows=[w["ppl"] for w in j["windows"]],
                           runtime_mode=j.get("runtime_mode"), tokens_total_hf=j.get("tokens_total"))
        if rec.get("ppl") is None:
            rec["tail"] = scrub(out[-1500:])
        d["results"][tag] = rec
        OUT.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
        print(f"[ppl] {tag}: {rec.get('ppl')} rc={rc} {dt:.0f}s", flush=True)
    d["token_check"] = token_check()
    OUT.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
    for fam, r in d["token_check"].items():
        print(f"[tokens] {fam}: {r}", flush=True)
    print("PPL_DONE", flush=True)


if __name__ == "__main__":
    main()
