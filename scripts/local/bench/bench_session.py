#!/usr/bin/env python3
"""Run the benchmark items (make_items.py) through each model in its own runtime, CPU only.

QNM runs on PokDarTIK's runtime, GGUF on llama.cpp. Scores do not depend on CPU load, so this may run on a
busy machine and different models may run on different machines. Stopped runs continue where they were.
Cases and pairs are fixed here before any result was seen: per model the QNM file in the mode used in the speed
chart (its fastest), the size-matched GGUF, and the 16-bit model. The other QNM modes are extra rows. Added
later: gemma1b__QNM_16bit_softmax, once a check showed that softmax is the fastest mode for that file too, and
gemma1b__GGUF_BF16, the 16-bit file that llama.cpp runs fastest. LFM3 uses
the runtime's default mode: its q8 mode is about as fast and has a slightly worse PPL (26.08 against 26.05).

Usage: PQ_ROOT=~/pqbench PQ_CORES=.. PQ_THREADS=.. [PQ_PROCS=..] python3 bench_session.py tag [tag ...]
"""
import os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PQ_ROOT", Path.home() / "pqbench"))
OUT, DATA, M = ROOT / "results/bench", ROOT / "data/bench", ROOT / "models"
THREADS, CORES = os.environ.get("PQ_THREADS", "4"), os.environ.get("PQ_CORES", "")
PROCS = int(os.environ.get("PQ_PROCS", "1"))  # questions are independent, so they can be split over processes
RT4 = ROOT / "src/runtime_chat/chat_runtime_public.py"
RT16 = ROOT / "src/runtime-gemma-3-1b-it-qnm-16bit/chat_runtime_int16_split4_only.py"
G270, G1B, LF = M / "gemma-3-270m-it-gguf", M / "gemma-3-1b-it-gguf", M / "LFM3-1.7B-gguf"
Q16 = M / "gemma-3-1b-it-qnm-16bit"

CASES = {  # tag: (items, runtime, mode, model)
    "gemma270m__REF": ("gemma", "gguf", "", G270 / "gemma-3-270m-it-F16.gguf"),
    "gemma270m__QNM_4bit_softmax": ("gemma", "py", "4bit softmax", M / "gemma-3-270m-it-qnm-4bit"),
    "gemma270m__QNM_4bit": ("gemma", "py", "4bit dr9", M / "gemma-3-270m-it-qnm-4bit"),
    "gemma270m__GGUF_Q4_0_mirror": ("gemma", "gguf", "", G270 / "gemma-3-270m-it-Q4_0-mirror-qnm4bit.gguf"),
    "gemma270m__QNM_4bit_2m_softmax": ("gemma", "py", "4bit softmax", M / "gemma-3-270m-it-qnm-4bit-2m"),
    "gemma270m__QNM_4bit_2m": ("gemma", "py", "4bit dr9", M / "gemma-3-270m-it-qnm-4bit-2m"),
    "gemma270m__GGUF_Q4_0_mirror_2m": ("gemma", "gguf", "", G270 / "gemma-3-270m-it-Q4_0-mirror-qnm4bit2m.gguf"),
    "gemma1b__REF": ("gemma", "gguf", "", G1B / "gemma-3-1b-it-f16.gguf"),
    "gemma1b__GGUF_BF16": ("gemma", "gguf", "", G1B / "gemma-3-1b-it-BF16.gguf"),
    "gemma1b__QNM_4bit_softmax": ("gemma", "py", "4bit softmax", M / "gemma-3-1b-it-qnm-4bit"),
    "gemma1b__GGUF_Q4_0_mirror": ("gemma", "gguf", "", G1B / "gemma-3-1b-it-Q4_0-mirror-qnm4bit.gguf"),
    "gemma1b__QNM_16bit": ("gemma", "py", "16bit_int4 dr9", Q16),
    "gemma1b__QNM_16bit_softmax": ("gemma", "py", "16bit_int4 softmax", Q16),
    "gemma1b__QNM_16bit_bf16": ("gemma", "py", "16bit_bf16 dr9", Q16),
    # the original 16-bit weights in PokDarTIK's runtime, to check that the reference does not favour llama.cpp
    "gemma1b__REF_QNM_runtime": ("gemma", "py", "16bit_bf16 softmax", Q16),
    "lfm3__REF": ("lfm3", "gguf", "", LF / "LFM3-1.7B-F32.gguf"),  # BF16 file widened to F32, lossless
    "lfm3__QNM_q4m": ("lfm3", "c", "", M / "LFM3-1.7B-qnm/model.qnm"),
    "lfm3__GGUF_Q4_0_matched": ("lfm3", "gguf", "", LF / "LFM3-1.7B-Q4_0-pure-matched.gguf"),
}


def read_items(path):
    """{id: (number of choices, item text)} in file order"""
    out, ls = {}, path.read_text(encoding="utf-8").splitlines(keepends=True)
    i = 0
    while i < len(ls):
        _, iid, _, k = ls[i].split()
        n = 2 + int(k)
        out[iid] = (int(k), "".join(ls[i:i + n]))
        i += n
    return out


def collect(tag, items):
    """Merge the result file with leftover part files, keep complete items only, return the finished ids."""
    res, got = OUT / f"{tag}.txt", {}
    parts = sorted(OUT.glob(f"{tag}.part*"))
    for f in [res] * res.exists() + parts:
        for ln in f.read_text(encoding="utf-8").splitlines(keepends=True):
            p = ln.split(" ", 3)
            if ln.endswith("\n") and p[0] == "R" and len(p) == 4:
                got.setdefault(p[1], {})[int(p[2])] = ln
    ok = [i for i, (k, _) in items.items() if len(got.get(i, {})) == k]
    res.write_text("".join(got[i][k] for i in ok for k in range(items[i][0])), encoding="utf-8")
    for f in parts:
        f.unlink()
    return ok


def command(rt, mode, model, items):
    if rt == "gguf":
        return [ROOT / "bin/score_gguf", model, items, THREADS]
    if rt == "c":
        return [ROOT / "bin/qnm_score/qnm_score", model, "--ctx", "1024", "--threads", THREADS]
    return [ROOT / ".venv/bin/python", HERE / "score_gemma.py", *mode.split(), model,
            RT4 if mode.startswith("4bit") else RT16, items, THREADS]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bad = 0
    for tag in sys.argv[1:] or CASES:
        fam, rt, mode, model = CASES[tag]
        items = read_items(DATA / f"{fam}.items")
        ok = set(collect(tag, items))
        todo = [t for i, (_, t) in items.items() if i not in ok]
        if not todo:
            print(f"[bench] {tag} sudah lengkap", flush=True)
            continue
        if not model.exists():
            print(f"[missing] {tag}", flush=True)
            bad += 1
            continue
        t0, procs = time.time(), []
        for j in range(min(PROCS, len(todo))):
            f = OUT / f"{tag}.items{j}"
            f.write_text("".join(todo[j::PROCS]), encoding="utf-8")
            env = dict(os.environ, OMP_NUM_THREADS=THREADS, CUDA_VISIBLE_DEVICES="", QNM_SCORE_ITEMS=str(f))
            cmd = (["taskset", "-c", CORES] if CORES else []) + [str(c) for c in command(rt, mode, model, f)]
            procs.append((f, subprocess.Popen(cmd, stdout=open(OUT / f"{tag}.part{j}", "w"), env=env)))
        rcs = [p.wait() for _, p in procs]
        for f, _ in procs:
            f.unlink()
        n = len(collect(tag, items))
        bad += n != len(items)
        print(f"[bench] {tag} rc={rcs} {n}/{len(items)} soal {time.time() - t0:.0f}s", flush=True)
    print("BENCH_DONE" if not bad else f"BENCH_INCOMPLETE {bad}", flush=True)


if __name__ == "__main__":
    main()
