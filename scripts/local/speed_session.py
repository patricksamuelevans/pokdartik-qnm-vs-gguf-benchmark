#!/usr/bin/env python3
"""One-session CPU speed run, QNM runtimes vs llama.cpp GGUF, on one x86 machine.

Protocol for every process
  * CPU only. llama.cpp is a CPU build and runs with -ngl 0.
  * taskset pins every process to the same CPUs (first logical CPU of each core
    id from lscpu; on WSL2 these are vCPUs, so one per physical core is the
    intent, not a guarantee), same thread count for every runtime.
  * No OMP_WAIT_POLICY override: each runtime keeps its default. The
    "omp_ablation" group measures llama.cpp with passive vs unset.
  * Affinity is read back from /proc/self/status (C and llama.cpp) or
    os.sched_getaffinity (Python runtimes) and stored per run.
  * 64 new tokens, temperature 0, 3 prompts, context 512.
  * PQ_ROUNDS rounds per group (default 4) in ABBA order: listed, reversed,
    reversed, listed, so no variant leads more often than another.
Decode tok/s comes from each runtime's own decode timer (llama.cpp eval time,
QNM C [statistik] line, QNM Python runtime tok/s line). Process wall seconds are
stored separately. A job that hits its timeout is stored with rc "timeout".

Usage: PQ_ROOT=~/pqbench python3 speed_session.py [group ...]
Recorded paths are relative to PQ_ROOT, so results carry no machine paths.
"""
import json, math, os, platform, re, shlex, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pq_common import CORES, REPO, ROOT, THREADS, child_env, ready, rel, run_capture, scrub  # noqa: E402

M = ROOT / "models"
OUTDIR = ROOT / "results" / os.environ.get("PQ_SESSION", "speed_local")
LOGDIR = OUTDIR / "logs"
OUT = OUTDIR / "speed_session.json"
ROUNDS = int(os.environ.get("PQ_ROUNDS", "4"))
JOB_TIMEOUT = int(os.environ.get("PQ_JOB_TIMEOUT", "1800"))
N_NEW = 64
CTX = 512
EARLY_STOP_BELOW = 60  # decode tokens; fewer means the runtime stopped early
LLAMA_COMMIT = "40bf364"
PY = str(ROOT / ".venv/bin/python")
LLAMA = str(ROOT / "src/llama.cpp/build/bin/llama-completion")
QNM_LFM3 = str(ROOT / "bin/qnm_lfm3/qnm_chat_LFM3")
WORKER = str(REPO / "scripts/local/qnm_py_worker.py")
PROMPTS = {
    "en_factual": "The capital city of France is",
    "math_reasoning": "If x = 3 and y = 4, then x squared plus y squared equals",
    "coding": "def fibonacci(n):\n    if n <= 1:\n        return n\n    return",
}
G270 = M / "gemma-3-270m-it-gguf"
G1B = M / "gemma-3-1b-it-gguf"
LF = M / "LFM3-1.7B-gguf"
LQ = M / "LFM3-1.7B-qnm/model.qnm"

GROUPS = {
    "lfm3": [
        ("QNM_q4m", "qnm_c", QNM_LFM3, LQ),
        # the runtime's own speed knobs, so QNM gets its best setting:
        # Q8 activations (as llama.cpp does for Q4_0 x Q8_0) and copying weights to RAM
        ("QNM_q4m_act_q8", "qnm_c", QNM_LFM3, LQ, {"QNM_CHAT_ACT": "q8"}),
        ("QNM_q4m_hugepage", "qnm_c", QNM_LFM3, LQ, {"QNM_CHAT_HUGEPAGE": "1"}),
        ("QNM_q4m_act_q8_hugepage", "qnm_c", QNM_LFM3, LQ, {"QNM_CHAT_ACT": "q8", "QNM_CHAT_HUGEPAGE": "1"}),
        ("GGUF_Q4_0_matched", "llama", LLAMA, LF / "LFM3-1.7B-Q4_0-pure-matched.gguf"),
        ("GGUF_Q4_0_official", "llama", LLAMA, LF / "LFM3-1.7B-QAD-Q4_0.gguf"),
        ("GGUF_Q4_K_M_official", "llama", LLAMA, LF / "LFM3-1.7B-Q4_K_M.gguf"),
    ],
    "gemma270m": [
        # dr9 is the runtime default attention; softmax is the runtime's own baseline option
        ("QNM_4bit", "qnm_py", "gemma4", M / "gemma-3-270m-it-qnm-4bit"),
        ("QNM_4bit_softmax", "qnm_py", "gemma4_softmax", M / "gemma-3-270m-it-qnm-4bit"),
        ("QNM_4bit_2m", "qnm_py", "gemma4", M / "gemma-3-270m-it-qnm-4bit-2m"),
        ("QNM_4bit_2m_softmax", "qnm_py", "gemma4_softmax", M / "gemma-3-270m-it-qnm-4bit-2m"),
        ("GGUF_Q4_0_mirror", "llama", LLAMA, G270 / "gemma-3-270m-it-Q4_0-mirror-qnm4bit.gguf"),
        ("GGUF_Q4_0_mirror_2m", "llama", LLAMA, G270 / "gemma-3-270m-it-Q4_0-mirror-qnm4bit2m.gguf"),
        ("GGUF_Q4_0_pure", "llama", LLAMA, G270 / "gemma-3-270m-it-Q4_0-pure.gguf"),
        ("GGUF_Q4_0", "llama", LLAMA, G270 / "gemma-3-270m-it-Q4_0.gguf"),
        ("GGUF_Q3_K_M", "llama", LLAMA, G270 / "gemma-3-270m-it-Q3_K_M.gguf"),
        ("GGUF_Q4_K_M", "llama", LLAMA, G270 / "gemma-3-270m-it-Q4_K_M.gguf"),
        ("GGUF_Q8_0", "llama", LLAMA, G270 / "gemma-3-270m-it-Q8_0.gguf"),
        ("GGUF_F16", "llama", LLAMA, G270 / "gemma-3-270m-it-F16.gguf"),
    ],
    "gemma1b_4bit": [
        ("QNM_4bit", "qnm_py", "gemma4", M / "gemma-3-1b-it-qnm-4bit"),
        ("QNM_4bit_softmax", "qnm_py", "gemma4_softmax", M / "gemma-3-1b-it-qnm-4bit"),
        ("GGUF_Q4_0_mirror", "llama", LLAMA, G1B / "gemma-3-1b-it-Q4_0-mirror-qnm4bit.gguf"),
        ("GGUF_Q4_0_pure", "llama", LLAMA, G1B / "gemma-3-1b-it-Q4_0-pure.gguf"),
        ("GGUF_Q4_0", "llama", LLAMA, G1B / "gemma-3-1b-it-Q4_0.gguf"),
        ("GGUF_Q3_K_M", "llama", LLAMA, G1B / "gemma-3-1b-it-Q3_K_M.gguf"),
        ("GGUF_Q4_K_M", "llama", LLAMA, G1B / "gemma-3-1b-it-Q4_K_M.gguf"),
    ],
    "gemma1b_16bit": [
        # runtime default (weight-mode auto) repacks the 16-bit linears to int4 at load
        ("QNM_16bit", "qnm_py", "gemma16", M / "gemma-3-1b-it-qnm-16bit"),
        # the runtime's true 16-bit path (--weight-mode bf16)
        ("QNM_16bit_bf16", "qnm_py", "gemma16_bf16", M / "gemma-3-1b-it-qnm-16bit"),
        ("QNM_16bit_softmax", "qnm_py", "gemma16_softmax", M / "gemma-3-1b-it-qnm-16bit"),
        ("QNM_16bit_bf16_softmax", "qnm_py", "gemma16_bf16_softmax", M / "gemma-3-1b-it-qnm-16bit"),
        # the newer script of the same repo, softmax attention
        ("QNM_16bit_new_avx2", "qnm_py", "gemma16v2_avx2", M / "gemma-3-1b-it-qnm-16bit"),
        ("QNM_16bit_new_int4", "qnm_py", "gemma16v2_int4", M / "gemma-3-1b-it-qnm-16bit"),
        ("QNM_16bit_new_bf16", "qnm_py", "gemma16v2_bf16", M / "gemma-3-1b-it-qnm-16bit"),
        ("GGUF_F16", "llama", LLAMA, G1B / "gemma-3-1b-it-f16.gguf"),
        # the same model stored as BF16, which llama.cpp computes with other kernels
        ("GGUF_BF16", "llama", LLAMA, G1B / "gemma-3-1b-it-BF16.gguf"),
        ("GGUF_Q8_0", "llama", LLAMA, G1B / "gemma-3-1b-it-Q8_0.gguf"),
    ],
}
# Only run when named: llama.cpp with OMP_WAIT_POLICY unset vs passive (old protocol).
EXTRA_GROUPS = {
    "omp_ablation": [
        ("GGUF_Q4_0_omp_unset", "llama", LLAMA, G270 / "gemma-3-270m-it-Q4_0.gguf"),
        ("GGUF_Q4_0_omp_passive", "llama", LLAMA, G270 / "gemma-3-270m-it-Q4_0.gguf", {"OMP_WAIT_POLICY": "passive"}),
    ],
}
ABBA = (False, True, True, False)  # reversed? for rounds 1, 2, 3, 4, then repeat

AFF_SH = 'grep Cpus_allowed_list /proc/self/status; exec "$@"'


def env(extra=None):
    e = child_env()  # no HF tokens, no OMP_WAIT_POLICY: runtime defaults
    e.update({"CUDA_VISIBLE_DEVICES": "",
              "OMP_NUM_THREADS": str(THREADS), "BENCH_PROMPTS": json.dumps(PROMPTS),
              "BENCH_N_NEW": str(N_NEW), "BENCH_THREADS": str(THREADS),
              "PQ_ROOT": str(ROOT)})
    e.update(extra or {})
    return e


def pinned(cmd):
    return ["taskset", "-c", CORES, "sh", "-c", AFF_SH, "sh"] + cmd


def host_state():
    return {"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "loadavg": Path("/proc/loadavg").read_text().split()[:3]}


def machine():
    cpu = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")), None)
    if not cpu:  # ARM: /proc/cpuinfo has no model name, lscpu lists one per core type
        ls = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=30).stdout
        cpu = " + ".join(dict.fromkeys(re.findall(r"(?m)^\s*Model name:\s*(.+)$", ls))) or platform.processor()

    def cmd_out(c):
        try:
            return subprocess.run(c, capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
        except Exception as ex:
            return repr(ex)
    commits = {r: cmd_out(["git", "-C", str(ROOT / "src" / r), "rev-parse", "--short", "HEAD"])
               for r in ("runtime_chat", "runtime-gemma-3-1b-it-qnm-16bit", "runtime-LiquidAI-LFM3-1.7B-qnm")}
    return {"cpu": cpu, "arch": platform.machine(), "logical_cpus": os.cpu_count(), "kernel": platform.release(),
            "wsl": "microsoft" in platform.release().lower(),
            "mem_total_gb": round(int(Path("/proc/meminfo").read_text().split()[1]) / 1048576, 1),
            "gcc": cmd_out(["gcc", "--version"]), "llama_cpp_commit": LLAMA_COMMIT,
            "qnm_runtime_commits": commits, "power": os.environ.get("PQ_POWER_NOTE", "")}


def protocol():
    return {"cores": CORES, "threads": THREADS, "n_new": N_NEW, "ctx": CTX,
            "temperature": 0, "prompts": PROMPTS, "rounds": ROUNDS,
            "order": "ABBA, round 1 listed, 2 reversed, 3 reversed, 4 listed, then repeat",
            "early_stop_below_tokens": EARLY_STOP_BELOW, "job_timeout_s": JOB_TIMEOUT,
            "cuda_visible_devices": "", "omp_wait_policy": "unset (runtime default)",
            "cpu_pinning": "taskset, first logical CPU per lscpu core id (vCPUs on WSL2)",
            "llama_binary": f"llama-completion, llama.cpp {LLAMA_COMMIT}, CPU build, GGML_NATIVE=ON",
            "qnm_c_build": "gcc -O3 -march=native -std=c11 -D_GNU_SOURCE -pthread "
                           + ("(AVX2 path)" if platform.machine() == "x86_64" else "(plain C path, the runtime has no ARM kernel)"),
            "qnm_c_flags": "-t 0 --rep-penalty 1.0 --ctx 512 -v (runtime applies its chat template)",
            "qnm_py": "runtime_chat int4pack (4-bit, attention dr9 or softmax); split4 16-bit with "
                      "weight-mode int4 repack (default) or bf16; torch CPU",
            "llama_flags": "-ngl 0 --temp 0 -c 512 -no-cnv --ignore-eos --no-warmup",
            "timers": {"llama": "eval time, 63 forward passes, excludes sampling",
                       "qnm_c": "[statistik] decode timer, includes sampling",
                       "qnm_py": "runtime decode loop, 64 forwards plus sampling and detokenize"}}


def run(cmd, logname, extra=None, timeout=JOB_TIMEOUT):
    LOGDIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rc, out = run_capture(cmd, env(extra), timeout)
    wall = time.perf_counter() - t0
    (LOGDIR / logname).write_text(scrub("COMMAND: " + shlex.join(cmd) +
                                        f"\nRC: {rc} WALL: {wall:.3f}\n" + out), encoding="utf-8")
    m = re.search(r"Cpus_allowed_list:\s*(\S+)", out)
    return rc, out, wall, (m.group(1) if m else None)


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def parse_llama(out):
    r = {}
    # anchored: "prompt eval time" must never be taken for the decode line
    m = re.findall(r"(?<!prompt )\beval time =\s*([\d.]+) ms /\s*(\d+) (?:runs|tokens)\s*\(\s*\S+ ms per token,"
                   r"\s*(\S+) tokens per second\)", out)
    pm = re.search(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens", out)
    lm = re.search(r"load time =\s*([\d.]+) ms", out)
    if m:
        r["decode_tok_s"] = num(m[-1][2])
        r["decode_tokens"] = int(m[-1][1])
        r["decode_ms"] = num(m[-1][0])
    if pm:
        r["prompt_eval_ms"] = float(pm.group(1))
        r["prompt_tokens"] = int(pm.group(2))
    sm = re.findall(r"\bsampling time =\s*([\d.]+) ms", out)
    if sm:
        r["sampling_ms"] = float(sm[-1])  # summarize_local.py adds it, because the QNM timers include sampling
    if lm:
        r["load_ms"] = float(lm.group(1))
    return r


def parse_qnm_c(out):
    m = re.search(r"\[statistik\]\s*(\d+)\s*token,\s*(\S+)\s*token/detik,\s*([\d.]+)\s*s,\s*stop=(\d+),"
                  r"\s*alasan=(\S+),\s*pos=(\d+)/(\d+)", out)
    if not m:
        return {}
    return {"decode_tokens": int(m.group(1)), "decode_tok_s": num(m.group(2)),
            "decode_s": float(m.group(3)), "stop_reason": m.group(5), "pos": int(m.group(6))}


def job(group, rnd, label, kind, exe, model, extra=None):
    rec = {"group": group, "round": rnd, "variant": label, "kind": kind,
           "file": rel(model), "env": extra or {}, "state_before": host_state(), "prompts": {}}
    if kind == "qnm_py":
        rec["worker_mode"] = exe
    if not ready(model):
        rec["error"] = "missing"
        print(f"{group:14s} r{rnd} {label:26s} MISSING", flush=True)
        return rec
    p = Path(model)
    rec["file_bytes"] = p.stat().st_size if p.is_file() else sum(
        f.stat().st_size for f in p.iterdir() if f.suffix in (".safetensors", ".qnm"))
    if kind in ("llama", "qnm_c"):
        for pname, prompt in PROMPTS.items():
            if kind == "llama":
                cmd = [exe, "-m", str(model), "-p", prompt, "-n", str(N_NEW), "-t", str(THREADS),
                       "-ngl", "0", "--temp", "0", "-c", str(CTX), "-no-cnv", "--ignore-eos",
                       "--no-warmup"]
            else:
                cmd = [exe, str(model), "-p", prompt, "-n", str(N_NEW), "-t", "0",
                       "--threads", str(THREADS), "--ctx", str(CTX), "--rep-penalty", "1.0", "-v"]
            rc, out, wall, aff = run(pinned(cmd), f"{group}__r{rnd}__{label}__{pname}.log", extra)
            r = parse_llama(out) if kind == "llama" else parse_qnm_c(out)
            r.update({"rc": rc, "wall_s": round(wall, 3), "affinity": aff})
            if rc == "timeout":
                r["error"] = "timeout"
            rec["prompts"][pname] = r
            print(f"{group:14s} r{rnd} {label:26s} {pname:15s} tok/s={r.get('decode_tok_s')} "
                  f"n={r.get('decode_tokens')} wall={wall:.1f}s aff={aff} rc={rc}", flush=True)
    else:
        rc, out, wall, aff = run(pinned([PY, WORKER, exe, str(model)]), f"{group}__r{rnd}__{label}.log", extra)
        m = re.search(r"RESULT_JSON=(.*)", out)
        info = json.loads(m.group(1)) if m else {"error_tail": scrub(out[-1500:])}
        rec["process_wall_s"] = round(wall, 3)
        rec["affinity_proc_status"] = aff
        rec["worker"] = {k: v for k, v in info.items() if k != "prompts"}
        if rc == "timeout":
            rec["error"] = "timeout"
        for pname, v in (info.get("prompts") or {}).items():
            rec["prompts"][pname] = {"decode_tok_s": num(v.get("tok_s")), "decode_tokens": v.get("n_tokens"),
                                     "wall_s": v["wall_s"], "affinity": aff, "rc": rc}
            print(f"{group:14s} r{rnd} {label:26s} {pname:15s} tok/s={v.get('tok_s')} "
                  f"n={v.get('n_tokens')} wall={v['wall_s']:.1f}s aff={aff} rc={rc}", flush=True)
        if not info.get("prompts"):
            print(f"{group:14s} r{rnd} {label:26s} NO RESULT rc={rc}", flush=True)
    vals = [v.get("decode_tok_s") for v in rec["prompts"].values() if v.get("decode_tok_s")]
    rec["avg_decode_tok_s"] = round(sum(vals) / len(vals), 4) if len(vals) == len(PROMPTS) else None
    rec["state_after"] = host_state()
    return rec


def main():
    only = sys.argv[1:]
    groups = dict(GROUPS, **{g: v for g, v in EXTRA_GROUPS.items() if g in only})
    d = json.loads(OUT.read_text()) if OUT.exists() else {
        "task": "One-session CPU-only QNM vs GGUF decode speed on one x86 AVX2 machine",
        "machine": machine(), "runs": []}
    d["protocol"] = protocol()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for group, variants in groups.items():
        if only and group not in only:
            continue
        have = [r for r in d["runs"] if r["group"] == group]
        path_of = {v[0]: v[3] for v in variants}
        # complete = every variant has a speed, or is still not downloaded
        if (os.environ.get("PQ_RESUME") == "1" and len(have) == ROUNDS * len(variants)
                and all(r.get("avg_decode_tok_s") or (r.get("error") == "missing"
                                                       and not ready(path_of.get(r["variant"], "/nonexistent")))
                        for r in have)
                and any(r.get("avg_decode_tok_s") for r in have)):
            print(f"[skip] {group} sudah lengkap", flush=True)
            continue
        d["runs"] = [r for r in d["runs"] if r["group"] != group]
        for rnd in range(1, ROUNDS + 1):
            order = list(reversed(variants)) if ABBA[(rnd - 1) % 4] else variants
            for v in order:
                d["runs"].append(job(group, rnd, *v))
                OUT.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
    print("SESSION_DONE", flush=True)


if __name__ == "__main__":
    main()
