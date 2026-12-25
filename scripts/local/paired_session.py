#!/usr/bin/env python3
"""Decode speed on a machine that is in use: short paired blocks, busy blocks repeated.

Why paired. On a laptop somebody is working on, a long run per format is unfair: one
format may get the quiet minutes and the other the busy ones. Here each block runs all
variants of ONE comparison back to back, forward then reversed (A B C C B A), so slow
drift (heat, background programs) hits every variant alike. The result of a comparison
is the median over blocks of the GGUF/QNM ratio inside the same block.

Which blocks count. While a benchmark process runs, the CPU use of everything else is
sampled: Windows itself (Hyper-V root partition, so the WSL VM is not counted) and other
processes inside Linux. A block is clean when, for every run in it, that load stays at or
below PQ_MAX_FOREIGN percent, and the spread between runs is at most PQ_MAX_SPREAD
points. The rule looks at foreign load only, never at the measured speed. Blocks that
are not clean are kept in the json and repeated; the summary reports both.

Everything else (commands, pinning, 64 tokens, temperature 0, runtime timers) is the same
code as speed_session.py. Each block uses one of the 3 prompts, in turn.

Usage: PQ_ROOT=~/pqbench python3 paired_session.py [pair ...]
Env: PQ_BLOCKS (clean blocks per pair, default 6), PQ_MAX_FOREIGN (default 40),
PQ_MAX_SPREAD (default 20), PQ_MAX_HOURS (default 6), PQ_SESSION (default speed_paired).
PQ_QUICK=1 is the small version for a busy shared machine: only the fast QNM modes, and foreign
load is counted on the pinned cores instead of the whole machine.
PQ_FOREIGN_ON=cores does only the latter, for a machine where those cores are reserved for the test.
Safe to stop at any time: finished blocks are kept and the next start continues.
"""
import json, os, re, resource, shutil, statistics as st, subprocess, sys, threading, time
from pathlib import Path

os.environ.setdefault("PQ_SESSION", "speed_paired")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import speed_session as S  # noqa: E402
from pq_common import THREADS, cpuset, ready  # noqa: E402

BLOCKS = int(os.environ.get("PQ_BLOCKS", "6"))
MAX_FOREIGN = float(os.environ.get("PQ_MAX_FOREIGN", "40"))
MAX_SPREAD = float(os.environ.get("PQ_MAX_SPREAD", "20"))
MAX_HOURS = float(os.environ.get("PQ_MAX_HOURS", "6"))
QUICK = os.environ.get("PQ_QUICK") == "1"
ON_PINNED = QUICK or os.environ.get("PQ_FOREIGN_ON") == "cores"
SLOW_MODES = {"QNM_q4m", "QNM_q4m_act_q8", "QNM_4bit", "QNM_4bit_2m", "QNM_16bit_bf16"}  # slower on x86 in every pair
ALL_PROMPTS = dict(S.PROMPTS)
COUNTER = r"\Hyper-V Hypervisor Root Virtual Processor(_Total)\% Total Run Time"


def pick(group, *names):
    by = {v[0]: v for v in dict(S.GROUPS, **S.EXTRA_GROUPS)[group]}
    return group, [by[n] for n in names if not (QUICK and n in SLOW_MODES)]


PAIRS = {
    "lfm3": pick("lfm3", "QNM_q4m", "QNM_q4m_act_q8", "QNM_q4m_hugepage", "QNM_q4m_act_q8_hugepage",
                 "GGUF_Q4_0_matched"),
    "gemma270m_4bit": pick("gemma270m", "QNM_4bit", "QNM_4bit_softmax", "GGUF_Q4_0_mirror"),
    "gemma270m_2m": pick("gemma270m", "QNM_4bit_2m", "QNM_4bit_2m_softmax", "GGUF_Q4_0_mirror_2m"),
    "gemma1b_4bit": pick("gemma1b_4bit", "QNM_4bit", "QNM_4bit_softmax", "GGUF_Q4_0_mirror"),
    "gemma1b_16bit": pick("gemma1b_16bit", "QNM_16bit", "QNM_16bit_softmax", "QNM_16bit_bf16_softmax", "GGUF_F16", "GGUF_BF16"),
    # check of the newer 16-bit script against the one used above. Only runs when named, with its own
    # PQ_SESSION, because it shares a group with gemma1b_16bit
    "gemma1b_16bit_new": pick("gemma1b_16bit", "QNM_16bit_softmax", "QNM_16bit_new_avx2", "QNM_16bit_new_int4",
                              "QNM_16bit_new_bf16", "GGUF_F16"),
    # the session that added GGUF_BF16 after the others were done. Only runs when named, like the pair above
    "gemma1b_16bit_bf16gguf": pick("gemma1b_16bit", "QNM_16bit_softmax", "GGUF_F16", "GGUF_BF16"),
    "omp_ablation": pick("omp_ablation", "GGUF_Q4_0_omp_unset", "GGUF_Q4_0_omp_passive"),
}

NAMED_ONLY = {"gemma1b_16bit_new", "gemma1b_16bit_bf16gguf"}


class HostLoad:
    """One long-lived typeperf.exe on WSL, one sample per second. Without it (plain Linux)
    only the load inside Linux is used, which then is the whole machine."""

    def __init__(self):
        self.samples, self.proc = [], None
        exe = shutil.which("typeperf.exe") or "/mnt/c/Windows/System32/typeperf.exe"
        self.wsl = "microsoft" in Path("/proc/version").read_text().lower()
        if self.wsl:
            self.proc = subprocess.Popen([exe, COUNTER, "-si", "1"], stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, cwd="/mnt/c")
            threading.Thread(target=self._read, daemon=True).start()
            for _ in range(20):
                if self.samples:
                    return
                time.sleep(1)
            raise SystemExit("beban CPU Windows tidak terbaca (typeperf), jadi blok bersih tidak bisa dinilai")

    def _read(self):
        for raw in self.proc.stdout:
            m = re.match(rb'"[^"]+","\s*([\d.]+)"', raw.strip())
            if m:
                self.samples.append((time.time(), float(m.group(1))))

    def between(self, a, b):
        return [v for t, v in list(self.samples) if a <= t <= b + 0.5]

    def recent(self, sec=5):
        if not self.wsl:  # plain Linux: nothing of ours runs between blocks, so all load is foreign
            b0, t0 = cpu_ticks()
            time.sleep(3)
            b1, t1 = cpu_ticks()
            return (b1 - b0) * 100 / max(1, t1 - t0)
        for _ in range(12):  # a very busy machine can delay the samples, so give them a minute
            v = self.between(time.time() - sec, time.time())
            if v:
                break
            time.sleep(5)
        if not v:
            raise SystemExit("pembacaan beban CPU Windows berhenti, jalankan ulang untuk melanjutkan")
        return st.mean(v)

    def close(self):
        if self.proc:
            self.proc.kill()


def cpu_ticks():
    want = {f"cpu{c}" for c in cpuset(S.CORES)} if ON_PINNED else {"cpu"}
    rows = [[int(x) for x in ln.split()[1:9]] for ln in Path("/proc/stat").read_text().splitlines()
            if ln.split(" ", 1)[0] in want]
    f = [sum(c) for c in zip(*rows)]
    return sum(f) - f[3] - f[4], sum(f)  # busy, total


def on_ac():
    """True/False on a laptop, None on a machine without a battery (desktop, server)."""
    kinds = {p.parent: p.read_text().strip() for p in Path("/sys/class/power_supply").glob("*/type")}
    if "Battery" not in kinds.values():
        return None
    mains = [d / "online" for d, k in kinds.items() if k == "Mains" and (d / "online").exists()]
    return any(f.read_text().strip() == "1" for f in mains) if mains else None


def measured_job(host, group, rnd, v):
    hz = os.sysconf("SC_CLK_TCK")
    b0, t0, r0, w0 = *cpu_ticks(), resource.getrusage(resource.RUSAGE_CHILDREN), time.time()
    rec = S.job(group, rnd, *v)
    b1, t1, r1, w1 = *cpu_ticks(), resource.getrusage(resource.RUSAGE_CHILDREN), time.time()
    own = (r1.ru_utime + r1.ru_stime - r0.ru_utime - r0.ru_stime) * hz
    rec["foreign_linux_pct"] = round(max(0.0, (b1 - b0) - own) * 100 / max(1, t1 - t0), 1)
    hs = host.between(w0, w1)
    rec["foreign_host_pct"] = round(st.mean(hs), 1) if hs else None
    rec["foreign_pct"] = round((rec["foreign_host_pct"] or 0) + rec["foreign_linux_pct"], 1)
    rec["host_sample_missing"] = host.wsl and not hs
    return rec


def prefetch(variants):
    """Read every weight file of the block once, so no variant pays for a cold disk cache."""
    for m in {str(v[3]) for v in variants}:
        p = Path(m)
        for f in [p] if p.is_file() else [x for x in p.iterdir() if x.is_file()]:
            with open(f, "rb", buffering=0) as fh:
                while fh.read(1 << 24):
                    pass


def is_clean(runs):
    f = [r["foreign_pct"] for r in runs]
    want = cpuset(S.CORES)
    return (all(r.get("avg_decode_tok_s") for r in runs)
            and not any(r["host_sample_missing"] for r in runs)
            and all(cpuset(p.get("affinity")) == want for r in runs for p in r["prompts"].values())
            and max(f) <= MAX_FOREIGN and max(f) - min(f) <= MAX_SPREAD
            and all(r["ac_power"] is not False for r in runs))


def wait_quiet(host, deadline):
    if QUICK:  # other programs move off the pinned cores once the run starts, so load before it says little
        return time.time() < deadline
    told = False
    while time.time() < deadline:
        h, ac = host.recent(), on_ac()
        if h <= MAX_FOREIGN and ac is not False:
            return True
        if not told:
            print(f"tunggu, beban lain {round(h)}%, listrik {'colokan' if ac else 'baterai' if ac is False else 'n/a'}", flush=True)
            told = True
        time.sleep(10)
    return False


def main():
    only = sys.argv[1:]
    unknown = set(only) - set(PAIRS)
    if unknown:
        sys.exit("pair tidak dikenal " + ", ".join(sorted(unknown)))
    S.OUTDIR.mkdir(parents=True, exist_ok=True)
    d = json.loads(S.OUT.read_text()) if S.OUT.exists() else {
        "task": "Paired CPU decode speed, QNM vs GGUF, on a machine in use", "machine": S.machine(), "runs": []}
    S.PROMPTS = ALL_PROMPTS
    proto = S.protocol()
    proto.update(rounds=BLOCKS, order="bolak-balik di dalam setiap blok (A B C C B A)",
                 prompts_per_block=1)
    rule = {"clean_blocks_wanted": BLOCKS, "max_foreign_pct": MAX_FOREIGN, "max_spread_points": MAX_SPREAD}
    if ON_PINNED:
        rule["foreign_load_on"] = "pinned cores"
    if d.get("paired") and (d["paired"] != rule or d["protocol"].get("cores") != proto["cores"]
                            or d["protocol"].get("threads") != THREADS):
        old = {k: v for k, v in d["paired"].items() if k != "clean_blocks_wanted"}
        new = {k: v for k, v in rule.items() if k != "clean_blocks_wanted"}
        if old != new or d["protocol"].get("cores") != proto["cores"] or d["protocol"].get("threads") != THREADS:
            sys.exit("aturan atau core berbeda dari sesi yang tersimpan, pakai PQ_SESSION lain")
    d["protocol"], d["paired"] = proto, rule
    todo = [p for p in PAIRS if (p in only if only else p not in NAMED_ONLY)]
    for p in list(todo):
        miss = [v[0] for v in PAIRS[p][1] if not ready(v[3])]
        if miss:
            print(f"[lewati] {p}, file belum ada untuk {', '.join(miss)}", flush=True)
            todo.remove(p)
    deadline = time.time() + MAX_HOURS * 3600
    host = HostLoad()
    try:
        while time.time() < deadline:
            blocks = {p: {r["block"]: r["clean_block"] for r in d["runs"] if r["pair"] == p} for p in todo}
            left = [p for p in todo if sum(blocks[p].values()) < BLOCKS]
            if not left:
                print("PAIRED_DONE", flush=True)
                return
            for p in left:  # round robin, so every pair sees the same parts of the day
                if not wait_quiet(host, deadline):
                    break
                group, variants = PAIRS[p]
                clean_n = sum(blocks[p].values())
                blk = max(blocks[p], default=0) + 1
                # prompt follows the number of clean blocks: a repeated block repeats its prompt
                name = list(ALL_PROMPTS)[clean_n % len(ALL_PROMPTS)]
                S.PROMPTS = {name: ALL_PROMPTS[name]}
                prefetch(variants)
                runs = []
                for i, v in enumerate(list(variants) + list(reversed(variants))):
                    rec = measured_job(host, group, blk * 10 + (i >= len(variants)), v)
                    rec.update(pair=p, block=blk, round=blk, prompt=name, ac_power=on_ac())
                    runs.append(rec)
                ok = is_clean(runs)
                for r in runs:
                    r["clean_block"] = ok
                d["runs"] += runs
                tmp = S.OUT.with_suffix(".tmp")
                tmp.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
                tmp.replace(S.OUT)
                f = [r["foreign_pct"] for r in runs]
                print(f"[blok] {p} #{blk} {'bersih' if ok else 'DIULANG'}, beban lain "
                      f"{min(f):.0f}-{max(f):.0f}%, bersih {clean_n + ok}/{BLOCKS}", flush=True)
        print("PAIRED_TIME_LIMIT, jalankan lagi untuk melanjutkan", flush=True)
        sys.exit(3)
    finally:
        host.close()


if __name__ == "__main__":
    main()
