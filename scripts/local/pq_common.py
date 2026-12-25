"""Helpers shared by the local session scripts (stdlib only)."""
import os, re, socket, subprocess
from pathlib import Path

ROOT = Path(os.environ.get("PQ_ROOT", str(Path.home() / "pqbench"))).resolve()
REPO = Path(__file__).resolve().parents[2]
SECRET_ENV = ("HF_TOKEN", "HF_TOKEN_FILE", "HUGGING_FACE_HUB_TOKEN")


def default_cores(n=6):
    """First logical CPU of each core id (lscpu), up to n cores; same rule as run_all.sh.
    On WSL2 these are vCPUs, so one CPU per physical core is the intent, not a guarantee."""
    try:
        out = subprocess.run(["lscpu", "-p=CPU,CORE"], capture_output=True, text=True, timeout=30).stdout
        seen, cpus = set(), []
        rows = sorted((int(c), int(k)) for c, k in (l.split(",")[:2] for l in out.splitlines()
                                                     if l and not l.startswith("#")) if k != "")
        for cpu, core in sorted(rows, key=lambda r: (r[1], r[0])):
            if core not in seen:
                seen.add(core)
                cpus.append(cpu)
        if len(cpus) >= 2:
            return ",".join(map(str, cpus[:n]))
    except Exception:
        pass
    return ",".join(map(str, range(min(n, os.cpu_count() or 1))))


CORES = os.environ.get("PQ_CORES") or default_cores()
THREADS = int(os.environ.get("PQ_THREADS") or len(CORES.split(",")))


def cpuset(s):
    """'0-2,4' -> {0, 1, 2, 4}; None or junk -> empty set."""
    out = set()
    for part in str(s or "").replace(" ", "").split(","):
        if not part:
            continue
        a, _, b = part.partition("-")
        if not a.isdigit() or (b and not b.isdigit()):
            return set()
        out.update(range(int(a), int(b or a) + 1))
    return out


def ready(p):
    """Finished download: a file, or a model dir with weights and no .part left."""
    p = Path(p)
    if p.is_file():
        return True
    if not p.is_dir():
        return False
    fs = list(p.iterdir())
    return (not any(f.name.endswith(".part") for f in fs)
            and any(f.suffix in (".safetensors", ".qnm") for f in fs))


def rel(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return Path(p).name


def scrub(text):
    """Strip machine details from logs: PQ_ROOT, repo dir, home, user dirs, host name."""
    text = (text.replace(str(ROOT), "$PQ_ROOT").replace(str(REPO), "$REPO")
            .replace(str(Path.home()), "~"))
    text = re.sub(r"/mnt/[a-z]/Users/[^/\s\"']+|/(?:home|Users)/[^/\s\"']+"
                  r"|[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"']+", "<user-dir>", text)
    host = socket.gethostname()
    return re.sub(rf"\b{re.escape(host)}\b", "<host>", text) if len(host) >= 3 else text


def child_env(base=None):
    """Environment for benchmark children: no tokens, runtime defaults for OMP waiting."""
    e = dict(base if base is not None else os.environ)
    for k in SECRET_ENV + ("OMP_WAIT_POLICY",):
        e.pop(k, None)
    return e


def run_capture(cmd, env, timeout):
    """subprocess.run that turns a timeout into rc='timeout' plus the partial output."""
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           env=env, timeout=timeout, errors="replace")
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired as ex:
        out = ex.output or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        return "timeout", out + f"\n[timeout after {timeout}s]\n"
