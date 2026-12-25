#!/usr/bin/env python3
"""Parallel ranged Hugging Face downloader with resume and sha256 check (stdlib only).

Each file is split into 32 MiB ranges fetched by a shared worker pool, written in
place into <file>.part, then checked against the LFS sha256 from the Hub API.
Small files are fetched whole and checked too when the Hub lists an LFS sha256
(plain git files have none). Files that already exist with the right size are kept.
The token is sent to huggingface.co only: it is dropped on redirects to another host.
Gated repos need a token: HF_TOKEN_FILE=/path/to/token or HF_TOKEN (never stored here).
401/403/404 fail at once (repo terms not accepted, or no token); other errors retry.

Usage: PQ_ROOT=~/pqbench python3 download_models.py [owner/repo | repo-substring ...]
"""
import hashlib, json, os, sys, threading, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(os.environ.get("PQ_ROOT", str(Path.home() / "pqbench")))
MODELS = ROOT / "models"
WORKERS = int(os.environ.get("PQ_DL_WORKERS", "16"))
CHUNK = 32 << 20
UA = {"User-Agent": "bench-client"}
_tf = os.environ.get("HF_TOKEN_FILE")
if _tf and os.path.exists(_tf):
    UA["Authorization"] = "Bearer " + open(_tf).read().strip()
elif os.environ.get("HF_TOKEN"):
    UA["Authorization"] = "Bearer " + os.environ["HF_TOKEN"].strip()
FATAL_HTTP = (401, 403, 404)
GATED_HINT = "terima syarat repo di halaman Hugging Face-nya, lalu `hf auth login`"

REVISIONS = {  # the versions behind the published results. PQ_LATEST_MODELS=1 takes the newest instead.
    "LiquidAI/LFM3-1.7B-GGUF": "cd0c74c575b5c416f3011b5b4c298077f26ca8c2",
    "WiTi4Bit/LFM3-1.7B-qnm": "9968729646c9d6a93d626590b107a44056600c9f",
    "WiTi4Bit/gemma-3-1b-it-qnm-16bit": "23d33ac2ff15cd6d85041a12a7c8f59b868e19c4",
    "WiTi4Bit/gemma-3-1b-it-qnm-4bit": "143eaf1ab5618604ccb1bd3277d23cf2a7a13545",
    "WiTi4Bit/gemma-3-270m-it-qnm-4bit": "d4061ed49b80dc2cc29a3a7683c3f51fde9b4b36",
    "WiTi4Bit/gemma-3-270m-it-qnm-4bit-2m": "161474760457111e9b38d3661a322a26ea2cfd81",
    "ggml-org/gemma-3-1b-it-GGUF": "f9c28bcd85737ffc5aef028638d3341d49869c27",
    "unsloth/gemma-3-1b-it-GGUF": "f0b45be0aac41bd6a100a4b5734cad5f67255bfb",
    "unsloth/gemma-3-270m-it-GGUF": "c90975dbd40c0c7b275fefaae758c3415c906238",
}

JOBS = [  # priority order: complete QNM/GGUF pairs first, big references last
    ("WiTi4Bit/gemma-3-270m-it-qnm-4bit", None, "gemma-3-270m-it-qnm-4bit"),
    ("WiTi4Bit/gemma-3-270m-it-qnm-4bit-2m", None, "gemma-3-270m-it-qnm-4bit-2m"),
    ("unsloth/gemma-3-270m-it-GGUF", ["gemma-3-270m-it-Q4_0.gguf", "gemma-3-270m-it-Q3_K_M.gguf",
     "gemma-3-270m-it-Q4_K_M.gguf", "gemma-3-270m-it-Q8_0.gguf", "gemma-3-270m-it-F16.gguf"], "gemma-3-270m-it-gguf"),
    ("WiTi4Bit/LFM3-1.7B-qnm", None, "LFM3-1.7B-qnm"),
    ("LiquidAI/LFM3-1.7B-GGUF", ["LFM3-1.7B-QAD-Q4_0.gguf", "LFM3-1.7B-Q4_K_M.gguf"], "LFM3-1.7B-gguf"),
    ("WiTi4Bit/gemma-3-1b-it-qnm-16bit", None, "gemma-3-1b-it-qnm-16bit"),
    ("ggml-org/gemma-3-1b-it-GGUF", ["gemma-3-1b-it-f16.gguf", "gemma-3-1b-it-Q8_0.gguf", "gemma-3-1b-it-Q4_K_M.gguf"], "gemma-3-1b-it-gguf"),
    ("WiTi4Bit/gemma-3-1b-it-qnm-4bit", None, "gemma-3-1b-it-qnm-4bit"),
    ("unsloth/gemma-3-1b-it-GGUF", ["gemma-3-1b-it-Q4_0.gguf", "gemma-3-1b-it-Q3_K_M.gguf", "gemma-3-1b-it-BF16.gguf"], "gemma-3-1b-it-gguf"),
    ("LiquidAI/LFM3-1.7B-GGUF", ["LFM3-1.7B-BF16.gguf"], "LFM3-1.7B-gguf"),
]

class SameHostAuthRedirect(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but keep the token only when the host stays the same."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and (urllib.parse.urlparse(newurl).hostname
                                != urllib.parse.urlparse(req.full_url).hostname):
            new.remove_header("Authorization")
        return new


OPENER = urllib.request.build_opener(SameHostAuthRedirect())


def api(repo):
    rev = None if os.environ.get("PQ_LATEST_MODELS") == "1" else REVISIONS.get(repo)
    url = f"https://huggingface.co/api/models/{repo}" + (f"/revision/{rev}" if rev else "")
    req = urllib.request.Request(url + "?blobs=true", headers=UA)
    with OPENER.open(req, timeout=60) as r:
        d = json.load(r)
    return d["sha"], {s["rfilename"]: s for s in d["siblings"]}


class FileJob:
    def __init__(self, repo, rev, fn, meta, outdir):
        self.repo, self.rev, self.fn = repo, rev, fn
        self.size = meta.get("size") or 0
        self.sha = (meta.get("lfs") or {}).get("sha256")
        self.dst = outdir / fn
        self.part = outdir / (fn + ".part")
        self.state = outdir / (fn + ".chunks.json")
        self.url = f"https://huggingface.co/{repo}/resolve/{rev}/{fn}"
        self.lock = threading.Lock()
        outdir.mkdir(parents=True, exist_ok=True)
        n = max(1, -(-self.size // CHUNK))
        self.done = set(json.loads(self.state.read_text())) if self.state.exists() else set()
        if not self.state.exists() and self.part.exists() and self.part.stat().st_size < self.size:
            have = self.part.stat().st_size  # contiguous prefix from a plain single-stream download
            self.done = {i for i in range(n) if (i + 1) * CHUNK <= have}
        elif not self.state.exists() and self.part.exists():
            self.part.unlink()  # full-size .part without chunk state: contents unknown, start over
        self.todo = [i for i in range(n) if i not in self.done]
        self.n = n
        if self.todo:
            with open(self.part, "ab"):
                pass
            if self.part.stat().st_size < self.size:
                with open(self.part, "r+b") as f:
                    f.truncate(self.size)
            self.state.write_text(json.dumps(sorted(self.done)))

    def fetch(self, i):
        a = i * CHUNK
        b = min(self.size, a + CHUNK) - 1
        for attempt in range(40):
            try:
                req = urllib.request.Request(self.url, headers={**UA, "Range": f"bytes={a}-{b}"})
                with OPENER.open(req, timeout=60) as r:
                    data = r.read()
                if len(data) != b - a + 1:
                    raise IOError(f"short read {len(data)}")
                with open(self.part, "r+b") as f:
                    f.seek(a)
                    f.write(data)
                with self.lock:
                    self.done.add(i)
                    self.state.write_text(json.dumps(sorted(self.done)))
                return
            except urllib.error.HTTPError as e:
                if e.code in FATAL_HTTP:
                    raise RuntimeError(f"{self.repo}/{self.fn}: HTTP {e.code}, {GATED_HINT}") from None
                print(f"[retry {attempt}] {self.fn}#{i}: {e}", flush=True)
                time.sleep(min(60, 2 * (attempt + 1)))
            except Exception as e:
                print(f"[retry {attempt}] {self.fn}#{i}: {e}", flush=True)
                time.sleep(min(60, 2 * (attempt + 1)))
        raise RuntimeError(f"{self.fn} chunk {i} failed")

    def finish(self):
        if self.sha:
            h = hashlib.sha256()
            with open(self.part, "rb") as f:
                for blk in iter(lambda: f.read(1 << 22), b""):
                    h.update(blk)
            if h.hexdigest() != self.sha:
                self.state.unlink(missing_ok=True)
                self.part.unlink(missing_ok=True)
                raise RuntimeError(f"{self.fn}: sha256 mismatch, .part dihapus, jalankan ulang")
        os.replace(self.part, self.dst)
        self.state.unlink(missing_ok=True)


def small(repo, rev, fn, outdir, sha=None):
    outdir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(f"https://huggingface.co/{repo}/resolve/{rev}/{fn}", headers=UA)
    with OPENER.open(req, timeout=60) as r:
        data = r.read()
    if sha and hashlib.sha256(data).hexdigest() != sha:
        raise RuntimeError(f"{fn}: sha256 mismatch")
    tmp = outdir / (fn + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, outdir / fn)


def main():
    sel = sys.argv[1:]
    manifest, big, failed = [], [], []
    for repo, files, sub in JOBS:
        if sel and not any((k == repo) if "/" in k else (k in repo) for k in sel):
            continue
        try:
            rev, sib = api(repo)
        except Exception as e:
            failed.append(f"{repo}: {e}")
            print(f"FAIL {repo}: {e}", flush=True)
            continue
        outdir = MODELS / sub
        for fn in (files or sorted(sib)):
            if fn == ".gitattributes":
                continue
            meta = sib.get(fn)
            if meta is None:
                failed.append(f"{repo}/{fn}: tidak ada di repo")
                print(f"FAIL {repo}/{fn}: tidak ada di repo", flush=True)
                continue
            manifest.append({"repo": repo, "revision": rev, "file": fn, "size": meta.get("size"),
                             "sha256": (meta.get("lfs") or {}).get("sha256")})
            dst = outdir / fn
            if dst.exists() and dst.stat().st_size == (meta.get("size") or dst.stat().st_size):
                continue
            if (meta.get("size") or 0) < CHUNK:
                try:
                    small(repo, rev, fn, outdir, (meta.get("lfs") or {}).get("sha256"))
                except Exception as e:
                    hint = f", {GATED_HINT}" if getattr(e, "code", None) in FATAL_HTTP else ""
                    failed.append(f"{repo}/{fn}: {e}{hint}")
                    print(f"FAIL {repo}/{fn}: {e}{hint}", flush=True)
            else:
                big.append(FileJob(repo, rev, fn, meta, outdir))
    print(f"{len(big)} large files to fetch, {sum(j.size for j in big)/1e9:.2f} GB", flush=True)
    tasks = [(j, i) for j in big for i in j.todo]
    remaining = {id(j): len(j.todo) for j in big}
    rl = threading.Lock()
    t0 = time.time()

    def work(t):
        j, i = t
        if getattr(j, "dead", False):  # one fatal error per file is enough
            return
        try:
            j.fetch(i)
            with rl:
                remaining[id(j)] -= 1
                last = remaining[id(j)] == 0
            if last:
                j.finish()
                print(f"DONE {j.repo}/{j.fn} {time.time()-t0:.0f}s", flush=True)
        except Exception as e:
            if getattr(j, "dead", False):
                return
            j.dead = True
            failed.append(f"{j.fn}: {e}")
            print(f"FAIL {j.fn}: {e}", flush=True)

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(work, tasks))
    for j in big:
        if not j.todo:
            try:
                j.finish()
            except Exception as e:
                failed.append(f"{j.fn}: {e}")
    (MODELS / ("manifest_" + ("_".join(sel) or "all").replace("/", "-") + ".json")).write_text(
        json.dumps(manifest, indent=1))
    if failed:
        print("GAGAL:", *failed, sep="\n  ", flush=True)
        sys.exit(1)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
