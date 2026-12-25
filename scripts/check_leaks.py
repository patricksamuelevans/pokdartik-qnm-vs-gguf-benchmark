#!/usr/bin/env python3
"""Fail if a tracked (or staged) text file contains machine-internal details.

Looks for absolute home or user paths, WSL mount paths, private IP addresses,
email addresses other than GitHub noreply, and common access-token shapes.
Run before every push:  python scripts/check_leaks.py
"""
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PATTERNS = {
    "unix home path": re.compile(r"(?<![\w$~])/(?:home|Users)/[A-Za-z0-9._-]+/"),
    "root home path": re.compile(r"(?<![\w$])/root/[A-Za-z0-9._-]"),
    "windows user path": re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+(?!<)[A-Za-z0-9._ -]+[\\/]", re.I),
    "wsl mount path": re.compile(r"/mnt/[a-z]/Users/", re.I),
    "private ip": re.compile(r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01])|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))\.\d{1,3}\.\d{1,3}\b"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com)[A-Za-z0-9-]+\.[A-Za-z0-9.-]+"),
    "hf token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "github token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}
# Lines that only describe the patterns themselves (scrubbers, this checker).
ALLOW_LINE = re.compile(r"re\.compile|PATTERNS|scrub|ALLOW_LINE")
SKIP_SUFFIX = {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".gguf", ".safetensors"}


def files():
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                         cwd=REPO, capture_output=True, check=True).stdout
    return [REPO / f for f in out.decode().split("\0") if f]


def main():
    hits = 0
    for p in files():
        if p.suffix.lower() in SKIP_SUFFIX or not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for no, line in enumerate(text.splitlines(), 1):
            if ALLOW_LINE.search(line):
                continue
            for kind, rx in PATTERNS.items():
                m = rx.search(line)
                if m:
                    hits += 1
                    print(f"{p.relative_to(REPO)}:{no}: {kind}: {m.group(0)[:60]}")
    if hits:
        print(f"{hits} kemungkinan kebocoran. Perbaiki sebelum push.")
        return 1
    print("bersih: tidak ada path, IP, email, atau token internal")
    return 0


if __name__ == "__main__":
    sys.exit(main())
