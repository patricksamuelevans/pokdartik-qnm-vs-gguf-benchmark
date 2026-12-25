#!/usr/bin/env python3
"""Fetch the WikiText-2 test sample used by the native PPL runs.

The sample is 600 raw test rows from Salesforce/wikitext
(config wikitext-2-raw-v1), joined with a blank line. The file is not stored in
the repository; this script rebuilds it and checks its SHA-256.
"""
import argparse
import hashlib
import json
import pathlib
import sys
import urllib.parse
import urllib.request

BASE = "https://datasets-server.huggingface.co/rows"
TARGET_ROWS = 600
EXPECTED_BYTES = 191316
EXPECTED_SHA256 = "f272c48e6f82943ebb31bb07616c28ef80314c290724f4399d299cae042197ff"


def fetch_rows() -> list[str]:
    rows: list[str] = []
    offset = 0
    length = 100
    while len(rows) < TARGET_ROWS:
        query = urllib.parse.urlencode(
            {
                "dataset": "Salesforce/wikitext",
                "config": "wikitext-2-raw-v1",
                "split": "test",
                "offset": offset,
                "length": length,
            }
        )
        with urllib.request.urlopen(BASE + "?" + query, timeout=90) as response:
            payload = json.load(response)
        batch = payload.get("rows", [])
        if not batch:
            break
        for item in batch:
            rows.append(item.get("row", {}).get("text", ""))
            if len(rows) == TARGET_ROWS:
                break
        offset += len(batch)
        print(f"fetched {len(rows)} rows", flush=True)
    if len(rows) != TARGET_ROWS:
        raise RuntimeError(f"expected {TARGET_ROWS} rows, got {len(rows)}")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default=str(pathlib.Path(__file__).resolve().parents[1] / "data" / "wikitext2_test_sample.txt"),
    )
    args = parser.parse_args()

    text = "\n\n".join(fetch_rows())
    data = text.encode("utf-8")
    sha256 = hashlib.sha256(data).hexdigest()
    if len(data) != EXPECTED_BYTES or sha256 != EXPECTED_SHA256:
        print(
            "Mismatch: the upstream dataset or API result changed. "
            f"Got {len(data)} bytes sha256 {sha256}; "
            f"expected {EXPECTED_BYTES} bytes sha256 {EXPECTED_SHA256}.",
            file=sys.stderr,
        )
        return 1

    out = pathlib.Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    print(f"saved {out} ({len(data)} bytes, sha256 {sha256})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
