#!/usr/bin/env python3
"""Byte-level check: are QNM q4m blocks the same as GGML Q4_0 blocks?

Both formats use 18 bytes per 32 weights: an f16 scale d, then 16 bytes of
4-bit codes, weight = (code - 8) * d. They differ in nibble order:
  * QNM q4m:   byte j holds elements 2j (low nibble) and 2j+1 (high nibble)
  * GGML Q4_0: byte j holds elements j (low nibble) and j+16 (high nibble)
So the raw bytes never match, but the scales and codes can. This script checks,
for every 4-bit q4m tensor in a .qnm file:
  1. raw_layout_is_q4_0      the raw bytes decode as Q4_0 to QNM's own values
  2. values_match_q4_0       after reordering the nibbles, Q4_0 decoding gives
                             exactly QNM's own dequantized values
  3. byte_identical_*        the (raw / reordered) bytes equal a Q4_0 tensor of
                             the GGUF, by hash, so no name mapping is needed
  4. block_match_fraction    for tensors without an exact match, the share of
                             identical 18-byte blocks in the matching GGUF
                             tensor. The GGUF tensor is found by name through
                             gguf-py's tensor name map for the GGUF's arch; only
                             if that fails, the best same-size Q4_0 tensor is used
                             ("match_by" tells which).
The GGUF should be stock `llama-quantize --pure ... Q4_0` from the same BF16.

Usage: python3 qnm_vs_q4_0_bytes.py <model.qnm> <q4_0.gguf> <out.json>
Needs numpy, torch, the model's qnm_reader.py (next to model.qnm) and gguf-py.
"""
import hashlib, json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("PQ_ROOT", str(Path.home() / "pqbench")))
sys.path.insert(0, str(ROOT / "src/llama.cpp/gguf-py"))
import gguf  # noqa: E402

PROBE_BLOCKS = 2048  # blocks used to pick the best same-size GGUF tensor


def q4_0_dequant(blocks):
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
    lo = (blocks[:, 2:] & 0x0F).astype(np.int16) - 8
    hi = (blocks[:, 2:] >> 4).astype(np.int16) - 8
    return (np.concatenate([lo, hi], axis=1) * d[:, None]).reshape(-1)


def q4m_to_q4_0(blocks):
    """Reorder QNM's interleaved nibbles into GGML Q4_0 order; scales untouched."""
    p = blocks[:, 2:]
    codes = np.empty((blocks.shape[0], 32), dtype=np.uint8)
    codes[:, 0::2] = p & 0x0F
    codes[:, 1::2] = p >> 4
    out = blocks.copy()
    out[:, 2:] = codes[:, :16] | (codes[:, 16:] << 4)
    return out


def field(g, key):
    f = g.fields.get(key)
    if f is None:
        return None
    if hasattr(f, "contents"):
        return f.contents()
    v = f.parts[f.data[0]]
    return bytes(v).decode() if v.dtype == np.uint8 else v[0]


def name_map(g):
    """HF tensor name -> GGUF tensor name, via gguf-py; None if the arch is unknown."""
    try:
        arch = field(g, "general.architecture")
        inv = {v: k for k, v in gguf.MODEL_ARCH_NAMES.items()}
        tm = gguf.get_tensor_name_map(inv[arch], int(field(g, f"{arch}.block_count")))
        return lambda n: tm.get_name(n, try_suffixes=(".weight", ".bias"))
    except Exception:
        return None


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    qnm_path, gguf_path, out_path = map(Path, sys.argv[1:4])
    sys.path.insert(0, str(qnm_path.parent))
    from qnm_reader import QNMReader  # noqa: E402
    r = QNMReader(str(qnm_path))

    g = gguf.GGUFReader(str(gguf_path))
    by_hash, by_len, by_name, type_count = {}, {}, {}, {}
    to_gguf = name_map(g)
    for t in g.tensors:
        tn = t.tensor_type.name
        type_count[tn] = type_count.get(tn, 0) + 1
        if tn == "Q4_0":
            b = np.asarray(t.data).reshape(-1).view(np.uint8)
            by_hash[sha(b)] = t.name
            by_len.setdefault(b.size, []).append((t.name, b))
            by_name[t.name] = b

    rows, mode_count = [], {}
    for e in r.entries.values():
        mode = r.mode(e)
        bits = int(e.get("bits", r.index.get("bits", 4)) or 0)
        mode_count[f"{mode}/{bits}bit"] = mode_count.get(f"{mode}/{bits}bit", 0) + 1
        if mode not in ("q4m", "qnm") or bits != 4:
            continue
        nel = int(e["n_elems"])
        buf = bytes(r._entry_buf(e))
        if nel % 32 or len(buf) != nel // 32 * 18:
            rows.append({"name": e["name"], "note": "not a plain 18-byte/32 layout", "bytes": len(buf)})
            continue
        raw = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 18)
        ggml = q4m_to_q4_0(raw)
        own = r.tensor(e["name"]).reshape(-1).numpy()
        row = {"name": e["name"], "blocks": int(raw.shape[0]),
               "raw_layout_is_q4_0": bool(np.array_equal(own, q4_0_dequant(raw))),
               "values_match_q4_0": bool(np.array_equal(own, q4_0_dequant(ggml))),
               "byte_identical_raw": by_hash.get(sha(raw)),
               "byte_identical_reordered": by_hash.get(sha(ggml))}
        if not row["byte_identical_reordered"]:
            best = None
            gname = to_gguf(e["name"]) if to_gguf else None
            if gname and gname in by_name and by_name[gname].size == ggml.size:
                best = (gname, by_name[gname])
                row["match_by"] = "name"
            else:  # name map failed: best same-size Q4_0 tensor on a block sample
                best_hits = -1
                n = min(PROBE_BLOCKS, raw.shape[0])
                for name, b in by_len.get(ggml.size, []):
                    hits = int(np.all(b.reshape(-1, 18)[:n] == ggml[:n], axis=1).sum())
                    if hits > best_hits:
                        best, best_hits = (name, b), hits
                if best:
                    row["match_by"] = "size"
            if best:
                gb = best[1].reshape(-1, 18)
                row["best_gguf_tensor"] = best[0]
                row["block_match_fraction"] = round(float(np.all(gb == ggml, axis=1).mean()), 6)
                row["scale_match_fraction"] = round(float(np.all(gb[:, :2] == ggml[:, :2], axis=1).mean()), 6)
        rows.append(row)

    q = [x for x in rows if "blocks" in x]
    nb = sum(x["blocks"] for x in q)
    near = [x for x in q if not x["byte_identical_reordered"] and "block_match_fraction" in x]
    res = {
        "qnm_file": qnm_path.name, "gguf_file": gguf_path.name,
        "qnm_tensor_modes": mode_count, "gguf_tensor_types": type_count,
        "q4m_tensors": len(q),
        "q4m_tensors_raw_layout_is_q4_0": sum(x["raw_layout_is_q4_0"] for x in q),
        "q4m_tensors_values_match_q4_0_after_nibble_reorder": sum(x["values_match_q4_0"] for x in q),
        "q4m_tensors_byte_identical_raw": sum(bool(x["byte_identical_raw"]) for x in q),
        "q4m_tensors_byte_identical_after_nibble_reorder": sum(bool(x["byte_identical_reordered"]) for x in q),
        "q4m_blocks": nb,
        "q4m_blocks_in_byte_identical_tensors": sum(x["blocks"] for x in q if x["byte_identical_reordered"]),
        "q4m_tensors_matched_by_name": sum(x.get("match_by") == "name" for x in q),
        "q4m_tensors_matched_by_size": sum(x.get("match_by") == "size" for x in q),
        "q4m_tensors_without_gguf_q4_0_counterpart": sum(
            1 for x in q if not x["byte_identical_reordered"] and "match_by" not in x),
        "q4m_blocks_identical_overall_fraction": round(
            (sum(x["blocks"] for x in q if x["byte_identical_reordered"]) +
             sum(x["blocks"] * x["block_match_fraction"] for x in near)) / nb, 6) if nb else None,
        "q4m_blocks_identical_fraction_of_compared": round(
            (sum(x["blocks"] for x in q if x["byte_identical_reordered"]) +
             sum(x["blocks"] * x["block_match_fraction"] for x in near)) /
            max(1, sum(x["blocks"] for x in q if x["byte_identical_reordered"]) + sum(x["blocks"] for x in near)), 6),
        "note": "byte checks compare after reordering QNM nibbles into GGML Q4_0 order",
        "tensors": rows,
    }
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "tensors"}, indent=2))


if __name__ == "__main__":
    main()
