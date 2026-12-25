#!/usr/bin/env python3
"""Build a GGUF that mirrors the per-tensor precision of a QNM Gemma file.

    make_mirror_gguf.py <qnm_model_dir> <f16.gguf> <out.gguf>

Exactly the tensors that the QNM file stores in 4-bit become GGML Q4_0, every
other tensor stays as it is in the 16-bit GGUF (F16, norms F32). The 4-bit/16-bit
decision is made with the PokDarTIK runtime's own reader (_scan_shard_headers in
runtime_chat/chat_runtime_public.py) and the same test load_int4_state_dict uses
(mode in signed-grid/qnm/unknown), not from tensor names. HF names are mapped to
GGUF names with gguf-py's tensor name map for the GGUF's architecture.

The file is written with stock llama-quantize, to <out>.tmp: base type Q4_0 with
--pure and one anchored --tensor-type override per tensor, Q4_0 for the tensors QNM
stores in 4-bit and the 16-bit file's own type for all others. (llama-quantize only
applies overrides when the base type is a quantized type, so a F16 base would
silently ignore them.) Every tensor type is then checked against the plan before
the file is renamed to <out>. Gemma specifics: the GGUF
has no output.weight, the output reuses token_embd, just as the QNM runtime reuses
the 4-bit embedding codes for its tied lm_head. Norm weights are copied as they
are, the +1 offset is already in the 16-bit GGUF.

A sidecar <out>.json lists the mirrored tensors, unmapped names, bytes and bpw of
both files. It holds file names only, no paths.
"""
import json, os, re, subprocess, sys, tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pq_common import ROOT, THREADS  # noqa: E402

sys.path.insert(0, str(ROOT / "src/llama.cpp/gguf-py"))
sys.path.insert(0, str(ROOT / "src/runtime_chat"))
import gguf  # noqa: E402

QUANTIZE = ROOT / "src/llama.cpp/build/bin/llama-quantize"
Q4_MODES = ("signed-grid", "qnm", "unknown")  # load_int4_state_dict: q4_mode


def qnm_modes(model_dir):
    """{hf_name: (is_4bit, mode)} as the runtime reads it, plus total tensor bytes."""
    from chat_runtime_public import _scan_shard_headers  # the runtime's own reader
    files, qnm_index, shapes, _dtypes, _n = _scan_shard_headers(model_dir)
    out = {}
    for name in shapes:
        meta = qnm_index.get(name)
        mode = meta.get("mode", "signed-grid") if meta is not None else None  # same default as the runtime
        out[name] = (mode in Q4_MODES, mode)
    tensor_bytes = 0
    for f in files:  # tensor data only, without the safetensors json header
        with open(f, "rb") as fh:
            tensor_bytes += f.stat().st_size - 8 - int.from_bytes(fh.read(8), "little")
    return out, sum(f.stat().st_size for f in files), tensor_bytes


def name_map(reader):
    arch = bytes(reader.fields["general.architecture"].parts[-1]).decode()
    arch_id = next(k for k, v in gguf.MODEL_ARCH_NAMES.items() if v == arch)
    n_blocks = int(reader.fields[f"{arch}.block_count"].parts[-1][0])
    return arch, gguf.get_tensor_name_map(arch_id, n_blocks)


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    qdir, src, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    modes, qnm_bytes, qnm_tensor_bytes = qnm_modes(qdir)
    rd = gguf.GGUFReader(str(src))
    arch, tmap = name_map(rd)
    src_types = {t.name: t.tensor_type for t in rd.tensors}
    n_params = int(sum(int(t.n_elements) for t in rd.tensors))
    del rd

    plan, unmapped, missing = {}, [], []
    for hf, (is4, _mode) in sorted(modes.items()):
        g = tmap.get_name(hf, try_suffixes=(".weight", ".bias"))
        if g is None:
            unmapped.append(hf)
            continue
        if g not in src_types:
            missing.append(f"{hf} -> {g}")
            continue
        plan[g] = is4
    if "lm_head.weight" not in modes and "output.weight" not in src_types:
        tied = "token_embd dipakai juga sebagai output di kedua file (tied)"
    else:
        tied = "output terpisah"
    if unmapped or missing:
        sys.exit(f"nama tidak terpetakan {unmapped} / tidak ada di GGUF {missing}")
    extra = sorted(set(src_types) - set(plan))  # GGUF tensors QNM does not store (e.g. rope freqs)
    q4 = sorted(g for g, is4 in plan.items() if is4)

    tmp = out.with_name(out.name + ".tmp")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        for g, t in sorted(src_types.items()):
            want = "q4_0" if plan.get(g) else gguf.GGMLQuantizationType(t).name.lower()
            tf.write("^" + re.escape(g) + "$=" + want + "\n")
        ttf = tf.name
    try:
        cmd = [str(QUANTIZE), "--pure", "--tensor-type-file", ttf, str(src), str(tmp), "Q4_0", str(THREADS)]
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    finally:
        os.unlink(ttf)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        sys.exit("llama-quantize gagal\n" + r.stdout[-2000:] + r.stderr[-2000:])

    # verify: mirrored tensors are Q4_0, all others keep the 16-bit file's type
    out_rd = gguf.GGUFReader(str(tmp))
    got = {t.name: t.tensor_type for t in out_rd.tensors}
    gguf_tensor_bytes = int(sum(int(t.n_bytes) for t in out_rd.tensors))
    del out_rd
    bad = [f"{g}: {got.get(g)!r}" for g in src_types
           if got.get(g) != (gguf.GGMLQuantizationType.Q4_0 if plan.get(g) else src_types[g])]
    if bad or set(got) != set(src_types):
        tmp.unlink(missing_ok=True)
        sys.exit(f"tipe tensor tidak sesuai rencana ({len(bad)}): {bad[:10]}")
    os.replace(tmp, out)

    gbytes = out.stat().st_size
    side = {
        "qnm_model": qdir.name, "source_gguf": src.name, "output_gguf": out.name, "arch": arch,
        "tool": "llama-quantize --pure Q4_0 + --tensor-type-file (^name$=q4_0 untuk tensor 4-bit QNM, "
                "tipe asal untuk tensor lain), llama.cpp stok",
        "decision": "runtime_chat _scan_shard_headers + mode in (signed-grid, qnm, unknown), seperti "
                    "load_int4_state_dict",
        "qnm_tensors": len(modes), "qnm_tensors_4bit": sum(1 for v in modes.values() if v[0]),
        "tensors_mirrored_q4_0": len(q4), "mirrored": q4,
        "unmapped": unmapped, "gguf_only_tensors": extra, "tied_output": tied,
        "other_tensor_types": dict(Counter(gguf.GGMLQuantizationType(t).name
                                           for g, t in src_types.items() if not plan.get(g))),
        "n_params_gguf": n_params, "qnm_bytes": qnm_bytes, "gguf_bytes": gbytes,
        "qnm_bpw": round(qnm_bytes * 8 / n_params, 3), "gguf_bpw": round(gbytes * 8 / n_params, 3),
        "gguf_over_qnm_bytes": round(gbytes / qnm_bytes, 4),
        "qnm_tensor_bytes": qnm_tensor_bytes, "gguf_tensor_bytes": gguf_tensor_bytes,
        "gguf_over_qnm_tensor_bytes": round(gguf_tensor_bytes / qnm_tensor_bytes, 4),
        "note": "File GGUF juga menyimpan tokenizer di header (QNM menyimpannya di tokenizer.json terpisah), "
                "dan norm GGUF memakai F32, QNM 16-bit. Selisih data tensor ada di gguf_over_qnm_tensor_bytes.",
    }
    Path(str(out) + ".json").write_text(json.dumps(side, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in side.items() if k != "mirrored"}, indent=1))


if __name__ == "__main__":
    main()
