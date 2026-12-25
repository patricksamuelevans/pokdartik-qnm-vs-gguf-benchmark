#!/usr/bin/env python3
"""Load one WiTi4Bit Gemma QNM Python runtime model once and decode per prompt.

Modes (first argument):
  gemma4          4-bit runtime, default dr9 attention
  gemma4_softmax  4-bit runtime, the runtime's own softmax attention option
  gemma16v2_avx2, gemma16v2_int4, gemma16v2_bf16    the newer 16-bit script (chat_runtime_int16_split4.py) with its
                  default softmax attention. Its default weight mode, vnni-int8, needs a CPU with AVX-VNNI.
  gemma16         16-bit runtime default (weight-mode auto): linears repacked to int4 at load, dr9
  gemma16_bf16    16-bit runtime true 16-bit path (weight-mode bf16), dr9
  gemma16_softmax, gemma16_bf16_softmax    the same two with the runtime's own softmax option
Prints one RESULT_JSON line with per-prompt decode tok/s and decode token count
(the runtime's own decode timer), wall seconds per prompt, load seconds,
affinity and threads. CPU only. The caller sets CUDA_VISIBLE_DEVICES="" and taskset.
"""
import contextlib, importlib.util, io, json, os, re, sys, time
from pathlib import Path

ROOT = Path(os.environ.get("PQ_ROOT", str(Path.home() / "pqbench")))
SRC = ROOT / "src"
TOK_RE = re.compile(r"decode (\d+) token\s+[\d.]+s\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s")
PROMPTS = json.loads(os.environ["BENCH_PROMPTS"])
N_NEW = int(os.environ.get("BENCH_N_NEW", "64"))
THREADS = int(os.environ.get("BENCH_THREADS", "6"))


def load_runtime(path):
    spec = importlib.util.spec_from_file_location("qnm_rt", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qnm_rt"] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    kind, model_dir = sys.argv[1], sys.argv[2]
    import torch
    torch.set_num_threads(THREADS)
    v2 = kind.startswith("gemma16v2_")
    attention = "softmax" if v2 or kind.endswith("_softmax") else "dr9"
    info = {"kind": kind, "model_dir": Path(model_dir).name, "attention": attention,
            "affinity": sorted(os.sched_getaffinity(0)),
            "torch_threads": torch.get_num_threads(), "torch": torch.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cuda_available": torch.cuda.is_available()}
    t0 = time.perf_counter()
    if kind.startswith("gemma4"):
        rt = load_runtime(SRC / "runtime_chat/chat_runtime_public.py")
        other, qw, qs, idx = rt.load_int4_state_dict(Path(model_dir), progress=False)
        model, missing, unexpected = rt.build_gemma3_model_int4(model_dir, other, qw, qs)
        del other, qw, qs
        info["mode"] = "int4pack_cpu (chat_runtime_public.py)"
    elif v2:
        rt = load_runtime(SRC / "runtime-gemma-3-1b-it-qnm-16bit/chat_runtime_int16_split4.py")
        rt._CPU_THREADS = THREADS  # what its --threads option sets
        mode = kind.split("_")[1]
        dtype = torch.float32 if mode == "avx2" else torch.bfloat16
        other, qw, qs, _ = rt.load_split4_state_dict(Path(model_dir), linear_mode=mode, out_dtype=dtype, progress=False)
        model, missing, unexpected = rt.build_gemma3_model(Path(model_dir), other, qw, qs, compute_dtype=dtype)
        del other, qw, qs
        info["mode"], info["weight_mode"] = f"newer script, weight-mode {mode}", mode
    elif kind.startswith("gemma16"):
        rt = load_runtime(SRC / "runtime-gemma-3-1b-it-qnm-16bit/chat_runtime_int16_split4_only.py")
        int4 = "bf16" not in kind
        if int4 and (rt._INT4PACK_CPU is None or rt._INT4MM_CPU is None):
            raise SystemExit("int4 kernel unavailable")
        other, qw, qs, _ = rt.load_split4_state_dict(
            Path(model_dir), use_int4_linear=int4, out_dtype=torch.bfloat16,
            progress=False, use_cache=True, mode_label="bf16+int4" if int4 else "bf16")
        model, missing, unexpected = rt.build_gemma3_model(
            Path(model_dir), other, qw, qs, compute_dtype=torch.bfloat16)
        del other, qw, qs
        info["mode"] = ("weight-mode auto: linears repacked to int4pack at load" if int4
                        else "weight-mode bf16: 16-bit weights, bf16 compute")
        info["weight_mode"] = "int4" if int4 else "bf16"
    else:
        raise SystemExit("unknown kind " + kind)
    if attention == "dr9":
        rt.install_dr9_attention(model, "dr9", 42)
    model.eval()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    rt.collect_stop_ids = lambda m, t: set()  # force the full N_NEW decode
    info["load_s"] = round(time.perf_counter() - t0, 3)
    info["load_missing_count"] = len(missing)
    info["load_missing"] = sorted(str(k) for k in missing)[:100]  # key names only
    info["prompts"] = {}
    for name, prompt in PROMPTS.items():
        buf = io.StringIO()
        t1 = time.perf_counter()
        with contextlib.redirect_stdout(buf):
            rt.generate_reply(model, tok, prompt, N_NEW, 0.0, 1.0)
        wall = time.perf_counter() - t1
        m = TOK_RE.findall(buf.getvalue())
        info["prompts"][name] = {"tok_s": float(m[-1][1]) if m else None,
                                 "n_tokens": int(m[-1][0]) if m else None,
                                 "wall_s": round(wall, 3),
                                 "text_tail": buf.getvalue()[-300:]}
    print("RESULT_JSON=" + json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
