#!/usr/bin/env python3
"""Native-runtime WikiText-2 PPL for WiTi4Bit Gemma-3 QNM models (CPU int4pack + dr9).

Protocol: first 4 windows of 512 raw tokens from WikiText-2 test (same file as
llama-perplexity / native QNM probes). Each window is [BOS] + 512 tokens,
length 513; loss averages the 512 next-token predictions. Repeats the
model's native runtime forward (int4pack linear kernels + dr9 attention).
The 16-bit mode uses a provided runtime path that re-packs weights at load.
"""
import argparse, importlib.util, json, math, os, sys, time
from pathlib import Path
import torch

ROOT = os.environ.get("QNM_EVAL_ROOT", str(Path(__file__).resolve().parents[2]))
WIKI = ROOT + "/data/wikitext2_test_sample.txt"


def load_runtime(path):
    spec = importlib.util.spec_from_file_location("witi_ppl_runtime", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["witi_ppl_runtime"] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["4bit", "16bit"], required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--runtime", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--attention", choices=["dr9", "softmax"], default="dr9",
                    help="dr9 = runtime default; softmax = the runtime's own baseline option")
    ap.add_argument("--weight-mode", choices=["int4", "bf16"], default="int4",
                    help="16-bit kind only: int4 = runtime default repack at load; bf16 = true 16-bit path")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rt = load_runtime(args.runtime)
    model_dir = Path(args.model_dir)
    t0 = time.perf_counter()
    if args.kind == "4bit":
        other, qw, qs, idx = rt.load_int4_state_dict(model_dir, progress=True)
        model, missing, unexpected = rt.build_gemma3_model_int4(
            str(model_dir), other, qw, qs)
    else:
        int4 = args.weight_mode == "int4"
        other, qw, qs, _ = rt.load_split4_state_dict(
            model_dir, use_int4_linear=int4, out_dtype=torch.bfloat16,
            progress=True, use_cache=True, mode_label="int4pack" if int4 else "bf16")
        model, missing, unexpected = rt.build_gemma3_model(
            model_dir, other, qw, qs, compute_dtype=torch.bfloat16)
    del other, qw, qs
    if args.attention == "dr9":
        rt.install_dr9_attention(model, "dr9", args.seed)
    model.eval()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    text = open(WIKI, encoding="utf-8").read()
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    bos = tok.bos_token_id
    if bos is None:
        bos = 2
    win = 512
    rec = {
        "tag": args.tag, "kind": args.kind, "model_dir": str(model_dir),
        "runtime": args.runtime,
        "runtime_mode": ("int4pack" if args.kind == "4bit" or args.weight_mode == "int4" else "bf16")
                        + "+" + args.attention,
        "tokens_total": int(ids.numel()),
        "tokens_per_window": win, "n_windows": args.windows,
        "windows": [], "ppl": None,
        "load_seconds": round(time.perf_counter() - t0, 2),
    }
    losses = []
    with torch.inference_mode():
        for i in range(args.windows):
            base = i * win
            if base + win > ids.numel():
                break
            w = torch.cat([
                torch.tensor([int(bos)], dtype=ids.dtype),
                ids[base:base + win],
            ]).unsqueeze(0)
            torch.manual_seed(args.seed + i)
            t1 = time.perf_counter()
            out = model(input_ids=w, labels=w)
            loss = float(out.loss.item())
            losses.append(loss)
            rec["windows"].append({
                "index": i, "tokens": win, "loss": round(loss, 6),
                "ppl": round(math.exp(loss), 4),
                "seconds": round(time.perf_counter() - t1, 2),
            })
            print(f"[{args.tag}] win {i}: ppl={math.exp(loss):.4f} "
                  f"loss={loss:.4f} ({rec['windows'][-1]['seconds']}s)", flush=True)
            del out, w
    mean_nll = sum(losses) / len(losses)
    rec["nll"] = round(mean_nll, 6)
    rec["ppl"] = round(math.exp(mean_nll), 4)
    rec["total_seconds"] = round(time.perf_counter() - t0, 2)
    print("RESULT_JSON=" + json.dumps(rec), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(rec, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
