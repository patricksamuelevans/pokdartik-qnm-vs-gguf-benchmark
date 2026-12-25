#!/usr/bin/env python3
"""Scores the token ids made by make_items.py with PokDarTIK's own Gemma runtime (CPU).

Same loading, kernels and attention as scripts/native/native_gemma_ppl.py. The prompt is run
once and its KV cache is reused for every choice, the way the runtime's chat loop does it.
usage: score_gemma.py kind attention model_dir runtime.py items threads
  kind = 4bit | 16bit_int4 | 16bit_bf16 | v2_<weight mode of the newer 16-bit script>      attention = dr9 | softmax
"""
import copy, importlib.util, sys
from pathlib import Path

import torch

kind, attention, model_dir, runtime, items, threads = sys.argv[1:7]
torch.set_num_threads(int(threads))
spec = importlib.util.spec_from_file_location("witi_runtime", runtime)
rt = importlib.util.module_from_spec(spec)
sys.modules["witi_runtime"] = rt
real, sys.stdout = sys.stdout, sys.stderr  # the runtime prints progress
spec.loader.exec_module(rt)
d = Path(model_dir)
if kind == "4bit":
    other, qw, qs, _ = rt.load_int4_state_dict(d, progress=False)
    model = rt.build_gemma3_model_int4(str(d), other, qw, qs)[0]
elif kind.startswith("v2_"):
    mode, rt._CPU_THREADS = kind[3:], int(threads)
    dt = torch.float32 if mode in ("avx2", "vnni-int8") else torch.bfloat16
    other, qw, qs, _ = rt.load_split4_state_dict(d, linear_mode=mode, out_dtype=dt, progress=False)
    model = rt.build_gemma3_model(d, other, qw, qs, compute_dtype=dt)[0]
else:
    i4 = kind == "16bit_int4"
    other, qw, qs, _ = rt.load_split4_state_dict(d, use_int4_linear=i4, out_dtype=torch.bfloat16, progress=False,
                                                 use_cache=True, mode_label="int4pack" if i4 else "bf16")
    model = rt.build_gemma3_model(d, other, qw, qs, compute_dtype=torch.bfloat16)[0]
del other, qw, qs
if attention == "dr9":
    rt.install_dr9_attention(model, "dr9", 42)
model.eval()
sys.stdout = real


def pairs(logits, targets):
    logits = logits.double() if logits.shape[0] < 64 else logits.float()
    lp = torch.log_softmax(logits, -1)
    t = torch.tensor(targets)
    return [f"{a:.5f},{b}" for a, b in zip(lp.gather(1, t[:, None])[:, 0].tolist(), logits.argmax(-1).tolist())]


def nums(f):
    return [int(x) for x in f.readline().split()]


with open(items) as f, torch.inference_mode():
    while head := f.readline().split():
        _, iid, _, K = head
        ctx, ch = nums(f), [nums(f) for _ in range(int(K))]
        torch.manual_seed(42)
        if len(ctx) == 1:  # wiki window: one plain forward pass, same as the PPL script
            for k, x in enumerate(ch):
                lg = model(input_ids=torch.tensor([ctx + x[:-1]]), use_cache=False).logits[0]
                print("R", iid, k, *pairs(lg, x), flush=True)
            continue
        out = model(input_ids=torch.tensor([ctx]), use_cache=True)
        first = out.logits[0, -1:]
        for k, x in enumerate(ch):
            r = pairs(first, x[:1])
            if len(x) > 1:
                past = copy.deepcopy(out.past_key_values) if k + 1 < len(ch) else out.past_key_values
                r += pairs(model(input_ids=torch.tensor([x[:-1]]), past_key_values=past, use_cache=True).logits[0], x[1:])
            print("R", iid, k, *r, flush=True)
print("SCORE_OK", file=sys.stderr)
