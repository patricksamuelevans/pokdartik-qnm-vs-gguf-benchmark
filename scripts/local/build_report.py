#!/usr/bin/env python3
"""Build the local-rerun report from data/local_results.json.

Writes
  * docs/LOCAL_RERUN.md         full tables and fairness notes, in Indonesian
  * charts/local_00_ringkasan.png  scoreboard, who is ahead per model and test
  * charts/local_06_cara_uji.png   how the test works
  * charts/local_01_speed.png   decode speed per QNM/GGUF pair
  * charts/local_02_ppl.png     PPL relative to the 16-bit reference per pair
  * charts/local_04_hellaswag.png  HellaSwag questions answered right (when data/local_bench.json exists)
  * charts/local_05_speed_arm.png  speed on the ARM machine (when data/local_results_arm.json exists)
  * charts/local_03_mirip.png   next-word agreement with the original model (when data/local_bench.json exists)
  * README.md                   the block between the LOCAL_RERUN markers
Chart titles are written from the numbers, so a different result gives a
different title. Charts carry no uncertainty disclaimers; those live in the docs.
Protocol facts (tokens, temperature, rounds, commits, the QNM 16-bit mode) are
shown on the chart or read from the data.
"""
import json
import logging
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA = json.loads((REPO / "data/local_results.json").read_text(encoding="utf-8"))


def optional(name):
    f = REPO / "data" / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


BENCH, ARM = optional("local_bench.json"), optional("local_results_arm.json")  # see bench/ and PQ_SUMMARY_OUT
X86B = optional("local_results_x86b.json")  # the same speed pairs on a second x86 machine
CH = REPO / "charts"
CAPTION = {"local_00_ringkasan": "Siapa yang lebih bagus di setiap uji; kecepatan QNM 16-bit memakai mode int4",
           "local_06_cara_uji": "Cara uji", "local_01_speed": "Kecepatan di laptop; QNM 16-bit memakai mode int4",
           "local_02_ppl": "Kenaikan perplexity dari model asli",
           "local_03_mirip": "Top-1 agreement dengan model asli", "local_04_hellaswag": "Hasil benchmark HellaSwag",
           "local_05_speed_arm": "Kecepatan di CPU ARM; QNM 16-bit memakai mode int4"}
INT4_NOTE = "QNM 16-bit memakai mode int4: weight linear diubah ke int4 saat model dimuat."
Q16_LABEL = ("Gemma-1B file 16-bit", "gemma1b_16bit")
# one strong blue for GGUF, its pale tint for QNM; every bar is named, so color is never the only cue
QNM_C, GGUF_C, TEXT, MUTED, GRID = "#A9C6FF", "#2272FF", "#0F172A", "#64748B", "#E2E8F0"
BG, BG_GRID, CARD_EDGE, EYEBROW = "#F6F9FF", "#E4EBF9", "#DBE6F7", "#0284D6"
MONO = "DejaVu Sans Mono"
START, END = "<!-- LOCAL_RERUN:START -->", "<!-- LOCAL_RERUN:END -->"
CHART_NAME = {"LFM3-1.7B 4-bit": "LFM3 1.7B", "Gemma-270M 4-bit": "Gemma 3 270M, versi 4-bit",
              "Gemma-270M 4-bit-2m": "Gemma 3 270M, versi 4-bit-2m", "Gemma-1B 4-bit": "Gemma 3 1B, versi 4-bit",
              "Gemma-1B file 16-bit": "Gemma 3 1B, versi 16-bit"}
GGUF_NAME = {"GGUF_Q4_0_mirror": "Q4_0 mirror", "GGUF_Q4_0_mirror_2m": "Q4_0 mirror",
             "GGUF_Q4_0_pure": "Q4_0 pure", "GGUF_Q4_0_matched": "Q4_0 pure", "GGUF_Q4_0": "Q4_0 unsloth",
             "GGUF_Q4_0_official": "Q4_0 QAD resmi", "GGUF_Q8_0": "Q8_0", "GGUF_F16": "F16", "GGUF_BF16": "BF16"}


def n(x, d=2):
    return "n/a" if x is None else f"{x:.{d}f}".replace(".", ",")


def pairs(data=DATA):
    out = []
    for p in data.get("pairs", []):
        V = data["groups"][p["group"]]["variants"]
        q, g = V[p["qnm"]], V[p["gguf"]]
        gname = GGUF_NAME.get(p["gguf"], p["gguf"].replace("GGUF_", ""))
        # bar names, each with its own size; the mirror file is Q4_0 where QNM is 4-bit
        bars = (f"GGUF {gname.split()[0]} ({n(p['bpw'][1], 1)} bpw)", f"QNM ({n(p['bpw'][0], 1)} bpw)")
        out.append({"label": p["label"], "bars": bars, "name": CHART_NAME.get(p["label"], p["label"]), "gname": gname,
                    "p": p, "q": q, "g": g})
    return out


def tok_s(x):
    """token/s of QNM and GGUF in a pair, both from the blocks that the ratio comes from."""
    return x["p"].get("tok_s") or [x[k]["speed"]["mean_tok_s"] for k in "qg"]


def pct(v):
    """81%, or 99,6% when rounding would claim a full 100%."""
    return n(v, 1 if 99.5 <= v < 100 else 0) + "%"


def winner(ratio):
    """Better is better, whichever side it is; None only when both are equal at two decimals.
    ratio is above 1 when GGUF is ahead (GGUF/QNM speed, QNM/GGUF PPL)."""
    return "GGUF" if round(ratio, 2) > 1 else "QNM" if round(1 / ratio, 2) > 1 else None


def times(v):
    """1,4x, or 1,05x below 1,1x so a small lead is not rounded up."""
    return n(v, 1 if v >= 1.1 else 2) + "x"


def rough(v):
    """5x, or 1,7x below 2x. For ARM, where the ratio moves too much between blocks for more digits."""
    return n(v, 0) + "x" if v >= 2 else times(v)


def x_range(vals, fmt=times):
    lo, hi = fmt(min(vals)), fmt(max(vals))
    return lo if lo == hi else f"{lo} sampai {hi}"


def style():
    """Inter and JetBrains Mono from $PQ_ROOT/fonts (setup.sh); DejaVu when they are missing."""
    global MONO
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # quiet about missing in-between weights
    fonts = Path(os.environ.get("PQ_ROOT", str(Path.home() / "pqbench"))) / "fonts"
    names = set()
    for f in sorted(fonts.glob("*.ttf")):
        font_manager.fontManager.addfont(str(f))
        names.add(font_manager.FontProperties(fname=str(f)).get_name())
    sans = ["Inter"] if "Inter" in names else []
    MONO = "JetBrains Mono" if "JetBrains Mono" in names else MONO
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#CBD5E1",
                         "axes.grid": True, "grid.color": GRID, "font.family": sans + ["DejaVu Sans"], "font.size": 12,
                         "axes.titleweight": "bold", "xtick.color": MUTED, "ytick.color": MUTED})


def headline(what, rows, than="dari", tie="", scoped=False):
    """Short conclusion, for example 'GGUF selalu lebih cepat dari PokDarTIK QNM'. Details go in the subtitle.
    'selalu' only when every 4-bit pair has the same winner. When the 16-bit file has another winner, or the
    result for it depends on the QNM mode (scoped), the title says it is about the 4-bit models."""
    names = {"GGUF": "GGUF", "QNM": "PokDarTIK QNM"}
    four, wins = [x[-1] for x in rows if "16-bit" not in x[0]], [x[-1] for x in rows]
    if len(four) == 4 and len(set(four)) == 1 and four[0]:
        low = "QNM" if four[0] == "GGUF" else "GGUF"
        scope = " di model 4-bit" if scoped or set(wins) != set(four) else ""
        return f"{names[four[0]]} selalu {what} {than} {names[low]}{scope}"
    g, q = wins.count("GGUF"), wins.count("QNM")
    if g == q:
        return f"GGUF dan PokDarTIK QNM imbang {tie}".strip()
    top, low = ("GGUF", "QNM") if g > q else ("QNM", "GGUF")
    return f"{names[top]} lebih sering {what} {than} {names[low]}"


def speed_text(rows, ratios, where, fmt=times, split=False):
    """Headline and subtitle of a speed chart. The range is over the pairs the headline is about."""
    title = headline("lebih cepat", rows)
    if split and "selalu" in title and "model 4-bit" not in title:  # faster on every model, but not in every block
        title = title.replace("selalu lebih cepat", "lebih cepat") + " di semua model"
    rs = [r for x, r in zip(rows, ratios) if "di model 4-bit" not in title or "16-bit" not in x[0]]
    if len({winner(r) for r in rs}) > 1:
        return title, "Diuji di " + where
    return title, ("Sekitar " if fmt is rough else "") + x_range([max(r, 1 / r) for r in rs], fmt) + " lebih cepat, diuji di " + where


def px(v):
    """Font size in points for a height in pixels of the 2400 x 1350 image."""
    return v * 72 / 200


def wrap_px(fig, text, width, **kw):
    """Break text into lines that fit a pixel width, measured with the real font."""
    rend, lines = fig.canvas.get_renderer(), [""]
    for word in text.split():
        trial = (lines[-1] + " " + word).strip()
        t = fig.text(0, 0, trial, **kw)
        fits = t.get_window_extent(rend).width <= width
        t.remove()
        if fits or not lines[-1]:
            lines[-1] = trial
        else:
            lines.append(word)
    return lines


def card(eyebrow, title, subtitle):
    """16:9 card for X/Twitter (2400 x 1350). Conclusion on the left, an empty white card on the right.
    Returns the figure, its axes, the two drawing helpers, and the card's x, y, width, height."""
    W, H = 2400, 1350
    fig = plt.figure(figsize=(12, 6.75), dpi=200, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    for v in range(0, W + 1, 80):
        ax.axvline(v, color=BG_GRID, lw=0.8, zorder=0)
    for v in range(0, H + 1, 80):
        ax.axhline(v, color=BG_GRID, lw=0.8, zorder=0)

    def box(x, y, w, h, rad, z=2, **kw):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rad}", mutation_aspect=1,
                                    zorder=z, **kw))

    def text(x, y, t, size, color=TEXT, weight="bold", **kw):
        return ax.text(x, y, t, fontsize=px(size), color=color, fontweight=weight, zorder=5,
                       **{"va": "center", **kw})

    # left column: eyebrow, conclusion, context, which runtime ran what
    lx, lw_ = 100, 700
    size = 82
    lines = wrap_px(fig, title, lw_, fontsize=px(size), fontweight="bold")
    while len(lines) > 6:
        size -= 4
        lines = wrap_px(fig, title, lw_, fontsize=px(size), fontweight="bold")
    sub = wrap_px(fig, subtitle, lw_, fontsize=px(38), fontweight="medium")
    lh = size * 1.18
    y = (H - (70 + lh * len(lines) + 30 + 52 * len(sub) + 70 + 2 * 62)) / 2
    text(lx, y + 18, eyebrow, 32, EYEBROW, "medium", family=MONO)
    y += 70
    for ln in lines:
        text(lx, y + lh / 2, ln, size)
        y += lh
    y += 30
    for ln in sub:
        text(lx, y + 26, ln, 38, MUTED, "medium")
        y += 52
    y += 70
    for col, lab in ((GGUF_C, "GGUF di llama.cpp"), (QNM_C, "QNM di runtime QNM")):
        box(lx, y + 9, 34, 34, 9, fc=col, ec="none")
        text(lx + 54, y + 27, lab, 34, TEXT, "medium")
        y += 62

    # card
    cx, cy, cw, ch = 870, 80, 1450, 1190
    box(cx, cy, cw, ch, 40, z=1, fc="white", ec=CARD_EDGE, lw=1.6)
    return fig, ax, box, text, (cx, cy, cw, ch)


def save(fig, fname):
    path = CH / fname
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return path


def paired_chart(rows, eyebrow, title, subtitle, axis_note, fname, note=None):
    """Two bars per model, GGUF above QNM.
    rows = [(name, (gguf name, qnm name), gguf value, qnm value, gguf label, qnm label, verdict, winner)]"""
    fig, ax, box, text, (cx, cy, cw, ch) = card(eyebrow, title, subtitle)
    text(cx + 60, cy + 66, axis_note, 34, MUTED, "medium")
    k = len(rows)
    y0, y1 = cy + 118, cy + ch - (34 + 54 * bool(note))
    rh = min(300, (y1 - y0) / k)
    y0 += ((y1 - y0) - rh * k) / 2
    bx, bh = cx + 440, min(62, rh * 0.25)
    full = cx + cw - 60 - 150 - bx  # leaves room for the value
    vmax = max(max(r[2], r[3]) for r in rows)
    for i, (name, (gname, qname), gv, qv, gl, ql, verdict, win) in enumerate(rows):
        t = y0 + rh * i
        if i:
            ax.plot([cx + 60, cx + cw - 60], [t, t], color=CARD_EDGE, lw=1.2, zorder=2)
        text(cx + 60, t + rh * 0.20, name, 38)
        text(cx + cw - 60, t + rh * 0.20, verdict, 36, GGUF_C if win == "GGUF" else TEXT if win else MUTED,
             "bold" if win else "medium", ha="right")
        for yy, v, lab, nm, col in ((t + rh * 0.48, gv, gl, gname, GGUF_C), (t + rh * 0.77, qv, ql, qname, QNM_C)):
            w = max(full * v / vmax, 8)
            box(bx, yy - bh / 2, w, bh, min(12, w / 2), fc=col, ec="none")
            text(cx + 60, yy, nm, 31, TEXT, "medium")
            text(bx + w + 20, yy, lab, 38, GGUF_C if col == GGUF_C else TEXT)
    if note:
        text(cx + 60, cy + ch - 34, note, 26, MUTED, "medium")
    return save(fig, fname)


ARM_WHERE = "mesin ARM"


def size_note():
    """QNM Gemma keeps the tokenizer next to the weights, GGUF keeps it inside the file."""
    got = {}
    for e in (DATA.get("provenance") or {}).get("downloads", []):
        if e["repo"].startswith("WiTi4Bit/gemma"):
            t = got.setdefault(e["repo"].split("/")[1], [0, 0])
            t[0] += e["size"] or 0
            t[1] += (e["size"] or 0) if "token" in e["file"] else 0
    if not got:
        return []
    return ["- Kami menyamakan ukuran weight. Kolom MB dan bpw untuk QNM Gemma hanya menghitung file weight, karena",
            f"  tokenizer-nya ({n(max(t for _, t in got.values()) / 1e6, 0)} MB) berada di file terpisah. Total isi folder QNM adalah "
            + ", ".join(f"`{k}` {n(v / 1e6, 0)} MB" for k, (v, _) in got.items()) + "."]


def new_script():
    """The repo of the 16-bit file also holds a second script with its own C kernels (GCC). Its numbers come from bench/summarize_new_script.py."""
    f = REPO / "data/local_16bit_new_script.json"
    d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    if not d:
        return []
    s, q = d["speed"], d["quality"]
    old, gg = s["QNM_16bit_softmax"]["mean_tok_s"], s["GGUF_F16"]["mean_tok_s"]
    ways = [(m, s.get(f"QNM_16bit_new_{m}"), q.get(m)) for m in ("vnni-int8", "int4", "avx2", "bf16")]
    return ["- Repo itu juga berisi script kedua dengan kernel C sendiri, `chat_runtime_int16_split4.py`. Mode default-nya, `vnni-int8`,",
            "  membutuhkan CPU dengan AVX-VNNI. Laptop ini tidak mendukungnya, jadi kecepatan mode itu belum diketahui. Di CPU yang",
            "  mendukung, mode itu mungkin lebih cepat. Kualitasnya tetap dapat kami hitung dengan instruksi pengganti yang hasilnya sama.",
            f"- Kami mengukur script kedua bergantian dengan script di tabel utama ({n(old)} token/detik) dan GGUF F16 ({n(gg)}).",
            f"  Semua memakai attention softmax, dan {d['clean_blocks']} dari {d['all_blocks']} blok bersih.", "",
            "  | Mode script kedua | token/detik | perplexity 8192 token | top-1 agreement |", "  |---|---:|---:|---:|",
            *[f"  | {m} | {n(a['mean_tok_s']) if a else 'tidak bisa dijalankan'} | {n(b['ppl']) if b else 'tidak diukur'} | "
              + (f"{n(b['same_next_word_pct'], 1)}%" if b else "tidak diukur") + " |" for m, a, b in ways], ""]


def bf16_note(P):
    """Why the 16-bit pair uses the BF16 file, and what the F16 file gave."""
    x = next((x for x in P if x["p"]["gguf"] == "GGUF_BF16"), None)
    if not x:
        return []
    p, f = x["p"], DATA["f16_check"]
    ahead = p["blocks_qnm_ahead"]
    return ["- GGUF Gemma-1B 16-bit tersedia dalam F16 (ggml-org) dan BF16 (unsloth). Bobotnya sama, tetapi `llama.cpp` menghitungnya",
            "  dengan cara yang berbeda. File yang lebih cepat di setiap mesin mewakili GGUF, sama seperti QNM yang memakai mode",
            "  tercepatnya. Untuk laptop, kami menetapkan aturan ini sebelum mengukur BF16.",
            "- Kami mengukur pasangan ini beberapa kali. Di sesi pertama, QNM lebih cepat dari F16. Di sesi kedua, BF16 lebih cepat dari QNM.",
            "  Hasil itu berbeda dengan komputer x86 kedua. Jadi, kami mengulangnya di kedua mesin, dan QNM lebih cepat. Sebelum sesi terakhir,",
            "  kami menetapkan bahwa semua blok BF16 digabung, apa pun hasilnya.",
            f"- Dari gabungan {p['blocks']} blok bersih, kecepatan BF16 {n(p['speedup_gguf_over_qnm'])}x dan F16 {n(f['f16_over_qnm'])}x dibanding QNM. "
            f"QNM lebih cepat dari BF16 di {ahead} dari {p['blocks']} blok. Penyebabnya ada di bagian",
            "  [Mengapa hasil Gemma-1B 16-bit berubah-ubah](#mengapa-hasil-gemma-1b-16-bit-berubah-ubah)."]


def why_16bit_section():
    """Threads, foreign load and RAM speed: why the 16-bit winner is not the same everywhere."""
    d, full = optional("local_16bit_threads.json"), DATA.get("full_16bit_check")
    if not d or not full:
        return []
    d = d["machines"]
    name = {"laptop": "Laptop", "x86b": "Komputer x86 kedua"}
    rows = [(name[k], v, s) for k, v in d.items() for s in v["sessions"]]
    busy, calm = sorted((s for s in d["laptop"]["sessions"] if s["threads"] == 4), key=lambda s: -s["foreign_pct_mean"])
    q, b = "QNM_16bit_softmax", "GGUF_BF16"
    lap = d["laptop"]
    need = calm["tok_s"][b] * calm["gguf_file_gb"]
    out = ["## Mengapa hasil Gemma-1B 16-bit berubah-ubah", "",
           "| Mesin | Thread | Beban program lain | QNM | GGUF F16 | GGUF BF16 | Kecepatan baca RAM |", "|---|---:|---:|---:|---:|---:|---:|"]
    for m, v, s in rows:
        t = s["tok_s"]
        top = max(t.values())
        cell = [f"**{n(t[k], 1)}**" if t[k] == top else n(t[k], 1) for k in (q, "GGUF_F16", b)]
        out.append(f"| {m} | {s['threads']} | {n(s['foreign_pct_mean'], 0)}% | " + " | ".join(cell) + f" | {n(v['ram_read_gb_s'][str(s['threads'])], 0)} GB/detik |")
    out += ["", "Angka kecepatan memakai token/detik, dan angka tebal paling cepat. Baris dengan 1 thread, dan 2 thread di laptop, hanya memakai 2 blok.", "",
            f"- **GGUF 16-bit terutama dibatasi oleh RAM.** Setiap token harus membaca sekitar {n(calm['gguf_file_gb'], 1)} GB weight. Di laptop, {n(calm['tok_s'][b], 1)} token/detik berarti",
            f"  sekitar {n(need, 0)} GB/detik, sedangkan RAM hanya mampu {n(lap['ram_read_gb_s']['4'], 0)} GB/detik. Karena itu, menambah thread dari 2 ke 4 hampir tidak membuatnya lebih cepat.",
            "- **QNM dibatasi oleh CPU.** Mode tercepatnya mengecilkan weight menjadi int4 saat memuat model, jadi data yang dibaca jauh lebih",
            "  sedikit. Kecepatannya naik jika thread bertambah, dan turun jika program lain memakai CPU.",
            f"- **Beban laptop mengubah pemenangnya.** Saat beban program lain {n(busy['foreign_pct_mean'], 0)}%, kecepatan QNM {n(busy['tok_s'][q], 1)} dan BF16 {n(busy['tok_s'][b], 1)} token/detik. Saat bebannya",
            f"  {n(calm['foreign_pct_mean'], 0)}%, QNM naik menjadi {n(calm['tok_s'][q], 1)}, sedangkan BF16 tetap sekitar {n(calm['tok_s'][b], 1)}. File F16 juga terpengaruh",
            f"  beban, dari {n(calm['tok_s']['GGUF_F16'], 1)} turun menjadi {n(busy['tok_s']['GGUF_F16'], 1)}. Perbandingan ini hanya berasal dari dua sesi.",
            f"- **Mode int4 menurunkan kualitas.** Jika QNM menghitung dengan bf16 dan attention softmax, kualitasnya hampir sama dengan GGUF. Dengan mode itu, GGUF {n(full['gguf_over_qnm'], 1)}x lebih",
            f"  cepat di laptop ({full['blocks']} blok)" + (f" dan {n(X86B['full_16bit_check']['gguf_over_qnm'], 1)}x lebih cepat di komputer x86 kedua ({X86B['full_16bit_check']['blocks']} blok)." if X86B and X86B.get("full_16bit_check") else "."), ""]
    return out


def test_dates():
    """First and last date over the result files the report is built from."""
    days = sorted({json.loads(f.read_text(encoding="utf-8"))["generated"] for f in (REPO / "data").glob("local_*.json")})
    return days[0] if len(days) == 1 else f"{days[0]} sampai {days[-1]}"


def second_x86_new_script():
    d = optional("local_16bit_new_script_x86b.json")
    if not d:
        return []
    names = {"QNM_16bit_softmax": "script di tabel utama, int4", "QNM_16bit_new_int4": "script kedua, int4", "QNM_16bit_new_avx2": "script kedua, avx2",
             "QNM_16bit_new_bf16": "script kedua, bf16", "GGUF_F16": "GGUF F16"}
    best = sorted(d["speed"].items(), key=lambda kv: -kv[1]["mean_tok_s"])
    return [f"Tabel berikut berisi file Gemma-1B 16-bit dengan kedua script PokDarTIK di mesin ini. Dari {d['all_blocks']} blok, {d['clean_blocks']} blok bersih.",
            "CPU ini juga tidak mendukung AVX-VNNI, jadi mode `vnni-int8` tidak bisa dijalankan.", "", "| Yang dijalankan | token/detik |", "|---|---:|",
            *[f"| {names[k]} | {n(v['mean_tok_s'])} |" for k, v in best], ""]


def second_x86_section():
    """The speed pairs again on a second x86 machine, next to the main numbers."""
    B = {x["label"]: x for x in pairs(X86B)} if X86B else {}
    if not B:
        return []
    m, pr, pd = X86B["machine"], X86B["protocol"], X86B["paired"]
    main = {x["label"]: x["p"]["speedup_gguf_over_qnm"] for x in pairs()}
    side = {k: winner(x["p"]["speedup_gguf_over_qnm"]) for k, x in B.items()}
    differ = [k for k, w in side.items() if w != winner(main[k])]
    out = ["## Diulang di komputer x86 kedua", "",
           f"Kami mengulang uji kecepatan yang sama di {m['cpu']}, Linux tanpa WSL, {pr['threads']} thread. Dua dari empat core",
           "hanya untuk uji ini, dan program lain memakai core sisanya. Karena itu, kami hanya menghitung beban di core uji.", "",
           "Uji pertama memakai 3 core tanpa pembatasan. Kami menghentikannya setelah 2 blok karena keduanya terganggu. GGUF lebih",
           "cepat di kedua blok itu. Sebelum hasilnya keluar, kami menetapkan laptop sebagai sumber angka utama. Uji ini hanya pembanding.", "",
           "| Pasangan | Mode QNM | token/detik QNM / GGUF | GGUF/QNM di sini | Rentang antar blok | GGUF/QNM di laptop |",
           "|---|---|---|---:|---|---:|"]
    out += [f"| {k} | {x['p']['qnm']} | {n(x['q']['speed']['mean_tok_s'])} / {n(x['g']['speed']['mean_tok_s'])} | {n(x['p']['speedup_gguf_over_qnm'])}x | "
            f"{n(x['p']['ratio_min'])}x sampai {n(x['p']['ratio_max'])}x ({x['p']['blocks']} dari {x['p']['blocks_all']} blok) | {n(main[k])}x |"
            for k, x in B.items()]
    other = [k for k, x in B.items() if x["p"]["gguf"] != {y["label"]: y["p"]["gguf"] for y in pairs()}[k]]
    end = ["Pemenangnya sama di semua pasangan." if not differ else "Pemenangnya berbeda di " + ", ".join(differ) + "."]
    f = X86B.get("f16_check")
    if f:
        top = "BF16" if f["bf16_over_f16"] > 1 else "F16"
        end += [f"Kami menguji GGUF F16 dan BF16 bergantian dengan QNM dalam {f['blocks']} blok bersih di dua sesi tambahan.",
                f"Di mesin ini, {top} lebih cepat, jadi {top} mewakili GGUF. Dibanding QNM, kecepatan F16 {n(f['f16_over_qnm'])}x dan BF16 {n(f['bf16_over_qnm'])}x."]
        ahead = [x["p"] for x in B.values() if x["p"]["group"] == "gemma1b_16bit"]
        if ahead and ahead[0]["blocks_qnm_ahead"]:
            end += [f"QNM lebih cepat dari {top} di {ahead[0]['blocks_qnm_ahead']} dari {ahead[0]['blocks']} blok."]
    elif other:
        end += [f"Di mesin ini, kami baru menguji {', '.join(other)} dengan GGUF {B[other[0]]['gname']}. File BF16 belum diuji di sini."]
    return out + ["", *end,
                  f"Rata-rata beban program lain di core uji adalah {n(pd['foreign_pct_mean'], 1)}%.", ""] + second_x86_new_script()


def arm_bf16_note():
    f = ARM.get("f16_check")
    if not f:
        return []
    low, high = ("BF16", "F16") if f["bf16_over_f16"] < 1 else ("F16", "BF16")
    qnm = f["bf16_over_qnm" if low == "BF16" else "f16_over_qnm"]
    return [f"- Kami menguji GGUF F16 dan BF16 untuk Gemma-1B 16-bit dalam {f['blocks']} blok bersih. Di mesin ini, {high} lebih cepat, jadi",
            f"  {high} mewakili GGUF. Kecepatan {low} hanya {n(qnm)}x dari QNM. Di laptop, hasil kedua file itu terbalik."
            if qnm < 1 else f"  {high} mewakili GGUF."]


def arm_section():
    """ARM speed table for docs/LOCAL_RERUN.md. Ratios only: the machine is shared, so token/detik moves a lot."""
    P = pairs(ARM) if ARM else []
    if not P:
        return []
    pr, b = ARM.get("protocol") or {}, sum(x["p"]["blocks_all"] for x in P)
    out = ["## Kecepatan di mesin ARM", "",
           f"Uji ini kecil dan berjalan di DGX Spark (CPU ARM64) dengan {pr.get('threads')} core dan {pr.get('threads')} thread. Prompt, jumlah token, dan runtime-nya",
           "sama seperti di laptop. Kami hanya menguji mode QNM yang cepat di laptop. Mesin ini dipakai bersama, jadi angkanya",
           f"berubah-ubah. Program lain mengganggu {b - sum(x['p']['blocks'] for x in P)} dari {b} blok, dan blok itu tidak masuk median.", "",
           "| Pasangan | Mode QNM | GGUF/QNM (median) | Rentang antar blok | Jika semua blok dihitung |", "|---|---|---:|---|---:|"]
    out += [f"| {x['label']} | {x['p']['qnm']} | {n(x['p']['speedup_gguf_over_qnm'])}x | {n(x['p']['ratio_min'])}x sampai "
            f"{n(x['p']['ratio_max'])}x ({x['p']['blocks']} blok) | {n(x['p']['ratio_all_blocks'])}x ({x['p']['blocks_all']} blok) |"
            for x in P]
    low = min(x["p"].get("ratio_min_all_blocks", 0) for x in P)
    every = [f"- File GGUF di tabel ini lebih cepat di semua {b} blok, termasuk yang terganggu. Selisih terkecilnya {n(low)}x."] if round(low, 2) > 1 else []
    return out + ["", *every, "- Kami mengubah cara mengukur di tengah pengujian. Uji pertama memakai 8 core. Kami menghentikannya karena semua",
                  "  bloknya terganggu. Pada satu blok Gemma-270M 4-bit di uji itu, QNM lebih cepat, 4,02 vs 3,70 token/detik.",
                  "  Saat itu program lain memakai sampai 90% CPU.",
                  "- Setelah melihat sebagian angkanya, kami memakai 4 core dan 3 blok per pasangan. Kami juga hanya menghitung beban",
                  "  di core yang dipakai.",
                  "- Besar selisih di ARM hanya perkiraan kasar. Contohnya, selisih Gemma-1B 4-bit turun jika blok yang terganggu ikut dihitung.",
                  "- `llama.cpp` di mesin ini dibuat tanpa instruksi dotprod, i8mm, dan SVE, padahal CPU-nya mendukung. Hal ini",
                  "  merugikan GGUF.",
                  *arm_bf16_note(),
                  "- Runtime QNM untuk LFM3 memiliki kernel cepat untuk AVX2 dan belum dioptimalkan untuk ARM. Selisih besar pada LFM3",
                  "  berasal dari runtime itu, bukan dari format filenya.", ""]


def speed_bars(x):
    """Name the 16-bit QNM bar by its fastest mode, which runs linear weights as int4."""
    bars = x["bars"]
    if (x["label"], x["p"].get("group")) == Q16_LABEL:
        return bars[0], bars[1].replace("QNM (", "QNM int4 (", 1)
    return bars


def chart_speed(P):
    if not P:
        return None
    rows = []
    for x in P:
        r, (q, g) = x["p"]["speedup_gguf_over_qnm"], tok_s(x)
        win = winner(r)
        verdict = f"{win} {times(max(r, 1 / r))} lebih cepat" if win else "Sama cepat"
        rows.append((x["name"], speed_bars(x), g, q, n(g, 0 if g >= 100 else 1), n(q, 0 if q >= 100 else 1), verdict, win))
    return paired_chart(rows, "KECEPATAN DI CPU", *speed_text(rows, [x["p"]["speedup_gguf_over_qnm"] for x in P], "laptop x86 pakai 4 thread",
                                                                 split=any(x["p"].get("blocks_qnm_ahead") for x in P)),
                        "Token per detik, makin besar makin cepat", "local_01_speed.png", note=INT4_NOTE)


def scores(P):
    """Who is ahead per model and test, [(model, [winner or "Seri"])]."""
    return [(x["name"], [winner(x["p"]["speedup_gguf_over_qnm"]) or "Seri",
                         ahead(p, "same_next_word_points") or "Seri",
                         ahead(p, "ppl_pct") or "Seri", ahead(p, "accuracy_points") or "Seri"])
            for x, p, *_ in bench_pairs(P)]


def chart_summary(P):
    """Scoreboard, one row per model and one column per test."""
    rows = scores(P)
    if not rows:
        return None
    won = [w for _, ws in rows for w in ws]
    g, q = won.count("GGUF"), won.count("QNM")
    names = {"GGUF": "GGUF", "QNM": "PokDarTIK QNM"}
    top, low = ("GGUF", "QNM") if g >= q else ("QNM", "GGUF")
    title = "GGUF dan PokDarTIK QNM imbang" if g == q else f"{names[top]} lebih unggul dari {names[low]}"
    fig, ax, box, text, (cx, cy, cw, ch) = card("HASIL KESELURUHAN", title, f"Menang di {max(g, q)} dari {len(won)} perbandingan")
    cols, x0, w, y0 = ("Kecepatan", "Top-1\nagreement", "Perplexity", "HellaSwag"), cx + 440, 236, cy + 170
    text(cx + 60, cy + 90, "Pemenang", 34, MUTED, "medium")
    for j, c in enumerate(cols):
        text(x0 + w * (j + 0.5), cy + 90, c, 34, TEXT, "bold", ha="center")
    rh = (ch - 170 - 74) / len(rows)
    for i, (name, ws) in enumerate(rows):
        y = y0 + rh * i
        ax.plot([cx + 60, cx + cw - 60], [y, y], color=CARD_EDGE, lw=1.2, zorder=2)
        model, _, kind = name.partition(", ")
        text(cx + 60, y + rh / 2 - (24 if kind else 0), model, 38)
        if kind:
            text(cx + 60, y + rh / 2 + 26, kind, 31, MUTED, "medium")
        for j, win in enumerate(ws):
            mid = x0 + w * (j + 0.5)
            fc, ink = {"GGUF": (GGUF_C, "white"), "QNM": (QNM_C, TEXT)}.get(win, ("#EEF2F7", MUTED))
            box(mid - 100, y + rh / 2 - 44, 200, 88, 22, fc=fc, ec="none")
            text(mid, y + rh / 2, win, 36, ink, ha="center")
    text(cx + 60, cy + ch - 34, INT4_NOTE, 26, MUTED, "medium")
    return save(fig, "local_00_ringkasan.png")


def chart_method():
    """How the test works: same weight size, each format in its own runtime, the same tests for both."""
    fig, ax, box, text, (cx, cy, cw, ch) = card("CARA UJI", "Ukuran weight sama, runtime masing-masing", "Semua diuji di CPU, tanpa GPU")
    bw, lx, rx = 560, cx + 90, cx + cw - 90 - 560
    mid = cx + cw / 2

    def arrow(x, a, b):
        ax.annotate("", (x, b), (x, a), arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 2.4, "mutation_scale": 22}, zorder=4)

    for x, name, fc, ink, run in ((lx, "GGUF", GGUF_C, "white", "llama.cpp"), (rx, "QNM", QNM_C, TEXT, "runtime QNM")):
        box(x, cy + 90, bw, 220, 30, fc=fc, ec="none")
        text(x + bw / 2, cy + 172, name, 72, ink, ha="center")
        text(x + bw / 2, cy + 252, "ukuran weight sama", 34, ink, "medium", ha="center")
        arrow(x + bw / 2, cy + 330, cy + 415)
        box(x, cy + 435, bw, 160, 30, fc="white", ec=fc, lw=2.6)
        text(x + bw / 2, cy + 515, run, 46, TEXT, ha="center")
        arrow(x + bw / 2, cy + 615, cy + 700)
    box(lx, cy + 720, cw - 180, 380, 30, fc=BG, ec=CARD_EDGE, lw=1.6)
    text(mid, cy + 785, "Uji yang sama untuk keduanya", 40, TEXT, ha="center")
    for i, c in enumerate(("Kecepatan", "Top-1 agreement", "Perplexity", "HellaSwag")):
        x, y = lx + 50 + (i % 2) * 600, cy + 850 + (i // 2) * 116
        box(x, y, 570, 92, 22, fc="white", ec=CARD_EDGE, lw=1.6)
        text(x + 285, y + 46, c, 38, TEXT, "medium", ha="center")
    return save(fig, "local_06_cara_uji.png")


def chart_speed_arm(P):
    """Bars are speed relative to QNM, because token/detik moves with the load on the shared ARM machine."""
    if not P:
        return None
    rs = [x["p"]["speedup_gguf_over_qnm"] for x in P]
    rows = [(x["name"], speed_bars(x), r, 1, rough(r), "1x", f"{winner(r)} lebih cepat" if winner(r) else "Sama cepat", winner(r))
            for x, r in zip(P, rs)]
    return paired_chart(rows, "KECEPATAN DI CPU ARM", *speed_text(rows, rs, ARM_WHERE, rough, split=True),
                        "Kecepatan dibanding QNM, makin besar makin cepat", "local_05_speed_arm.png", note=INT4_NOTE)


def ppl_winner(q, g):
    """q and g are PPL increases in percent over the 16-bit model."""
    return winner((100 + q) / (100 + g))


def bench_pairs(P):
    """The benchmark pairs next to the speed pairs, [(speed pair, bench pair, qnm, gguf, reference)]."""
    B, M = {b["label"]: b for b in BENCH.get("pairs", [])}, BENCH.get("models", {})
    return [(x, B[x["label"]], *(M[B[x["label"]][k]] for k in ("qnm", "gguf", "reference")))
            for x in P if x["label"] in B]


def ahead(p, key):
    """Side with the better measured number, None when both are equal. The intervals are in docs/LOCAL_RERUN.md."""
    d = p[key]["gguf_minus_qnm"]
    return "GGUF" if d > 0 else "QNM" if d < 0 else None


def chart_hellaswag(P):
    rows = []
    for x, p, q, g, _ in bench_pairs(P):
        win = ahead(p, "accuracy_points")
        qv, gv = q["accuracy"]["hellaswag"], g["accuracy"]["hellaswag"]
        rows.append((x["name"], x["bars"], gv, qv, n(gv, 1) + "%", n(qv, 1) + "%",
                     f"{win} lebih tinggi" if win else "Seri", win))
    if not rows:
        return None
    title = headline("menang ujian", rows, "daripada", "di ujian")
    if BENCH.get("overall", {}).get("all_pairs", {}).get("accuracy_points", {}).get("better") == "gguf":  # certain on average
        title = "GGUF lebih unggul dari PokDarTIK QNM di HellaSwag"
    return paired_chart(rows, "BENCHMARK HELLASWAG", title,
                        f"{BENCH['questions']['hellaswag']} soal memilih kelanjutan cerita",
                        "Accuracy, makin tinggi makin bagus", "local_04_hellaswag.png")


def chart_ppl_bench(P):
    rows = []
    for x, p, q, g, ref in bench_pairs(P):
        win = ahead(p, "ppl_pct")
        gv, qv = ((m["ppl"] / ref["ppl"] - 1) * 100 for m in (g, q))
        lab = [("+" if v >= 0.5 else "") + f"{n(v, 0)}%" if abs(v) >= 0.5 else "0%" for v in (gv, qv)]
        rows.append((x["name"], x["bars"], max(gv, 0), max(qv, 0), *lab, f"{win} lebih rendah" if win else "Sama", win))
    return paired_chart(rows, "PERPLEXITY", "Perplexity " + headline("lebih rendah", rows, scoped=True),
                        "Dibanding model asli 16-bit", "Kenaikan perplexity, makin rendah makin bagus",
                        "local_02_ppl.png")


def chart_same(P):
    """How often the next-word guess equals the original's."""
    rows = []
    for x, p, q, g, _ in bench_pairs(P):
        win = ahead(p, "same_next_word_points")
        qv, gv = q["same_next_word_pct"], g["same_next_word_pct"]
        rows.append((x["name"], x["bars"], gv, qv, pct(gv), pct(qv), f"{win} lebih tinggi" if win else "Sama", win))
    if not rows:
        return None
    return paired_chart(rows, "TOP-1 AGREEMENT", "Top-1 agreement " + headline("lebih tinggi", rows, scoped=True), "Dibanding model asli 16-bit",
                        "Top-1 agreement dengan model asli, makin tinggi makin bagus", "local_03_mirip.png")


def bench_section(P):
    bp = bench_pairs(P)
    if not bp:
        return []

    def diff(d, unit, k=1):
        top = "GGUF" if d["gguf_minus_qnm"] > 0 else "QNM" if d["gguf_minus_qnm"] < 0 else None
        who = "sama" if not top else top if d["better"] != "unclear" else f"{top}, belum pasti"
        return (f"{n(d['gguf_minus_qnm'], k)}{unit} ({n(d['ci95'][0], k)} sampai {n(d['ci95'][1], k)}), "
                f"{who}")

    def table(head, get, key, unit, k):
        return [f"| Versi | {head} | Keunggulan GGUF (rentang 95%) dan pemenang |", "|---|---|---|"] + [
            f"| {x['label']} | " + " / ".join(n(v, k) if v is not None else "n/a" for v in get(q, g, r)) +
            f" | {diff(p[key], unit)} |" for x, p, q, g, r in bp] + [""]

    M = BENCH["models"]
    tok = next(iter(M.values()))["wiki_tokens"]
    out = ["## Kualitas", "",
           "QNM berjalan di runtime PokDarTIK dan GGUF berjalan di llama.cpp. Keduanya menerima token yang persis sama. Angka",
           "positif berarti GGUF lebih bagus. Pemenang adalah format dengan angka yang lebih bagus.", "",
           "Tanda *belum pasti* berarti rentang 95% selisihnya melewati nol. Pada model itu, selisihnya mungkin hanya faktor acak.", "",
           f"### HellaSwag, {BENCH['questions']['hellaswag']} soal", "", "Tabel ini menunjukkan persentase soal yang dijawab benar. Tebakan acak menghasilkan sekitar 25%.", ""]
    out += table("QNM / GGUF / model asli", lambda q, g, r: (m["accuracy"]["hellaswag"] for m in (q, g, r)),
                 "accuracy_points", " poin", 1)
    out += ["Kami memakai cara menilai yang umum, yaitu `acc_norm` dari lm-evaluation-harness. Cara ini membagi skor setiap jawaban",
            "dengan panjangnya, lalu memilih jawaban dengan skor tertinggi.", ""]
    out += [f"### Perplexity WikiText-2, {tok} token", "", "Makin kecil makin bagus. Pada Gemma-1B 16-bit, GGUF BF16 adalah model aslinya sendiri.", ""]
    out += table("QNM / GGUF / model asli", lambda q, g, r: (m["ppl"] for m in (q, g, r)), "ppl_pct", "%", 2)
    out += ["### Top-1 agreement", "",
            "Top-1 agreement adalah persentase prediksi token teratas yang sama dengan model asli 16-bit. Makin tinggi makin bagus.", "",
            "Untuk Gemma, acuannya adalah GGUF F16. Pada Gemma-1B 16-bit, GGUF BF16 menyimpan weight asli tanpa perubahan. Karena",
            "itu, hasilnya hampir 100%. File QNM juga 16-bit, tetapi mode tercepatnya menghitung dengan int4. Dengan mode yang lebih",
            f"lambat, top-1 agreement QNM naik sampai {n(max([M['gemma1b__REF_QNM_runtime']['same_next_word_pct']] + [v['same_next_word_pct'] for v in (optional('local_16bit_new_script.json') or {'quality': {}})['quality'].values()]), 1)}%, setara dengan GGUF.", ""]
    out += table("QNM / GGUF", lambda q, g, r: (m["same_next_word_pct"] for m in (q, g)), "same_next_word_points", " poin", 1)
    if BENCH.get("overall"):
        out += ["### Rata-rata semua pasangan", "",
                "Kami menghitung rata-rata ini setelah hasil per model keluar. Semua model memakai soal dan teks yang sama. Karena",
                "itu, pengambilan sampel ulang untuk rentang 95% juga memakai soal yang sama.", "", "| Rata-rata | HellaSwag | Perplexity |", "|---|---|---|"]
        out += [f"| {lab} | {diff(o['accuracy_points'], ' poin')} | {diff(o['ppl_pct'], '%')} |" for lab, o in (
            ("5 pasangan", BENCH["overall"]["all_pairs"]), ("4 pasangan 4-bit", BENCH["overall"]["four_bit_pairs"]))] + [""]
    alt = next((p["same_next_word_points_ref_in_qnm_runtime"] for _, p, *_ in bp
                if "same_next_word_points_ref_in_qnm_runtime" in p), None)
    if alt:
        out += ["Model asli di tabel ini berjalan di llama.cpp, sama seperti GGUF. Untuk memastikan cara ini tidak memihak GGUF, kami",
                "menghitung lagi top-1 agreement Gemma-1B 4-bit dengan model asli di runtime PokDarTIK. GGUF tetap unggul "
                f"{n(alt['gguf_minus_qnm'], 1)} poin ({n(alt['ci95'][0], 1)} sampai {n(alt['ci95'][1], 1)}).", ""]
    bf = M.get("gemma1b__QNM_16bit_bf16")
    if bf:
        out += [f"Mode bf16 dari file QNM Gemma-1B 16-bit dengan attention dr9 menghasilkan HellaSwag {n(bf['accuracy']['hellaswag'], 1)}%, perplexity "
                f"{n(bf['ppl'])}, dan top-1 agreement {n(bf['same_next_word_pct'], 1)}%. Perplexity GGUF F16 adalah {n(M['gemma1b__REF']['ppl'])}, jadi "
                f"{'QNM' if bf['ppl'] < M['gemma1b__REF']['ppl'] else 'GGUF'} lebih bagus di perplexity jika memakai mode ini. Mode ini bukan "
                "default dan lebih lambat di laptop, jadi kami tidak memakainya sebagai pasangan utama. "
                f"Dengan attention softmax, perplexity-nya {n(M['gemma1b__REF_QNM_runtime']['ppl'])}, sama dengan GGUF F16, dan "
                f"top-1 agreement-nya {n(M['gemma1b__REF_QNM_runtime']['same_next_word_pct'], 1)}%.", ""]
    return out + ["Kami menguji kualitas QNM LFM3 dengan mode default runtime-nya. Mode tercepat di uji kecepatan memakai aktivasi q8.",
                  "Perplexity mode itu sedikit lebih buruk, 26,08 dibanding 26,05 di uji 2048 token.", "",
                  "Rencana awal kami mencakup beberapa benchmark. Sebelum melihat skor apa pun, kami membatasinya menjadi HellaSwag saja",
                  "agar uji selesai dalam waktu yang wajar. Kami menghitung skor QNM LFM3, GGUF BF16, dan script kedua di laptop. Skor lain dihitung di mesin ARM. Skornya",
                  "tidak bergantung pada kecepatan mesin.", ""]


def chart_ppl(P):
    if bench_pairs(P):  # the longer test replaces the short one
        return chart_ppl_bench(P)
    P = [x for x in P if x["p"]["fold"][0] and x["p"]["fold"][1]]
    if not P:
        return None
    # PPL increase over the family's 16-bit GGUF, in percent; 0 means same as 16-bit
    qs = [(x["p"]["fold"][0] - 1) * 100 for x in P]
    gs = [(x["p"]["fold"][1] - 1) * 100 for x in P]
    rows = []
    for x, q, g in zip(P, qs, gs):
        win = ppl_winner(q, g)
        lab = [("+" if v >= 0.5 else "") + f"{n(v, 0)}%" if abs(v) >= 0.5 else "0%" for v in (g, q)]
        rows.append((x["name"], x["bars"], max(g, 0), max(q, 0), lab[0], lab[1],
                     f"{win} lebih rendah" if win else "Sama", win))
    return paired_chart(rows, "PERPLEXITY", "Perplexity " + headline("lebih rendah", rows, scoped=True), "Dibanding model asli 16-bit",
                        "Kenaikan perplexity, makin rendah makin bagus", "local_02_ppl.png")


def table_group(g):
    rows = ["| Varian | Format | File | MB | bpw | token/detik (rata-rata) | per ronde | perplexity | fold vs 16-bit |",
            "|---|---|---|---:|---:|---:|---|---:|---:|"]
    for v, r in g["variants"].items():
        s = r["speed"]
        rm = " / ".join(n(x, 1) for x in s["round_means"])
        pp = r.get("ppl", {})
        env = " " + " ".join(f"`{k}={val}`" for k, val in r["env"].items()) if r["env"] else ""
        rows.append(f"| {v}{env} | {r['format']} | `{r['file']}` | {n(r['file_mb'], 1)} | {n(r['bpw'])} | "
                    f"{n(s['mean_tok_s'])} | {rm} | {n(pp.get('ppl'))} | {n(pp.get('fold_vs_ref'))} |")
    return "\n".join(rows)


def several_sessions(g):
    if "GGUF_BF16" not in g["variants"]:
        return []
    return ["Token/detik di tabel ini adalah rata-rata dari semua sesi, dan jumlah sesi setiap varian berbeda. Untuk membandingkan",
            "kecepatan, gunakan rasio di ringkasan pasangan. Rasio itu hanya memakai blok yang memuat kedua format.", ""]


def order_text(pr):
    o = pr.get("order") or ""
    if o.startswith("ABBA"):
        return ("Urutan ABBA, yaitu ronde 1 urutan biasa, ronde 2 dan 3 dibalik, ronde 4 biasa lagi, "
                "lalu berulang, jadi tidak ada varian yang lebih sering jalan duluan.")
    return f"Urutan {o}." if o else "Urutan tidak tercatat."


def bytes_section(b):
    q = b.get("q4m_tensors") or 0
    vm = b.get("q4m_tensors_values_match_q4_0_after_nibble_reorder") or 0
    bi = b.get("q4m_tensors_byte_identical_after_nibble_reorder") or 0
    frac = b.get("q4m_blocks_identical_fraction_of_compared")
    if frac is None:
        frac = b.get("q4m_blocks_identical_overall_fraction")
    gf = b.get("gguf_file") or "n/a"
    src = ("hasil `llama-quantize --pure Q4_0` bawaan dari GGUF BF16 resmi model yang sama" if "pure" in gf
           else "file GGUF Q4_0 yang diunduh, bukan hasil kuantisasi ulang di mesin ini")
    lines = ["## Apakah blok QNM q4m sama dengan GGML Q4_0?", "",
             f"Kami membandingkan blok QNM dengan `{gf}`, {src}. Kedua format memakai 18 byte per 32 weight, yaitu skala",
             "f16 dan 16 byte kode 4-bit. QNM menyimpan elemen 2j dan 2j+1 di byte j. GGML Q4_0 menyimpan elemen j dan j+16.", ""]
    if q and vm == q:
        lines.append(f"- Formatnya identik. Tata letak blok dan perhitungannya sama, dan hanya urutan nibble yang berbeda. "
                     f"Semua {q} tensor q4m memberi nilai yang persis sama dengan dekode GGML Q4_0 setelah "
                     "urutan nibble disusun ulang.")
    else:
        lines.append(f"- Hanya {vm} dari {q} tensor q4m yang memberi nilai persis sama dengan dekode GGML Q4_0 "
                     "setelah urutan nibble disusun ulang, jadi formatnya tidak sepenuhnya sama.")
    if q and frac is not None and bi == q - (b.get("q4m_tensors_without_gguf_q4_0_counterpart") or 0) \
            and frac >= 0.9999:
        lines.append(f"- Kuantizernya juga identik. {bi} tensor sama byte demi byte setelah penyusunan ulang.")
    else:
        lines.append(f"- {n(frac * 100 if frac is not None else None, 1)}% blok 18 byte identik byte demi byte "
                     f"dengan file GGUF ({bi} tensor identik penuh). Aturan kuantisasi atau pembulatannya berbeda.")
    nc = b.get("q4m_tensors_without_gguf_q4_0_counterpart")
    if nc:
        lines.append(f"- {nc} tensor q4m tidak punya pasangan Q4_0 di file GGUF, jadi tidak dibandingkan.")
    lines.append("- Jadi, selisih kualitas LFM3 berasal dari cara membulatkan weight, dan selisih kecepatannya berasal dari runtime.")
    return lines + [""]


def readme_charts(imgs):
    """Every chart for the README, each with a heading and one line on what it measures."""
    unsure = (BENCH.get("overall") or {}).get("four_bit_pairs", {}).get("accuracy_points", {}).get("better") == "unclear"
    about = {"local_01_speed": ("Kecepatan", "Jumlah token yang ditulis model setiap detik di laptop. QNM 16-bit memakai mode int4."),
             "local_03_mirip": ("Top-1 agreement", "Seberapa sering prediksi token teratas sama dengan model asli."),
             "local_02_ppl": ("Perplexity", "Metric untuk confusion model saat memprediksi token berikutnya, dibanding model asli."),
             "local_04_hellaswag": ("Benchmark HellaSwag", "Soal memilih lanjutan cerita yang paling masuk akal."
                                    + (" Selisih rata-rata pada model 4-bit belum pasti." if unsure else "")),
             "local_05_speed_arm": ("Kecepatan di CPU ARM", "Uji ini kecil, jadi angkanya hanya gambaran kasar. QNM 16-bit memakai mode int4."),
             "local_06_cara_uji": ("Cara uji", "Kedua format menjalani uji yang sama.")}
    out = []
    for i in filter(None, imgs):
        head, line = about.get(i.stem, (None, None))
        out += ([f"### {head}", "", line, ""] if head else []) + [f"![{CAPTION.get(i.stem, i.stem)}](charts/{i.name})", ""]
    return out


def main():
    style()
    P = pairs()
    imgs = [chart_summary(P), chart_speed(P), chart_same(P), chart_ppl(P), chart_hellaswag(P),
            chart_speed_arm(pairs(ARM) if ARM else []), chart_method()]
    m, pr = DATA.get("machine") or {}, DATA.get("protocol") or {}
    pp = pr.get("ppl") or {}
    commits = ", ".join(f"`{k}` {v}" for k, v in (m.get("qnm_runtime_commits") or {}).items())
    aff_bad = [f"{gid}/{v}" for gid, g in DATA["groups"].items() for v, r in g["variants"].items()
               if not r["speed"]["affinity_ok"]]
    early = [f"{gid}/{v} ({r['speed']['early_stop_runs']} run, token {r['speed']['early_stop_tokens']})"
             for gid, g in DATA["groups"].items() for v, r in g["variants"].items()
             if r["speed"].get("early_stop_runs")]
    tmo = [f"{gid}/{v}" for gid, g in DATA["groups"].items() for v, r in g["variants"].items()
           if r["speed"].get("timeouts")]
    miss_pairs = DATA.get("missing_pairs") or []
    empty_groups = [g["label"] for g in DATA["groups"].values() if not g["variants"]]
    b = DATA.get("bytes_check_lfm3") or ARM.get("bytes_check_lfm3") or {}
    omp = DATA.get("omp_ablation") or {}
    tc = DATA.get("token_check") or {}
    n_prompts = len(pr.get("prompts") or {})
    pd, arch = DATA.get("paired"), DATA.get("ppl_arch")

    lines = ["# Benchmark QNM vs GGUF di CPU", "",
             f"Laporan ini dibuat dari file `local_*.json` di [`data/`](../data/), hasil uji {test_dates()}. Semua angkanya adalah",
             ("berasal dari satu mesin dan satu sesi." if not pd else
              "hasil pengukuran ulang. Kami mengukur kecepatan di satu laptop x86 dan " +
              (f"sebagian besar kualitas di mesin {arch}." if arch and arch != "x86_64" else "kualitas (perplexity) di laptop yang sama."))
             + " Script ada di [`scripts/local/`](../scripts/local/).", ""]
    if miss_pairs or empty_groups:
        lines += ["## Belum lengkap", ""]
        lines += [f"- Pasangan {x['label']} belum lengkap, kurang {x['missing'].strip()}."
                  for x in miss_pairs]
        lines += [f"- Kelompok {g} belum punya hasil kecepatan." for g in empty_groups]
        lines += [""]
    ab = ""
    if omp.get("unset_over_passive"):
        ab = (f" Di laptop ini, llama.cpp dengan Gemma-270M Q4_0 mencapai {n(omp['GGUF_Q4_0_omp_unset']['mean_tok_s'], 1)} "
              f"token/detik dengan setting default dan {n(omp['GGUF_Q4_0_omp_passive']['mean_tok_s'], 1)} dengan "
              f"`passive`. Setting default {n(omp['unset_over_passive'], 1)}x lebih cepat. Angka ini memakai semua blok, termasuk yang terganggu.")
    lines += [
        "## Mesin dan cara mengukur", "",
        f"- CPU {m.get('cpu', 'n/a')}, {m.get('logical_cpus', 'n/a')} CPU logis, RAM {n(m.get('mem_total_gb'), 1)} GB"
        + (", Linux di WSL2" if m.get("wsl") else "") + (f". Daya {m['power']}." if m.get("power") else "."),
        f"- Kami mengunci setiap proses dengan `taskset -c {pr.get('cores')}`, dan semua runtime memakai {pr.get('threads')} thread."
        + (" Di WSL2 `taskset` memilih CPU virtual (vCPU), jadi satu CPU per core fisik"
           " tidak terjamin." if m.get("wsl") else ""),
        *([f"- Laptop ini juga dipakai untuk bekerja selama pengukuran. Karena itu, kami mengukur QNM dan GGUF bergantian dalam "
           f"blok pendek. Urutannya {pr.get('order')}, sehingga keduanya diuji dalam kondisi yang sama. Hasil setiap "
           "pasangan adalah median rasio GGUF/QNM dari semua blok bersih.",
           f"- Sebuah blok dianggap bersih jika beban CPU dari program lain maksimal {n(pd['max_foreign_pct'], 0)}% dan "
           f"selisih beban antar run maksimal {n(pd['max_spread_points'], 0)} poin. Aturan ini hanya menilai beban, "
           f"bukan kecepatan. Kami mengulang blok yang tidak lolos. Dari {pd['all_blocks']} blok, {pd['clean_blocks']} blok bersih "
           f"dengan rata-rata beban program lain {n(pd['foreign_pct_mean'], 0)}%.",
           f"- Targetnya {pd['clean_blocks_wanted']} blok bersih per pasangan. Batas awalnya lebih ketat, yaitu beban 30% dan "
           "selisih 15 poin. Lima blok pertama tidak lolos, jadi kami melonggarkan batas itu sebelum menerima blok mana pun."]
          if pd else [f"- {pr.get('rounds')} ronde. {order_text(pr)}"]),
        f"- Kami memakai {n_prompts} prompt, dan setiap prompt menghasilkan {pr.get('n_new', 'n/a')} token baru. Temperature-nya {pr.get('temperature', 'n/a')} dan "
        f"konteksnya {pr.get('ctx', 'n/a')}. Kecepatan adalah token decode per detik dari timer runtime itu sendiri.",
        "- Timer QNM menghitung waktu memilih token (sampling), sedangkan `eval time` di llama.cpp tidak. Agar adil, kami menambahkan waktu",
        "  itu ke GGUF dari baris `sampling time` di log yang sama.",
        "- Kami mengukur ulang pasangan Gemma-1B 16-bit di sesi terpisah pada laptop yang sama. Sesi pertama belum memuat mode",
        "  softmax untuk file itu.",
        *bf16_note(P),
        f"- GGUF memakai `llama-completion` dari llama.cpp commit `{m.get('llama_cpp_commit', 'n/a')}`, build CPU "
        "`GGML_NATIVE=ON`.",
        f"- QNM memakai runtime PokDarTIK dari GitHub WiTi4Bit, commit {commits or 'n/a'}.",
        "- Kami tidak mengubah `OMP_WAIT_POLICY`, jadi setiap runtime memakai setting default-nya. Uji awal kami memakai",
        "  `passive`, dan setting itu memperlambat llama.cpp." + (ab or " Ablasinya belum diukur di run ini."),
        "- Kami juga menguji QNM LFM3 dengan setting cepat dari runtime-nya, yaitu `QNM_CHAT_ACT=q8`, `QNM_CHAT_HUGEPAGE=1`,",
        "  dan keduanya sekaligus. Kami menguji QNM Gemma 4-bit dengan attention dr9 default dan opsi softmax dari runtime-nya.",
        "  Pasangan utama memakai setting QNM yang paling cepat. Cara memilih ini menguntungkan QNM.",
        *(["- Hasil kualitas utama ada di bagian Kualitas, yaitu HellaSwag "
           f"{BENCH['questions']['hellaswag']} soal dan WikiText-2 {next(iter(BENCH['models'].values()))['wiki_tokens']} token. "
           "Kami menetapkan soal,", "  cara menilai, dan batas 95% untuk hasil pasti sebelum melihat hasilnya."] if BENCH.get("pairs") else []),
        f"- Kolom perplexity dan fold di tabel ringkasan dan tabel lengkap berasal dari uji pendek. Uji itu memakai {pp.get('windows', 4)} jendela",
        f"  `[BOS] + 512` token WikiText-2, yaitu {pp.get('scored_tokens', 2048)} token yang sama untuk semua format. Tujuannya membandingkan banyak varian.",
        *([f"- Kami menghitung perplexity uji pendek ini di mesin {arch} agar tidak mengganggu uji kecepatan. Hanya GGUF BF16 yang dihitung di laptop. Hasilnya tidak "
           "bergantung pada kecepatan mesin."] if arch and arch != "x86_64" else []),
        "- Acuan 16-bit adalah GGUF BF16 atau F16 yang dijalankan llama.cpp pada jendela yang sama. Acuan ini",
        "  tidak memengaruhi rasio QNM/GGUF, karena pembaginya sama. Pada uji awal, selisih GGUF F16 dengan model Hugging Face",
        "  BF16 tidak lebih dari 0,3%.", ""]
    if isinstance(tc, dict) and tc and "skipped" not in tc:
        R = {f: r for f, r in tc.items() if isinstance(r, dict)}
        ok = [f for f, r in R.items() if r.get("match")]
        err = [f for f, r in R.items() if not r.get("match") and (r.get("error") or r.get("llama_cpp_no_bos") is None
                                                                   or r.get("hf_no_special") is None)]
        bad = [f for f in R if f not in ok and f not in err]
        txt = "- Kami membandingkan tokenizer. Jumlah token WikiText dari tokenizer llama.cpp dan tokenizer HF"
        txt += (" sama untuk " + ", ".join(ok) + ".") if ok else "."
        if bad:
            txt += (" BERBEDA untuk " + ", ".join(f"{f} ({R[f]['llama_cpp_no_bos']} vs {R[f]['hf_no_special']})"
                                                for f in bad) + ", jadi perplexity kelompok itu mungkin tidak menilai teks"
                    " yang sama.")
        if err:
            txt += " Belum bisa dihitung untuk " + ", ".join(err) + "."
        lines.insert(len(lines) - 1, txt)
    lines += [
        "## Apa yang dibandingkan", "",
        "- Perbandingan format yang paling bersih ada pada LFM3. QNM berjalan di runtime C PokDarTIK dengan kernel AVX2,",
        "  dan GGUF berjalan di llama.cpp. Untuk Gemma, runtime PokDarTIK memakai Python (torch CPU). Karena itu, hasil Gemma",
        "  lebih banyak mencerminkan performa runtime daripada format.",
        "- dr9 adalah attention default runtime Gemma QNM. dr9 mengganti softmax dengan pembulatan digital-root, penalti",
        "  pengulangan pada skor attention, penskalaan, dan sedikit noise acak.",
        "- Untuk file QNM 16-bit, kami memakai script `chat_runtime_int16_split4_only.py`. Mode default-nya mengubah weight linear",
        "  ke int4 saat memuat model, lalu menghitung dengan int4. Mode bf16 memakai weight 16-bit tanpa perubahan. Kami mengukur",
        "  kecepatan dan perplexity kedua mode itu.",
        *new_script(),
        "- GGUF mirror memakai presisi per tensor yang sama dengan file QNM, jadi ukurannya setara. Tensor",
        "  4-bit di QNM menjadi Q4_0, dengan ukuran blok yang sama (18 byte per 32 weight). Tensor lain tetap 16-bit seperti di GGUF F16.",
        "- Kami membuat GGUF mirror dengan `llama-quantize` bawaan lewat `make_mirror_gguf.py`. File ini menjadi pasangan utama",
        "  untuk ketiga file QNM Gemma 4-bit. File GGUF sedikit lebih besar dari data tensornya karena memuat tokenizer.",
        *size_note(),
        "- GGUF Q4_0 pure (`llama-quantize --pure`, semua tensor Q4_0) dan file download ada di tabel lengkap.",
        "  Pada LFM3, ukuran file pure sudah setara dengan QNM, jadi file itu menjadi pasangan utama."]
    for x in P:
        p = x["p"]
        pref = GGUF_NAME.get(p.get("gguf_preferred"), p.get("gguf_preferred"))
        why = f"GGUF {pref} belum ada, jadi dipakai GGUF {x['gname']}. " if p.get("gguf_fallback") else ""
        size = ""
        if p.get("gguf_mirror") and p.get("mirror_tensor_bytes_ratio"):
            size = (f"Data tensor GGUF mirror {n((p['mirror_tensor_bytes_ratio'] - 1) * 100, 2)}% lebih besar "
                    "dari QNM, karena GGUF menyimpan norm dalam F32. Angka bpw pasangan ini berasal dari data tensor. "
                    "Tabel lengkap memakai ukuran file.")
        elif p.get("gguf_bigger"):
            size = f"File GGUF lebih besar ({n(p['bpw'][1], 2)} vs {n(p['bpw'][0], 2)} bpw), ini menguntungkan QNM."
        elif p.get("gguf_smaller"):
            size = (f"File GGUF lebih kecil ({n(p['bpw'][1], 2)} vs {n(p['bpw'][0], 2)} bpw). File yang lebih "
                    "kecil biasanya lebih cepat dan perplexity-nya lebih tinggi.")
        if why or size:
            lines.append(f"- {x['label']}. {why}{size}")
    lines += ["", "## Ringkasan pasangan", "",
              "| Pasangan | QNM (runtime QNM) | GGUF (runtime llama.cpp) | bpw QNM / GGUF | token/detik QNM / GGUF | GGUF/QNM | fold perplexity QNM / GGUF |",
              "|---|---|---|---|---|---:|---|"]
    for x in P:
        p = x["p"]
        lines.append(f"| {x['label']} | {p['qnm']} | {p['gguf']} | {n(p['bpw'][0])} / {n(p['bpw'][1])} | "
                     f"{n(tok_s(x)[0])} / {n(tok_s(x)[1])} | "
                     f"{n(p['speedup_gguf_over_qnm'])}x | {n(p['fold'][0])} / {n(p['fold'][1])} |")
    if not P:
        lines.append("| belum ada pasangan QNM/GGUF yang lengkap | | | | | | |")
    lines += ["", "Fold perplexity adalah perplexity dibagi perplexity acuan 16-bit. Makin kecil makin bagus. GGUF/QNM di atas "
              "1x berarti GGUF lebih cepat, dan di bawah 1x berarti QNM lebih cepat.", ""]
    for x in P:  # one QNM mode per pair, the fastest; say so when another mode writes better text
        by, sel = x["p"].get("qnm_ppl_by_mode") or {}, x["p"]["qnm"]
        best = min((k for k in by if by[k]), key=by.get, default=None)
        if best and by.get(sel) and round(by[best], 2) < round(by[sel], 2):
            lines += [f"Pada {x['label']}, kami memakai mode QNM tercepat, `{sel}` (fold {n(by[sel])}). Kualitas mode "
                      f"`{best}` lebih bagus (fold {n(by[best])}), tetapi kecepatannya hanya "
                      f"{n(DATA['groups'][x['p']['group']]['variants'][best]['speed']['mean_tok_s'], 1)} token/detik.", ""]
    lines += bench_section(P)
    if any("ratio_min" in x["p"] for x in P):
        lines += ["### Seberapa stabil hasil kecepatannya", "",
                  "| Pasangan | Median GGUF/QNM | Rentang antar blok | Jika blok yang terganggu ikut dihitung |",
                  "|---|---:|---|---:|"]
        lines += [f"| {x['label']} | {n(x['p']['speedup_gguf_over_qnm'])}x | {n(x['p']['ratio_min'])}x sampai "
                  f"{n(x['p']['ratio_max'])}x ({x['p']['blocks']} blok) | {n(x['p']['ratio_all_blocks'])}x "
                  f"({x['p']['blocks_all']} blok) |" for x in P] + [""]
        flip = [x["label"] for x in P if x["p"]["ratio_min"] < 1 < x["p"]["ratio_max"]]
        if flip:
            lines += [f"Pada {', '.join(flip)}, pemenangnya tidak sama di setiap blok. Karena itu, kesimpulan diambil dari median.", ""]
    lines += why_16bit_section() + second_x86_section() + arm_section()
    for img in imgs:
        if img:
            lines += [f"![{CAPTION.get(img.stem, img.stem)}](../charts/{img.name})", ""]
    if b.get("q4m_tensors"):
        lines += bytes_section(b)
    lines += ["## Tabel lengkap per kelompok", ""]
    for gid, g in DATA["groups"].items():
        lines += [f"### {g['label']}", "",
                  f"Acuan {g.get('reference') or 'tidak ada'}, perplexity {n(g.get('reference_ppl'))}. "
                  f"Jumlah parameter {g['n_params'] or 'n/a'}.", ""]
        lines += [table_group(g), "", *several_sessions(g)] if g["variants"] else ["Belum ada hasil kecepatan untuk kelompok ini.", ""]
        if g.get("ppl_only"):
            lines += ["Untuk file berikut, kami hanya mengukur kualitas.", "",
                      "| File GGUF | perplexity | fold vs 16-bit |", "|---|---:|---:|"]
            lines += [f"| `{r['file']}` | {n(r['ppl'])} | {n(r['fold_vs_ref'])} |" for r in g["ppl_only"].values()] + [""]
        if g.get("missing"):
            lines += ["Belum diukur (file belum lengkap atau runtime gagal) " +
                      ", ".join(f"`{v}`" for v in g["missing"]) + ".", ""]
    prov = DATA.get("provenance") or {}
    lines += ["## Catatan lain", "",
              "- Runtime QNM C menambahkan template chat default ke prompt, jadi konteksnya sedikit lebih panjang. Pada konteks di",
              "  bawah 200 token, pengaruhnya kecil dibanding perkalian matriks.",
              "- Runtime QNM C dapat berhenti di token akhir sebelum 64 token. Kami tetap menghitung kecepatan per token decode.",
              ("- Run yang berhenti sebelum 60 token decode ada di " + ", ".join(early) + "." if early
               else "- Tidak ada run yang berhenti sebelum 60 token decode."),
              "- Runtime Python QNM Gemma memakai torch CPU, yaitu mode CPU bawaan dari PokDarTIK.",
              "- Tabel lengkap memuat ukuran file dan bpw setiap varian.",
              "- Kami tidak mengulang uji Nemotron dan BitNet. Angka lamanya ada di [`STUDI_AWAL.md`](STUDI_AWAL.md).",
              ("- Semua run berjalan di core yang ditentukan." if not aff_bad
               else "- Affinity tidak sesuai pada " + ", ".join(aff_bad) + "."),
              *(["- Kena batas waktu " + ", ".join(tmo) + "."] if tmo else []),
              f"- `data/local_results.json` mencatat asal {len(prov.get('downloads', []))} file download (repo, revisi, ukuran, sha256) dan "
              f"{len(prov.get('derived', []))} file turunan.", ""]
    (REPO / "docs/LOCAL_RERUN.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")

    readme = (REPO / "README.md").read_text(encoding="utf-8")
    if START in readme and END in readme:
        block = [START, "## Hasil", "", *readme_charts(imgs), "### Angka lengkap", "",
                 f"Kami menjalankan uji ini pada {test_dates()}. Kami mengukur kecepatan di satu laptop x86 AVX2 ({m.get('cpu', 'n/a')}) pada core dan "
                 "jumlah thread yang sama. Untuk uji kualitas, kedua format menerima token yang persis sama. Detailnya ada di "
                 "[`docs/LOCAL_RERUN.md`](docs/LOCAL_RERUN.md).", "",
                 *(["Setiap sel berisi angka QNM / GGUF. Angka tebal lebih bagus. Rentang 95% setiap selisih ada di laporan lengkap.", "",
                    "| Pasangan | bpw | token/detik x86 | kecepatan di ARM | top-1 agreement | perplexity (makin kecil makin bagus) | HellaSwag benar |",
                    "|---|---|---|---|---|---|---|"] if bench_pairs(P) else
                   ["| Pasangan | bpw QNM / GGUF | token/detik QNM / GGUF | fold perplexity QNM / GGUF |", "|---|---|---|---|"])]
        Q = {x["label"]: t for x, *t in bench_pairs(P)}
        A = {x["label"]: x for x in pairs(ARM)} if ARM else {}

        def cell(d, qv, gv, unit=""):
            win = "gguf" if d["gguf_minus_qnm"] > 0 else "qnm" if d["gguf_minus_qnm"] < 0 else ""
            return " / ".join(f"**{v}{unit}**" if w == win else f"{v}{unit}" for w, v in (("qnm", qv), ("gguf", gv)))

        for x in P:
            p = x["p"]
            qt, gt = map(n, tok_s(x))
            if winner(p["speedup_gguf_over_qnm"]) == "GGUF":
                gt = f"**{gt}**"
            elif winner(p["speedup_gguf_over_qnm"]) == "QNM":
                qt = f"**{qt}**"
            row = f"| {x['label']} | {n(p['bpw'][0])} / {n(p['bpw'][1])} | {qt} / {gt} | "
            if x["label"] in Q:
                bp, bq, bg, _ = Q[x["label"]]
                same = cell(bp["same_next_word_points"], n(bq["same_next_word_pct"], 1), n(bg["same_next_word_pct"], 1), "%")
                if x["label"] in A:
                    ar = A[x["label"]]["p"]["speedup_gguf_over_qnm"]
                    row += f"**{winner(ar)} {rough(max(ar, 1 / ar))}** | " if winner(ar) else "sama | "
                else:
                    row += "n/a | "
                row += (f"{same} | {cell(bp['ppl_pct'], n(bq['ppl'], 1), n(bg['ppl'], 1))} | "
                        f"{cell(bp['accuracy_points'], n(bq['accuracy']['hellaswag'], 1), n(bg['accuracy']['hellaswag'], 1), '%')} |")
            else:
                row += ("n/a | n/a | n/a | n/a |" if Q else f"{n(p['fold'][0])} / {n(p['fold'][1])} |")
            block.append(row)
        if not P:
            block.append("| belum ada pasangan yang lengkap | | | |")
        if miss_pairs:
            block += ["", "Belum lengkap " + ", ".join(f"{x['label']} (kurang {x['missing'].strip()})"
                                                       for x in miss_pairs) + "."]
        block += ["", END]
        a, rest = readme.split(START, 1)
        _, c = rest.split(END, 1)
        (REPO / "README.md").write_text(a + "\n".join(block) + c, encoding="utf-8", newline="\n")
    print("report built:", [str(i.name) for i in imgs if i])


if __name__ == "__main__":
    main()
