#!/usr/bin/env bash
# End-to-end local rerun, QNM (PokDarTIK runtimes) vs GGUF (llama.cpp), on one CPU.
# Every step resumes: re-running skips finished downloads, files, and result groups.
#
#   bash scripts/local/setup.sh      # once
#   bash scripts/local/run_all.sh    # downloads, checks, speed, PPL, report
#
# On WSL2 keep the terminal window open until RUN_ALL_DONE: WSL stops the Linux
# VM (and every background job in it) once no Windows terminal is attached.
#
# Env knobs: PQ_ROOT (default ~/pqbench), PQ_CORES (default first logical CPU of
# each core id, 6 cores; vCPUs on WSL2), PQ_THREADS, PQ_ROUNDS (default 4, ABBA),
# HF_TOKEN_FILE, PQ_IDLE_LOAD (max Linux loadavg, default 1.0),
# PQ_IDLE_HOST_PCT (max Windows host CPU % on WSL, default 15), PQ_NO_DOWNLOAD=1
# (skip step 1 entirely, e.g. on a metered connection; missing files are skipped),
# PQ_BUSY=1 (paired speed blocks for a computer in use, see paired_session.py),
# PQ_PPL_ONLY=1 (quality only, also works on CPUs without AVX2).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PQ_ROOT="${PQ_ROOT:-$HOME/pqbench}"
R="$PQ_ROOT"; L="$R/src/llama.cpp/build/bin"; PY="$R/.venv/bin/python"
HERE="$REPO/scripts/local"
M="$R/models"
[ -x "$L/llama-completion" ] && [ -x "$L/llama-quantize" ] && [ -x "$PY" ] \
  || { echo "Jalankan dulu: bash scripts/local/setup.sh" >&2; exit 1; }
mkdir -p "$R/results"
warn() { echo "PERINGATAN: $*"; }

# Default pinning: first logical CPU of each core id, up to 6 cores.
if [ -z "${PQ_CORES:-}" ]; then
  PQ_CORES=$(lscpu -p=CPU,CORE | grep -v '^#' | sort -t, -k2,2n -k1,1n | awk -F, '$2!="" && !s[$2]++{print $1}' | head -n 6 | paste -sd,)
  # lscpu without core ids (some VMs): fall back to the first logical CPUs
  [ "$(echo "$PQ_CORES" | tr ',' '\n' | grep -c .)" -ge 2 ] || PQ_CORES=$(seq 0 $(( $(nproc) < 6 ? $(nproc) - 1 : 5 )) | paste -sd,)
fi
export PQ_CORES PQ_THREADS="${PQ_THREADS:-$(echo "$PQ_CORES" | tr ',' '\n' | grep -c .)}"
export PQ_ROUNDS="${PQ_ROUNDS:-4}"
echo "cores=$PQ_CORES threads=$PQ_THREADS rounds=$PQ_ROUNDS root=$R"

# Hugging Face token for the gated WiTi4Bit repos (accept each repo's terms first,
# then `hf auth login`). Looks in $HF_HOME, ~/.cache/huggingface and, on WSL, in
# the Windows user's ~/.cache/huggingface. HF_TOKEN in the env also works.
if [ -z "${HF_TOKEN_FILE:-}" ] && [ -z "${HF_TOKEN:-}" ]; then
  cands=("${HF_HOME:-$HOME/.cache/huggingface}/token" "$HOME/.cache/huggingface/token")
  if command -v wslpath >/dev/null && command -v cmd.exe >/dev/null; then
    wp="$(cd / && cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')" || wp=""
    [ -n "$wp" ] && cands+=("$(wslpath "$wp" 2>/dev/null)/.cache/huggingface/token")
  fi
  for f in "${cands[@]}"; do
    if [ -s "$f" ]; then export HF_TOKEN_FILE="$f"; break; fi
  done
fi
if [ -n "${HF_TOKEN_FILE:-}${HF_TOKEN:-}" ]; then echo "HF token: ditemukan"; else echo "HF token: tidak ada (repo gated akan gagal)"; fi

if [ "${PQ_NO_DOWNLOAD:-0}" = 1 ]; then
  echo "== 1/7 unduh model dilewati (PQ_NO_DOWNLOAD=1), pakai file yang sudah ada"
else
  echo "== 1/7 unduh model (resume, sha256 dicek)"
  python3 "$HERE/download_models.py" \
    || warn "sebagian unduhan gagal. Lanjut dengan file yang ada; jalankan ulang skrip ini untuk melanjutkan unduhan."
fi

echo "== 2/7 GGUF Q4_0 turunan dari 16-bit (pure, dan mirror presisi per tensor QNM Gemma)"
# quant_pure SRC DST: stock llama-quantize, every tensor Q4_0; temp name first so an
# interrupted run never leaves a half file behind. Never aborts the run.
quant_pure() {
  local src="$1" dst="$2" log
  log="$R/results/quantize_$(basename "$dst" .gguf).log"
  if [ -s "$dst" ]; then ls -l "$dst"; return 0; fi
  if [ ! -s "$src" ]; then echo "dilewati, $(basename "$src") belum ada"; return 0; fi
  if "$L/llama-quantize" --pure "$src" "$dst.tmp" Q4_0 > "$log" 2>&1; then
    mv "$dst.tmp" "$dst"; ls -l "$dst"
  else
    rm -f "$dst.tmp"; warn "llama-quantize gagal untuk $(basename "$dst"), lihat ${log#"$R"/}"
  fi
}
quant_pure "$M/LFM3-1.7B-gguf/LFM3-1.7B-BF16.gguf" "$M/LFM3-1.7B-gguf/LFM3-1.7B-Q4_0-pure-matched.gguf"
quant_pure "$M/gemma-3-270m-it-gguf/gemma-3-270m-it-F16.gguf" "$M/gemma-3-270m-it-gguf/gemma-3-270m-it-Q4_0-pure.gguf"
quant_pure "$M/gemma-3-1b-it-gguf/gemma-3-1b-it-f16.gguf" "$M/gemma-3-1b-it-gguf/gemma-3-1b-it-Q4_0-pure.gguf"
# The original LFM3 file is BF16. The same weights widened to F32 (lossless) are the reference in bench/.
LFM="$M/LFM3-1.7B-gguf"
if [ -s "$LFM/LFM3-1.7B-BF16.gguf" ] && [ ! -s "$LFM/LFM3-1.7B-F32.gguf" ]; then
  if "$L/llama-quantize" "$LFM/LFM3-1.7B-BF16.gguf" "$LFM/f32.tmp" F32 > "$R/results/quantize_LFM3-1.7B-F32.log" 2>&1; then
    mv "$LFM/f32.tmp" "$LFM/LFM3-1.7B-F32.gguf"
  else rm -f "$LFM/f32.tmp"; warn "LFM3 F32 gagal dibuat"; fi
fi
# mirror QNM_DIR SRC DST: Q4_0 exactly where the QNM file is 4-bit, the rest as in the
# 16-bit GGUF (make_mirror_gguf.py writes DST.tmp, checks every tensor type, then renames).
mirror() {
  local qdir="$1" src="$2" dst="$3" log
  log="$R/results/quantize_$(basename "$dst" .gguf).log"
  if [ -s "$dst" ] && [ -s "$dst.json" ]; then ls -l "$dst"; return 0; fi
  if [ ! -s "$src" ]; then echo "dilewati, $(basename "$src") belum ada"; return 0; fi
  if [ ! -s "$qdir/model.safetensors" ]; then echo "dilewati, $(basename "$qdir") belum lengkap"; return 0; fi
  if "$PY" "$HERE/make_mirror_gguf.py" "$qdir" "$src" "$dst" > "$log" 2>&1; then
    ls -l "$dst"
  else
    rm -f "$dst.tmp"; warn "GGUF mirror gagal untuk $(basename "$dst"), lihat ${log#"$R"/}"
  fi
}
G270="$M/gemma-3-270m-it-gguf"; G1B="$M/gemma-3-1b-it-gguf"
mirror "$M/gemma-3-270m-it-qnm-4bit" "$G270/gemma-3-270m-it-F16.gguf" "$G270/gemma-3-270m-it-Q4_0-mirror-qnm4bit.gguf"
mirror "$M/gemma-3-270m-it-qnm-4bit-2m" "$G270/gemma-3-270m-it-F16.gguf" "$G270/gemma-3-270m-it-Q4_0-mirror-qnm4bit2m.gguf"
mirror "$M/gemma-3-1b-it-qnm-4bit" "$G1B/gemma-3-1b-it-f16.gguf" "$G1B/gemma-3-1b-it-Q4_0-mirror-qnm4bit.gguf"

echo "== 3/7 cek byte QNM q4m vs GGML Q4_0"
MATCHED="$M/LFM3-1.7B-gguf/LFM3-1.7B-Q4_0-pure-matched.gguf"
if [ -s "$MATCHED" ] && [ -s "$M/LFM3-1.7B-qnm/model.qnm" ]; then
  "$PY" "$HERE/qnm_vs_q4_0_bytes.py" "$M/LFM3-1.7B-qnm/model.qnm" "$MATCHED" \
    "$R/results/qnm_vs_q4_0_bytes_lfm3.json" || warn "cek byte gagal, lanjut"
else
  echo "dilewati, file QNM LFM3 atau Q4_0 setara ukuran belum ada"
fi

if [ "${PQ_PPL_ONLY:-0}" = 1 ]; then
  echo "== hanya uji kualitas (PQ_PPL_ONLY=1), kecepatan dan laporan dilewati"
  python3 "$HERE/ppl_session.py"
  echo PPL_ONLY_DONE
  exit 0
fi

if [ "${PQ_BUSY:-0}" = 1 ]; then
  echo "== 4-6/7 kecepatan berpasangan di komputer yang sedang dipakai (blok yang terganggu diulang)"
  python3 "$HERE/paired_session.py"
else
export PQ_SESSION="${PQ_SESSION:-speed_local}"
echo "== 4/7 tunggu mesin tenang"
# Linux loadavg does not see Windows programs on WSL, so check the host CPU too.
host_pct() {
  command -v powershell.exe >/dev/null || { echo 0; return; }
  (cd / && powershell.exe -NoProfile -c '(Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average' 2>/dev/null \
    | tr -d '\r' | grep -Eo '^[0-9]+' || echo 0)
}
idle=0
for _ in $(seq 1 60); do
  la=$(cut -d' ' -f1 /proc/loadavg); hp=$(host_pct)
  if awk -v l="$la" -v m="${PQ_IDLE_LOAD:-1.0}" 'BEGIN{exit !(l < m)}' && [ "$hp" -le "${PQ_IDLE_HOST_PCT:-15}" ]; then
    idle=1; break
  fi
  echo "loadavg $la, CPU host ${hp}%, tunggu..."; sleep 30
done
[ "$idle" = 1 ] || { echo "Mesin masih sibuk setelah 30 menit, uji kecepatan dibatalkan. Kalau komputer ini sedang dipakai, jalankan dengan PQ_BUSY=1." >&2; exit 1; }
if command -v powershell.exe >/dev/null; then
  PQ_POWER_NOTE="$(cd / && powershell.exe -NoProfile -c '$b=Get-CimInstance Win32_Battery; if($b){"BatteryStatus="+$b.BatteryStatus+" (2=AC)"}; (powercfg /getactivescheme) -replace ".*\(|\).*",""' 2>/dev/null | tr -d '\r' | paste -sd' ')" || true
  export PQ_POWER_NOTE
fi
echo "power: ${PQ_POWER_NOTE:-n/a}"

echo "== 5/7 kecepatan ($PQ_ROUNDS ronde ABBA, core dipatok)"
PQ_RESUME=1 python3 "$HERE/speed_session.py"

echo "== 6/7 ablasi OMP_WAIT_POLICY (llama.cpp, Gemma-270M Q4_0, passive vs bawaan)"
PQ_SESSION=omp_ablation PQ_ROUNDS=2 PQ_RESUME=1 python3 "$HERE/speed_session.py" omp_ablation \
  || warn "ablasi OMP gagal, lanjut"
fi

echo "== 7/7 PPL WikiText-2 native (4 jendela [BOS]+512)"
python3 "$HERE/ppl_session.py"

echo "== ringkasan dan laporan"
"$PY" "$HERE/summarize_local.py"
"$PY" "$HERE/build_report.py"
echo RUN_ALL_DONE
