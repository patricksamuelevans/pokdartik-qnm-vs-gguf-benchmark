#!/usr/bin/env bash
# One-time setup on Linux or WSL2, x86-64 with AVX2. Safe to re-run.
#   * llama.cpp at commit 40bf364, CPU build, with the measurement-only
#     exact-window patch for llama-perplexity
#   * PokDarTIK (WiTi4Bit) runtimes from GitHub at the commits used for the published
#     results (PQ_LATEST_RUNTIMES=1 takes the newest commits instead)
#   * QNM LFM3 C runtime, chat binary and the PPL-hook binary
#   * Python venv with CPU torch and transformers for the Gemma QNM runtimes
#   * WikiText-2 sample (checked by size and SHA-256)
# Needs: git, curl, cmake, gcc, python3 with venv. Root dir: $PQ_ROOT (default ~/pqbench).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
R="${PQ_ROOT:-$HOME/pqbench}"
LLAMA_COMMIT=40bf364
mkdir -p "$R"/src "$R"/bin "$R"/models "$R"/results "$R"/data

# Speed needs AVX2 (the QNM C runtime has no other fast kernel). Quality (PPL) does not
# depend on speed, so PQ_PPL_ONLY=1 allows other CPUs.
if ! grep -q avx2 /proc/cpuinfo; then
  [ "${PQ_PPL_ONLY:-0}" = 1 ] || { echo "CPU tanpa AVX2: runtime QNM C hanya punya kernel cepat AVX2. Untuk uji kualitas saja pakai PQ_PPL_ONLY=1" >&2; exit 1; }
  echo "CPU tanpa AVX2, setup untuk uji kualitas (PPL) saja"
fi

echo "== llama.cpp $LLAMA_COMMIT"
L="$R/src/llama.cpp"
TOOLS="llama-completion llama-perplexity llama-quantize llama-tokenize"
have_tools() { for b in $TOOLS; do [ -x "$L/build/bin/$b" ] || return 1; done; }
if [ -x "$L/build/bin/llama-perplexity" ] && ! have_tools; then
  # source and patch are already there: only build the missing tools
  # shellcheck disable=SC2086
  cmake --build "$L/build" -j "$(nproc)" --target $TOOLS > "$R/build.log" 2>&1 \
    || { echo "build gagal, lihat $R/build.log" >&2; exit 1; }
fi
if ! have_tools; then
  rm -rf "$L" && mkdir -p "$L"
  curl -fsSL "https://github.com/ggml-org/llama.cpp/archive/$LLAMA_COMMIT.tar.gz" | tar xz -C "$L" --strip-components=1
  LLAMA_CPP_DIR="$L" python3 "$REPO/scripts/native/patch_llama_exact_window.py"
  cmake -S "$L" -B "$L/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CUDA=OFF \
        -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DBUILD_SHARED_LIBS=OFF > "$R/cmake.log" 2>&1 \
    || { echo "cmake gagal, lihat $R/cmake.log" >&2; exit 1; }
  # shellcheck disable=SC2086
  cmake --build "$L/build" -j "$(nproc)" --target $TOOLS \
        > "$R/build.log" 2>&1 || { echo "build gagal, lihat $R/build.log" >&2; exit 1; }
fi
for b in $TOOLS; do [ -x "$L/build/bin/$b" ] && echo "$b ok"; done

echo "== runtime PokDarTIK"
for rc in runtime_chat@7439e33153815888d0a2c90f772539e4deca8081 \
          runtime-gemma-3-1b-it-qnm-16bit@07d707d1468dbeb8cf1b5a5a8fd0afaf4944df8c \
          runtime-LiquidAI-LFM3-1.7B-qnm@282498a2a1b0deb9e88a21e8a38576e9dd6cd945; do
  r="${rc%@*}"
  if [ ! -d "$R/src/$r/.git" ]; then
    git clone -q "https://github.com/WiTi4Bit/$r" "$R/src/$r"
    [ "${PQ_LATEST_RUNTIMES:-0}" = 1 ] || git -C "$R/src/$r" checkout -q "${rc#*@}"
  fi
  echo "$r $(git -C "$R/src/$r" rev-parse --short HEAD)"
done

echo "== QNM LFM3 C runtime"
B="$R/bin/qnm_lfm3"; S="$R/src/runtime-LiquidAI-LFM3-1.7B-qnm"
mkdir -p "$B"
cp "$S/qnm_runtime.c" "$S/qnm_runtime.h" "$S/qnm_chat.c" "$B/"
python3 "$REPO/scripts/native/patch_qnm_ppl.py" "$B/qnm_chat.c" lfm3 "$B/qnm_chat_ppl.c"
# Author build line is "gcc -O3 -std=c11 -D_GNU_SOURCE -msse2 -pthread"; -march=native adds
# AVX2/FMA for the whole file. Same source, no math change.
CF="-O3 -march=native -std=c11 -D_GNU_SOURCE -pthread"
gcc $CF -o "$B/qnm_chat_LFM3" "$B/qnm_chat.c" "$B/qnm_runtime.c" -lm
gcc $CF -o "$B/qnm_chat_LFM3_ppl" "$B/qnm_chat_ppl.c" "$B/qnm_runtime.c" -lm

echo "== penilai soal benchmark (scripts/local/bench)"
BE="$REPO/scripts/local/bench"
python3 "$BE/patch_qnm_score.py" "$B" "$R/bin/qnm_score"
cp "$B/qnm_runtime.c" "$B/qnm_runtime.h" "$R/bin/qnm_score/"   # runtime math, unchanged
gcc $CF -o "$R/bin/qnm_score/qnm_score" "$R/bin/qnm_score/qnm_chat_score.c" "$R/bin/qnm_score/qnm_runtime.c" -lm
g++ -O2 -std=c++17 -I"$L/include" -I"$L/ggml/include" "$BE/score_gguf.cpp" -o "$R/bin/score_gguf" "$L/build/src/libllama.a" \
  "$L/build/ggml/src/libggml.a" "$L/build/ggml/src/libggml-cpu.a" "$L/build/ggml/src/libggml-base.a" -fopenmp -lpthread -ldl -lm

echo "== Python venv"
if [ ! -x "$R/.venv/bin/python" ] || ! "$R/.venv/bin/python" -c "import torch, transformers, matplotlib, yaml, pyarrow" 2>/dev/null; then
  python3 -m venv "$R/.venv"
  "$R/.venv/bin/pip" install -q --upgrade pip
  "$R/.venv/bin/pip" install -q "torch==2.16.0" --index-url https://download.pytorch.org/whl/cpu
  "$R/.venv/bin/pip" install -q "transformers==5.5.0" "tokenizers==0.22.2" "safetensors==0.8.0" "numpy==2.5.5" \
    "sentencepiece==0.2.3" "matplotlib==3.11.2" "pyyaml==6.0.5" pyarrow
fi
"$R/.venv/bin/python" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"

echo "== font grafik (Inter, JetBrains Mono, opsional)"
mkdir -p "$R/fonts"
for fv in inter-500=5.3.2 inter-700=5.3.2 jetbrains-mono-500=5.3.1; do
  f="${fv%=*}"
  [ -s "$R/fonts/$f.ttf" ] || curl -fsSL -o "$R/fonts/$f.ttf" \
    "https://cdn.jsdelivr.net/fontsource/fonts/${f%-*}@${fv#*=}/latin-${f##*-}-normal.ttf" \
    || { rm -f "$R/fonts/$f.ttf"; echo "font $f gagal diunduh, grafik memakai DejaVu"; }
done

echo "== WikiText-2 sample"
[ -s "$R/data/wikitext2_test_sample.txt" ] || python3 "$REPO/scripts/fetch_wikitext2_sample.py" --output "$R/data/wikitext2_test_sample.txt"
echo SETUP_OK
