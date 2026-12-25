#!/usr/bin/env python3
"""Lets score_gemma.py run the newer 16-bit script's default mode (v2_vnni-int8) on a CPU without AVX-VNNI.

That mode uses one instruction, dpbusd, that many CPUs lack; the script then dies with "Illegal instruction".
Here the runtime's own C kernel is compiled unchanged, with dpbusd replaced by AVX2 steps that give the same
integers. Good for quality only: the speed is not the speed of that mode, so it is never reported.

Usage: XDG_CACHE_HOME=/some/new/folder python int8_without_vnni.py runtime.py
       then run score_gemma.py with the same XDG_CACHE_HOME
"""
import hashlib, os, re, subprocess, sys
from pathlib import Path

SHIM = """
static inline __m256i pq_dpbusd(__m256i acc, __m256i u, __m256i s) {
    __m256i ue = _mm256_and_si256(u, _mm256_set1_epi16(0xFF)), uo = _mm256_srli_epi16(u, 8);
    __m256i se = _mm256_srai_epi16(_mm256_slli_epi16(s, 8), 8), so = _mm256_srai_epi16(s, 8);
    return _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_madd_epi16(ue, se), _mm256_madd_epi16(uo, so)));
}
#undef _mm256_dpbusd_epi32
#define _mm256_dpbusd_epi32 pq_dpbusd
"""
text = Path(sys.argv[1]).read_text(encoding="utf-8")
src = re.search(r'_SPLIT4_C_SOURCE = r?"""(.*?)"""', text, re.S)
ns = {}
exec(text[src.start():src.end()], ns)  # the C source exactly as Python sees it, so the hash matches
code = ns["_SPLIT4_C_SOURCE"]
out = Path(os.environ["XDG_CACHE_HOME"]) / "qnm_cpu_kernels"
out.mkdir(parents=True, exist_ok=True)
h = hashlib.sha256(code.encode("utf-8")).hexdigest()[:12]
head = code.rindex("#include")
head = code.index("\n", head) + 1
c = out / f"emulated_{h}.c"
c.write_text(code[:head] + SHIM + code[head:], encoding="utf-8")
subprocess.run(["gcc", "-O3", "-mavx2", "-mfma", "-fopenmp", "-shared", "-fPIC", str(c), "-o",
                str(out / f"split4_avx2_{h}.so")], check=True)
print("ok", h)
