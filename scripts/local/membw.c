// RAM read speed: best of 8 passes over 1 GiB. gcc -O3 -march=native -fopenmp membw.c -o membw (AVX2)
#include <immintrin.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(void){size_t n=1ul<<30;char*b=aligned_alloc(64,n);
#pragma omp parallel for
for(long i=0;i<(long)(n>>20);i++)memset(b+((size_t)i<<20),1,1<<20);
double best=0;long long s=0;for(int r=0;r<8;r++){double t=omp_get_wtime();
#pragma omp parallel for schedule(static) reduction(+:s)
for(long i=0;i<(long)(n>>20);i++){__m256i a=_mm256_setzero_si256(),c=a;const char*p=b+((size_t)i<<20);for(int k=0;k<1<<20;k+=64){a=_mm256_add_epi64(a,_mm256_load_si256((void*)(p+k)));c=_mm256_add_epi64(c,_mm256_load_si256((void*)(p+k+32)));}s+=_mm256_extract_epi64(_mm256_add_epi64(a,c),0);}
double g=n/(omp_get_wtime()-t)/1e9;if(g>best)best=g;}
printf("threads %d baca RAM %.1f GB/s (%lld)\n",omp_get_max_threads(),best,s&1);}
