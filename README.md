# Benchmark QNM vs GGUF di CPU

QNM adalah format file model AI buatan PokDarTIK (WiTi4Bit). GGUF adalah format file model AI yang digunakan
`llama.cpp`. Kami membandingkan keduanya di CPU dengan ukuran weight yang sama.

**GGUF selalu lebih cepat daripada PokDarTIK QNM di semua model 4-bit, dan top-1 agreement-nya selalu lebih tinggi.
Pada Gemma-1B 16-bit, QNM lebih cepat di laptop, tetapi kualitas GGUF lebih bagus.**

Arti setiap istilah ada di [daftar istilah](docs/GLOSSARY.md).

<!-- LOCAL_RERUN:START -->
## Hasil

![Siapa yang lebih bagus di setiap uji; kecepatan QNM 16-bit memakai mode int4](charts/local_00_ringkasan.png)

### Kecepatan

Jumlah token yang ditulis model setiap detik di laptop. QNM 16-bit memakai mode int4.

![Kecepatan di laptop; QNM 16-bit memakai mode int4](charts/local_01_speed.png)

### Top-1 agreement

Seberapa sering prediksi token teratas sama dengan model asli.

![Top-1 agreement dengan model asli](charts/local_03_mirip.png)

### Perplexity

Metric untuk confusion model saat memprediksi token berikutnya, dibanding model asli.

![Kenaikan perplexity dari model asli](charts/local_02_ppl.png)

### Benchmark HellaSwag

Soal memilih lanjutan cerita yang paling masuk akal. Selisih rata-rata pada model 4-bit belum pasti.

![Hasil benchmark HellaSwag](charts/local_04_hellaswag.png)

### Kecepatan di CPU ARM

Uji ini kecil, jadi angkanya hanya gambaran kasar. QNM 16-bit memakai mode int4.

![Kecepatan di CPU ARM; QNM 16-bit memakai mode int4](charts/local_05_speed_arm.png)

### Cara uji

Kedua format menjalani uji yang sama.

![Cara uji](charts/local_06_cara_uji.png)

### Angka lengkap

Kami menjalankan uji ini pada 2026-12-23. Kami mengukur kecepatan di satu laptop x86 AVX2 (AMD Ryzen 5 5600H with Radeon Graphics) pada core dan jumlah thread yang sama. Untuk uji kualitas, kedua format menerima token yang persis sama. Detailnya ada di [`docs/LOCAL_RERUN.md`](docs/LOCAL_RERUN.md).

Setiap sel berisi angka QNM / GGUF. Angka tebal lebih bagus. Rentang 95% setiap selisih ada di laporan lengkap.

| Pasangan | bpw | token/detik x86 | kecepatan di ARM | top-1 agreement | perplexity (makin kecil makin bagus) | HellaSwag benar |
|---|---|---|---|---|---|---|
| LFM3-1.7B 4-bit | 4,59 / 4,54 | 21,18 / **29,37** | **GGUF 7x** | 77,8% / **80,8%** | 29,0 / **27,4** | 59,4% / **60,0%** |
| Gemma-270M 4-bit | 5,77 / 5,77 | 37,02 / **109,06** | **GGUF 4x** | 62,8% / **68,3%** | 143,0 / **120,6** | 35,6% / **36,8%** |
| Gemma-270M 4-bit-2m | 8,80 / 8,81 | 34,46 / **72,08** | **GGUF 4x** | 75,4% / **79,6%** | 109,5 / **108,0** | 37,6% / **39,0%** |
| Gemma-1B 4-bit | 4,68 / 4,68 | 15,49 / **41,75** | **GGUF 5x** | 73,0% / **78,0%** | 60,4 / **58,8** | 56,2% / 56,2% |
| Gemma-1B file 16-bit | 16,02 / 16,05 | **15,77** / 15,06 | **GGUF 1,7x** | 70,5% / **99,6%** | 60,4 / **49,9** | 55,8% / **60,2%** |

<!-- LOCAL_RERUN:END -->

## Yang perlu diketahui

- **Runtime ikut berpengaruh.** Runtime QNM untuk Gemma memakai Python, dan runtime QNM untuk LFM3 belum dioptimalkan
  untuk ARM. Jadi, selisih kecepatan tidak hanya berasal dari format.
- **Runtime tidak kami ubah.** Untuk uji kualitas, kami hanya menambahkan kode pencatat skor.
- **GGUF Gemma 4-bit kami buat sendiri** agar presisi setiap tensornya sama dengan file QNM.
- **Pada Gemma-1B 16-bit, QNM lebih cepat di laptop.** QNM 1,06x lebih cepat dari GGUF, dan unggul di 7 dari 12 blok uji.
  Mode tercepat QNM menghitung dengan int4, jadi kualitasnya turun. Jika QNM menghitung dengan bf16, kualitasnya hampir
  sama dengan GGUF, tetapi GGUF sekitar 1,5x lebih cepat.
- **Pemenang kecepatan Gemma-1B 16-bit bergantung pada mesin.** GGUF 16-bit terutama dibatasi oleh
  kecepatan baca RAM, sedangkan QNM dibatasi oleh CPU. Di laptop, GGUF lebih cepat dengan 1 atau 2 thread, dan QNM lebih cepat dengan 4 thread. Saat
  laptop lebih sibuk, GGUF BF16 juga lebih cepat.
- **Ada dua file GGUF 16-bit**, yaitu BF16 dan F16, dengan weight yang sama. Di setiap mesin, kami memakai file yang lebih cepat.
  Di mesin ARM, F16 lebih cepat dari QNM, tetapi BF16 lebih lambat.
- **QNM 16-bit memiliki mode yang lebih bagus, tetapi lebih lambat.** Mode bf16 dengan attention dr9 mencatat
  perplexity 49,1, lebih bagus dari GGUF (49,9), dan top-1 agreement 91,9%. Mode avx2 di script kedua mencatat
  perplexity 49,9 dan top-1 agreement 99,9%, setara dengan GGUF. Tabel di atas memakai mode tercepat.
- **QNM LFM3 memakai mode default untuk uji kualitas**, karena mode itu sedikit lebih bagus daripada mode tercepatnya.
- **Ada satu mode yang belum kami uji kecepatannya.** Script kedua PokDarTIK untuk file 16-bit secara default membutuhkan
  CPU dengan AVX-VNNI. Kecepatannya mungkin lebih tinggi. Perplexity-nya 51,0, dan GGUF tetap lebih bagus.
- **Sebagian selisih belum pasti**, yaitu HellaSwag pada model 4-bit dan perplexity pada dua model.
- **Uji kecepatan sudah kami ulang** di komputer x86 kedua (Intel i3-8100T). Pemenangnya sama pada
  semua model, termasuk QNM pada Gemma-1B 16-bit.

Penjelasan lengkap ada di [laporan](docs/LOCAL_RERUN.md).

## Cara mengulang benchmark ini

Siapkan Linux atau WSL2, Python 3.12 ke atas, dan sekitar 30 GB ruang disk. Runtime QNM membuat cache sekitar
4,5 GB di folder model.

```bash
bash scripts/local/setup.sh
PQ_BUSY=1 PQ_CORES=0,2,4,6 PQ_THREADS=4 bash scripts/local/run_all.sh
```

Langkah lengkapnya, termasuk uji soal, ada di [`scripts/local/README.md`](scripts/local/README.md).

## Isi repo

| Lokasi | Isi |
|---|---|
| [`docs/LOCAL_RERUN.md`](docs/LOCAL_RERUN.md) | laporan lengkap dan cara kami menguji |
| [`docs/STUDI_AWAL.md`](docs/STUDI_AWAL.md) | uji awal Nemotron dan BitNet |
| [`data/`](data/) | semua hasil dalam JSON |
| [`charts/`](charts/) | grafik |
| [`scripts/local/`](scripts/local/) | semua script, dari download model sampai laporan |
