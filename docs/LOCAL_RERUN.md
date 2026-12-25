# Benchmark QNM vs GGUF di CPU

Laporan ini dibuat dari file `local_*.json` di [`data/`](../data/), hasil uji 2026-12-23. Semua angkanya adalah
hasil pengukuran ulang. Kami mengukur kecepatan di satu laptop x86 dan sebagian besar kualitas di mesin aarch64. Script ada di [`scripts/local/`](../scripts/local/).

## Mesin dan cara mengukur

- CPU AMD Ryzen 5 5600H with Radeon Graphics, 12 CPU logis, RAM 11,4 GB, Linux di WSL2.
- Kami mengunci setiap proses dengan `taskset -c 0,2,4,6`, dan semua runtime memakai 4 thread. Di WSL2 `taskset` memilih CPU virtual (vCPU), jadi satu CPU per core fisik tidak terjamin.
- Laptop ini juga dipakai untuk bekerja selama pengukuran. Karena itu, kami mengukur QNM dan GGUF bergantian dalam blok pendek. Urutannya bolak-balik di dalam setiap blok (A B C C B A), sehingga keduanya diuji dalam kondisi yang sama. Hasil setiap pasangan adalah median rasio GGUF/QNM dari semua blok bersih.
- Sebuah blok dianggap bersih jika beban CPU dari program lain maksimal 40% dan selisih beban antar run maksimal 20 poin. Aturan ini hanya menilai beban, bukan kecepatan. Kami mengulang blok yang tidak lolos. Dari 78 blok, 42 blok bersih dengan rata-rata beban program lain 20%.
- Targetnya 6 blok bersih per pasangan. Batas awalnya lebih ketat, yaitu beban 30% dan selisih 15 poin. Lima blok pertama tidak lolos, jadi kami melonggarkan batas itu sebelum menerima blok mana pun.
- Kami memakai 3 prompt, dan setiap prompt menghasilkan 64 token baru. Temperature-nya 0 dan konteksnya 512. Kecepatan adalah token decode per detik dari timer runtime itu sendiri.
- Timer QNM menghitung waktu memilih token (sampling), sedangkan `eval time` di llama.cpp tidak. Agar adil, kami menambahkan waktu
  itu ke GGUF dari baris `sampling time` di log yang sama.
- Kami mengukur ulang pasangan Gemma-1B 16-bit di sesi terpisah pada laptop yang sama. Sesi pertama belum memuat mode
  softmax untuk file itu.
- GGUF Gemma-1B 16-bit tersedia dalam F16 (ggml-org) dan BF16 (unsloth). Bobotnya sama, tetapi `llama.cpp` menghitungnya
  dengan cara yang berbeda. File yang lebih cepat di setiap mesin mewakili GGUF, sama seperti QNM yang memakai mode
  tercepatnya. Untuk laptop, kami menetapkan aturan ini sebelum mengukur BF16.
- Kami mengukur pasangan ini beberapa kali. Di sesi pertama, QNM lebih cepat dari F16. Di sesi kedua, BF16 lebih cepat dari QNM.
  Hasil itu berbeda dengan komputer x86 kedua. Jadi, kami mengulangnya di kedua mesin, dan QNM lebih cepat. Sebelum sesi terakhir,
  kami menetapkan bahwa semua blok BF16 digabung, apa pun hasilnya.
- Dari gabungan 12 blok bersih, kecepatan BF16 0,94x dan F16 0,89x dibanding QNM. QNM lebih cepat dari BF16 di 7 dari 12 blok. Penyebabnya ada di bagian
  [Mengapa hasil Gemma-1B 16-bit berubah-ubah](#mengapa-hasil-gemma-1b-16-bit-berubah-ubah).
- GGUF memakai `llama-completion` dari llama.cpp commit `40bf364`, build CPU `GGML_NATIVE=ON`.
- QNM memakai runtime PokDarTIK dari GitHub WiTi4Bit, commit `runtime_chat` 7439e33, `runtime-gemma-3-1b-it-qnm-16bit` 07d707d, `runtime-LiquidAI-LFM3-1.7B-qnm` 282498a.
- Kami tidak mengubah `OMP_WAIT_POLICY`, jadi setiap runtime memakai setting default-nya. Uji awal kami memakai
  `passive`, dan setting itu memperlambat llama.cpp. Di laptop ini, llama.cpp dengan Gemma-270M Q4_0 mencapai 85,2 token/detik dengan setting default dan 27,4 dengan `passive`. Setting default 3,1x lebih cepat. Angka ini memakai semua blok, termasuk yang terganggu.
- Kami juga menguji QNM LFM3 dengan setting cepat dari runtime-nya, yaitu `QNM_CHAT_ACT=q8`, `QNM_CHAT_HUGEPAGE=1`,
  dan keduanya sekaligus. Kami menguji QNM Gemma 4-bit dengan attention dr9 default dan opsi softmax dari runtime-nya.
  Pasangan utama memakai setting QNM yang paling cepat. Cara memilih ini menguntungkan QNM.
- Hasil kualitas utama ada di bagian Kualitas, yaitu HellaSwag 500 soal dan WikiText-2 8192 token. Kami menetapkan soal,
  cara menilai, dan batas 95% untuk hasil pasti sebelum melihat hasilnya.
- Kolom perplexity dan fold di tabel ringkasan dan tabel lengkap berasal dari uji pendek. Uji itu memakai 4 jendela
  `[BOS] + 512` token WikiText-2, yaitu 2048 token yang sama untuk semua format. Tujuannya membandingkan banyak varian.
- Kami menghitung perplexity uji pendek ini di mesin aarch64 agar tidak mengganggu uji kecepatan. Hanya GGUF BF16 yang dihitung di laptop. Hasilnya tidak bergantung pada kecepatan mesin.
- Acuan 16-bit adalah GGUF BF16 atau F16 yang dijalankan llama.cpp pada jendela yang sama. Acuan ini
  tidak memengaruhi rasio QNM/GGUF, karena pembaginya sama. Pada uji awal, selisih GGUF F16 dengan model Hugging Face
  BF16 tidak lebih dari 0,3%.
- Kami membandingkan tokenizer. Jumlah token WikiText dari tokenizer llama.cpp dan tokenizer HF sama untuk gemma270m, gemma1b, lfm3.

## Apa yang dibandingkan

- Perbandingan format yang paling bersih ada pada LFM3. QNM berjalan di runtime C PokDarTIK dengan kernel AVX2,
  dan GGUF berjalan di llama.cpp. Untuk Gemma, runtime PokDarTIK memakai Python (torch CPU). Karena itu, hasil Gemma
  lebih banyak mencerminkan performa runtime daripada format.
- dr9 adalah attention default runtime Gemma QNM. dr9 mengganti softmax dengan pembulatan digital-root, penalti
  pengulangan pada skor attention, penskalaan, dan sedikit noise acak.
- Untuk file QNM 16-bit, kami memakai script `chat_runtime_int16_split4_only.py`. Mode default-nya mengubah weight linear
  ke int4 saat memuat model, lalu menghitung dengan int4. Mode bf16 memakai weight 16-bit tanpa perubahan. Kami mengukur
  kecepatan dan perplexity kedua mode itu.
- Repo itu juga berisi script kedua dengan kernel C sendiri, `chat_runtime_int16_split4.py`. Mode default-nya, `vnni-int8`,
  membutuhkan CPU dengan AVX-VNNI. Laptop ini tidak mendukungnya, jadi kecepatan mode itu belum diketahui. Di CPU yang
  mendukung, mode itu mungkin lebih cepat. Kualitasnya tetap dapat kami hitung dengan instruksi pengganti yang hasilnya sama.
- Kami mengukur script kedua bergantian dengan script di tabel utama (16,50 token/detik) dan GGUF F16 (13,33).
  Semua memakai attention softmax, dan 3 dari 29 blok bersih.

  | Mode script kedua | token/detik | perplexity 8192 token | top-1 agreement |
  |---|---:|---:|---:|
  | vnni-int8 | tidak bisa dijalankan | 51,02 | 86,5% |
  | int4 | 15,75 | 61,49 | 70,0% |
  | avx2 | 10,97 | 49,91 | 99,9% |
  | bf16 | 10,95 | tidak diukur | tidak diukur |

- GGUF mirror memakai presisi per tensor yang sama dengan file QNM, jadi ukurannya setara. Tensor
  4-bit di QNM menjadi Q4_0, dengan ukuran blok yang sama (18 byte per 32 weight). Tensor lain tetap 16-bit seperti di GGUF F16.
- Kami membuat GGUF mirror dengan `llama-quantize` bawaan lewat `make_mirror_gguf.py`. File ini menjadi pasangan utama
  untuk ketiga file QNM Gemma 4-bit. File GGUF sedikit lebih besar dari data tensornya karena memuat tokenizer.
- Kami menyamakan ukuran weight. Kolom MB dan bpw untuk QNM Gemma hanya menghitung file weight, karena
  tokenizer-nya (39 MB) berada di file terpisah. Total isi folder QNM adalah `gemma-3-1b-it-qnm-16bit` 2042 MB, `gemma-3-1b-it-qnm-4bit` 624 MB, `gemma-3-270m-it-qnm-4bit` 233 MB, `gemma-3-270m-it-qnm-4bit-2m` 334 MB.
- GGUF Q4_0 pure (`llama-quantize --pure`, semua tensor Q4_0) dan file download ada di tabel lengkap.
  Pada LFM3, ukuran file pure sudah setara dengan QNM, jadi file itu menjadi pasangan utama.
- Gemma-270M 4-bit. Data tensor GGUF mirror 0,06% lebih besar dari QNM, karena GGUF menyimpan norm dalam F32. Angka bpw pasangan ini berasal dari data tensor. Tabel lengkap memakai ukuran file.
- Gemma-270M 4-bit-2m. Data tensor GGUF mirror 0,04% lebih besar dari QNM, karena GGUF menyimpan norm dalam F32. Angka bpw pasangan ini berasal dari data tensor. Tabel lengkap memakai ukuran file.
- Gemma-1B 4-bit. Data tensor GGUF mirror 0,05% lebih besar dari QNM, karena GGUF menyimpan norm dalam F32. Angka bpw pasangan ini berasal dari data tensor. Tabel lengkap memakai ukuran file.

## Ringkasan pasangan

| Pasangan | QNM (runtime QNM) | GGUF (runtime llama.cpp) | bpw QNM / GGUF | token/detik QNM / GGUF | GGUF/QNM | fold perplexity QNM / GGUF |
|---|---|---|---|---|---:|---|
| LFM3-1.7B 4-bit | QNM_q4m_act_q8_hugepage | GGUF_Q4_0_matched | 4,59 / 4,54 | 21,18 / 29,37 | 1,38x | 1,20 / 1,14 |
| Gemma-270M 4-bit | QNM_4bit_softmax | GGUF_Q4_0_mirror | 5,77 / 5,77 | 37,02 / 109,06 | 2,98x | 1,51 / 1,24 |
| Gemma-270M 4-bit-2m | QNM_4bit_2m_softmax | GGUF_Q4_0_mirror_2m | 8,80 / 8,81 | 34,46 / 72,08 | 2,10x | 1,09 / 1,07 |
| Gemma-1B 4-bit | QNM_4bit_softmax | GGUF_Q4_0_mirror | 4,68 / 4,68 | 15,49 / 41,75 | 2,68x | 1,22 / 1,16 |
| Gemma-1B file 16-bit | QNM_16bit_softmax | GGUF_BF16 | 16,02 / 16,05 | 15,77 / 15,06 | 0,94x | 1,23 / 1,00 |

Fold perplexity adalah perplexity dibagi perplexity acuan 16-bit. Makin kecil makin bagus. GGUF/QNM di atas 1x berarti GGUF lebih cepat, dan di bawah 1x berarti QNM lebih cepat.

Pada Gemma-1B 4-bit, kami memakai mode QNM tercepat, `QNM_4bit_softmax` (fold 1,22). Kualitas mode `QNM_4bit` lebih bagus (fold 1,21), tetapi kecepatannya hanya 13,2 token/detik.

Pada Gemma-1B file 16-bit, kami memakai mode QNM tercepat, `QNM_16bit_softmax` (fold 1,23). Kualitas mode `QNM_16bit_bf16_softmax` lebih bagus (fold 1,00), tetapi kecepatannya hanya 10,1 token/detik.

## Kualitas

QNM berjalan di runtime PokDarTIK dan GGUF berjalan di llama.cpp. Keduanya menerima token yang persis sama. Angka
positif berarti GGUF lebih bagus. Pemenang adalah format dengan angka yang lebih bagus.

Tanda *belum pasti* berarti rentang 95% selisihnya melewati nol. Pada model itu, selisihnya mungkin hanya faktor acak.

### HellaSwag, 500 soal

Tabel ini menunjukkan persentase soal yang dijawab benar. Tebakan acak menghasilkan sekitar 25%.

| Versi | QNM / GGUF / model asli | Keunggulan GGUF (rentang 95%) dan pemenang |
|---|---|---|
| LFM3-1.7B 4-bit | 59,4 / 60,0 / 61,8 | 0,6 poin (-1,0 sampai 2,4), GGUF, belum pasti |
| Gemma-270M 4-bit | 35,6 / 36,8 / 39,6 | 1,2 poin (-1,0 sampai 3,6), GGUF, belum pasti |
| Gemma-270M 4-bit-2m | 37,6 / 39,0 / 39,6 | 1,4 poin (-0,6 sampai 3,4), GGUF, belum pasti |
| Gemma-1B 4-bit | 56,2 / 56,2 / 60,2 | 0,0 poin (-2,6 sampai 2,6), sama |
| Gemma-1B file 16-bit | 55,8 / 60,2 / 60,2 | 4,4 poin (1,0 sampai 7,6), GGUF |

Kami memakai cara menilai yang umum, yaitu `acc_norm` dari lm-evaluation-harness. Cara ini membagi skor setiap jawaban
dengan panjangnya, lalu memilih jawaban dengan skor tertinggi.

### Perplexity WikiText-2, 8192 token

Makin kecil makin bagus. Pada Gemma-1B 16-bit, GGUF BF16 adalah model aslinya sendiri.

| Versi | QNM / GGUF / model asli | Keunggulan GGUF (rentang 95%) dan pemenang |
|---|---|---|
| LFM3-1.7B 4-bit | 28,96 / 27,37 / 24,94 | 5,8% (4,8 sampai 6,7), GGUF |
| Gemma-270M 4-bit | 143,03 / 120,64 / 99,46 | 18,6% (14,7 sampai 22,7), GGUF |
| Gemma-270M 4-bit-2m | 109,46 / 108,03 / 99,46 | 1,3% (-0,1 sampai 2,7), GGUF, belum pasti |
| Gemma-1B 4-bit | 60,43 / 58,83 / 49,92 | 2,7% (-0,1 sampai 5,6), GGUF, belum pasti |
| Gemma-1B file 16-bit | 60,39 / 49,92 / 49,92 | 21,0% (17,3 sampai 25,3), GGUF |

### Top-1 agreement

Top-1 agreement adalah persentase prediksi token teratas yang sama dengan model asli 16-bit. Makin tinggi makin bagus.

Untuk Gemma, acuannya adalah GGUF F16. Pada Gemma-1B 16-bit, GGUF BF16 menyimpan weight asli tanpa perubahan. Karena
itu, hasilnya hampir 100%. File QNM juga 16-bit, tetapi mode tercepatnya menghitung dengan int4. Dengan mode yang lebih
lambat, top-1 agreement QNM naik sampai 99,9%, setara dengan GGUF.

| Versi | QNM / GGUF | Keunggulan GGUF (rentang 95%) dan pemenang |
|---|---|---|
| LFM3-1.7B 4-bit | 77,8 / 80,8 | 3,0 poin (2,3 sampai 3,5), GGUF |
| Gemma-270M 4-bit | 62,8 / 68,3 | 5,5 poin (4,5 sampai 6,5), GGUF |
| Gemma-270M 4-bit-2m | 75,4 / 79,6 | 4,2 poin (3,6 sampai 4,8), GGUF |
| Gemma-1B 4-bit | 73,0 / 78,0 | 5,0 poin (3,9 sampai 6,2), GGUF |
| Gemma-1B file 16-bit | 70,5 / 99,6 | 29,1 poin (27,7 sampai 30,6), GGUF |

### Rata-rata semua pasangan

Kami menghitung rata-rata ini setelah hasil per model keluar. Semua model memakai soal dan teks yang sama. Karena
itu, pengambilan sampel ulang untuk rentang 95% juga memakai soal yang sama.

| Rata-rata | HellaSwag | Perplexity |
|---|---|---|
| 5 pasangan | 1,5 poin (0,4 sampai 2,7), GGUF | 9,6% (8,5 sampai 10,6), GGUF |
| 4 pasangan 4-bit | 0,8 poin (-0,3 sampai 1,9), GGUF, belum pasti | 6,9% (5,4 sampai 8,3), GGUF |

Model asli di tabel ini berjalan di llama.cpp, sama seperti GGUF. Untuk memastikan cara ini tidak memihak GGUF, kami
menghitung lagi top-1 agreement Gemma-1B 4-bit dengan model asli di runtime PokDarTIK. GGUF tetap unggul 5,1 poin (3,9 sampai 6,3).

Mode bf16 dari file QNM Gemma-1B 16-bit dengan attention dr9 menghasilkan HellaSwag 59,4%, perplexity 49,14, dan top-1 agreement 91,9%. Perplexity GGUF F16 adalah 49,92, jadi QNM lebih bagus di perplexity jika memakai mode ini. Mode ini bukan default dan lebih lambat di laptop, jadi kami tidak memakainya sebagai pasangan utama. Dengan attention softmax, perplexity-nya 49,90, sama dengan GGUF F16, dan top-1 agreement-nya 98,4%.

Kami menguji kualitas QNM LFM3 dengan mode default runtime-nya. Mode tercepat di uji kecepatan memakai aktivasi q8.
Perplexity mode itu sedikit lebih buruk, 26,08 dibanding 26,05 di uji 2048 token.

Rencana awal kami mencakup beberapa benchmark. Sebelum melihat skor apa pun, kami membatasinya menjadi HellaSwag saja
agar uji selesai dalam waktu yang wajar. Kami menghitung skor QNM LFM3, GGUF BF16, dan script kedua di laptop. Skor lain dihitung di mesin ARM. Skornya
tidak bergantung pada kecepatan mesin.

### Seberapa stabil hasil kecepatannya

| Pasangan | Median GGUF/QNM | Rentang antar blok | Jika blok yang terganggu ikut dihitung |
|---|---:|---|---:|
| LFM3-1.7B 4-bit | 1,38x | 1,29x sampai 1,52x (6 blok) | 1,37x (18 blok) |
| Gemma-270M 4-bit | 2,98x | 2,53x sampai 3,40x (6 blok) | 2,98x (8 blok) |
| Gemma-270M 4-bit-2m | 2,10x | 1,93x sampai 2,28x (6 blok) | 2,09x (9 blok) |
| Gemma-1B 4-bit | 2,68x | 2,35x sampai 3,03x (6 blok) | 2,68x (14 blok) |
| Gemma-1B file 16-bit | 0,94x | 0,83x sampai 1,11x (12 blok) | 0,92x (17 blok) |

Pada Gemma-1B file 16-bit, pemenangnya tidak sama di setiap blok. Karena itu, kesimpulan diambil dari median.

## Mengapa hasil Gemma-1B 16-bit berubah-ubah

| Mesin | Thread | Beban program lain | QNM | GGUF F16 | GGUF BF16 | Kecepatan baca RAM |
|---|---:|---:|---:|---:|---:|---:|
| Laptop | 1 | 6% | 7,5 | **10,2** | 9,4 | 27 GB/detik |
| Laptop | 2 | 7% | 12,2 | **14,5** | 13,5 | 36 GB/detik |
| Laptop | 4 | 29% | 14,5 | 12,8 | **15,2** | 37 GB/detik |
| Laptop | 4 | 10% | **17,1** | 15,3 | 14,9 | 37 GB/detik |
| Komputer x86 kedua | 1 | 0% | 7,1 | **7,1** | 6,2 | 20 GB/detik |
| Komputer x86 kedua | 2 | 0% | **12,0** | 11,2 | 10,9 | 29 GB/detik |
| Komputer x86 kedua | 2 | 0% | **12,1** | 11,3 | 11,2 | 29 GB/detik |

Angka kecepatan memakai token/detik, dan angka tebal paling cepat. Baris dengan 1 thread, dan 2 thread di laptop, hanya memakai 2 blok.

- **GGUF 16-bit terutama dibatasi oleh RAM.** Setiap token harus membaca sekitar 2,0 GB weight. Di laptop, 14,9 token/detik berarti
  sekitar 30 GB/detik, sedangkan RAM hanya mampu 37 GB/detik. Karena itu, menambah thread dari 2 ke 4 hampir tidak membuatnya lebih cepat.
- **QNM dibatasi oleh CPU.** Mode tercepatnya mengecilkan weight menjadi int4 saat memuat model, jadi data yang dibaca jauh lebih
  sedikit. Kecepatannya naik jika thread bertambah, dan turun jika program lain memakai CPU.
- **Beban laptop mengubah pemenangnya.** Saat beban program lain 29%, kecepatan QNM 14,5 dan BF16 15,2 token/detik. Saat bebannya
  10%, QNM naik menjadi 17,1, sedangkan BF16 tetap sekitar 14,9. File F16 juga terpengaruh
  beban, dari 15,3 turun menjadi 12,8. Perbandingan ini hanya berasal dari dua sesi.
- **Mode int4 menurunkan kualitas.** Jika QNM menghitung dengan bf16 dan attention softmax, kualitasnya hampir sama dengan GGUF. Dengan mode itu, GGUF 1,5x lebih
  cepat di laptop (6 blok) dan 1,4x lebih cepat di komputer x86 kedua (12 blok).

## Diulang di komputer x86 kedua

Kami mengulang uji kecepatan yang sama di Intel(R) Core(TM) i3-8100T CPU @ 3.10GHz, Linux tanpa WSL, 2 thread. Dua dari empat core
hanya untuk uji ini, dan program lain memakai core sisanya. Karena itu, kami hanya menghitung beban di core uji.

Uji pertama memakai 3 core tanpa pembatasan. Kami menghentikannya setelah 2 blok karena keduanya terganggu. GGUF lebih
cepat di kedua blok itu. Sebelum hasilnya keluar, kami menetapkan laptop sebagai sumber angka utama. Uji ini hanya pembanding.

| Pasangan | Mode QNM | token/detik QNM / GGUF | GGUF/QNM di sini | Rentang antar blok | GGUF/QNM di laptop |
|---|---|---|---:|---|---:|
| LFM3-1.7B 4-bit | QNM_q4m_hugepage | 11,31 / 17,78 | 1,57x | 1,56x sampai 1,59x (6 dari 6 blok) | 1,38x |
| Gemma-270M 4-bit | QNM_4bit_softmax | 30,59 / 85,22 | 2,80x | 2,72x sampai 2,83x (6 dari 6 blok) | 2,98x |
| Gemma-270M 4-bit-2m | QNM_4bit_2m_softmax | 27,70 / 63,40 | 2,30x | 2,19x sampai 2,33x (6 dari 6 blok) | 2,10x |
| Gemma-1B 4-bit | QNM_4bit_softmax | 11,95 / 29,16 | 2,45x | 2,38x sampai 2,46x (6 dari 6 blok) | 2,68x |
| Gemma-1B file 16-bit | QNM_16bit_softmax | 12,08 / 11,27 | 0,94x | 0,91x sampai 0,95x (18 dari 18 blok) | 0,94x |

Pemenangnya sama di semua pasangan.
Kami menguji GGUF F16 dan BF16 bergantian dengan QNM dalam 12 blok bersih di dua sesi tambahan.
Di mesin ini, F16 lebih cepat, jadi F16 mewakili GGUF. Dibanding QNM, kecepatan F16 0,94x dan BF16 0,92x.
QNM lebih cepat dari F16 di 18 dari 18 blok.
Rata-rata beban program lain di core uji adalah 0,3%.

Tabel berikut berisi file Gemma-1B 16-bit dengan kedua script PokDarTIK di mesin ini. Dari 6 blok, 6 blok bersih.
CPU ini juga tidak mendukung AVX-VNNI, jadi mode `vnni-int8` tidak bisa dijalankan.

| Yang dijalankan | token/detik |
|---|---:|
| script di tabel utama, int4 | 12,05 |
| script kedua, int4 | 11,99 |
| GGUF F16 | 11,33 |
| script kedua, avx2 | 10,07 |
| script kedua, bf16 | 8,08 |

## Kecepatan di mesin ARM

Uji ini kecil dan berjalan di DGX Spark (CPU ARM64) dengan 4 core dan 4 thread. Prompt, jumlah token, dan runtime-nya
sama seperti di laptop. Kami hanya menguji mode QNM yang cepat di laptop. Mesin ini dipakai bersama, jadi angkanya
berubah-ubah. Program lain mengganggu 33 dari 54 blok, dan blok itu tidak masuk median.

| Pasangan | Mode QNM | GGUF/QNM (median) | Rentang antar blok | Jika semua blok dihitung |
|---|---|---:|---|---:|
| LFM3-1.7B 4-bit | QNM_q4m_act_q8_hugepage | 6,91x | 6,08x sampai 6,95x (3 blok) | 6,49x (6 blok) |
| Gemma-270M 4-bit | QNM_4bit_softmax | 3,55x | 3,50x sampai 3,82x (3 blok) | 3,55x (7 blok) |
| Gemma-270M 4-bit-2m | QNM_4bit_2m_softmax | 3,89x | 3,80x sampai 3,99x (3 blok) | 3,94x (8 blok) |
| Gemma-1B 4-bit | QNM_4bit_softmax | 5,47x | 3,39x sampai 6,18x (3 blok) | 2,70x (6 blok) |
| Gemma-1B file 16-bit | QNM_16bit_softmax | 1,66x | 1,26x sampai 2,10x (9 blok) | 1,71x (27 blok) |

- File GGUF di tabel ini lebih cepat di semua 54 blok, termasuk yang terganggu. Selisih terkecilnya 1,07x.
- Kami mengubah cara mengukur di tengah pengujian. Uji pertama memakai 8 core. Kami menghentikannya karena semua
  bloknya terganggu. Pada satu blok Gemma-270M 4-bit di uji itu, QNM lebih cepat, 4,02 vs 3,70 token/detik.
  Saat itu program lain memakai sampai 90% CPU.
- Setelah melihat sebagian angkanya, kami memakai 4 core dan 3 blok per pasangan. Kami juga hanya menghitung beban
  di core yang dipakai.
- Besar selisih di ARM hanya perkiraan kasar. Contohnya, selisih Gemma-1B 4-bit turun jika blok yang terganggu ikut dihitung.
- `llama.cpp` di mesin ini dibuat tanpa instruksi dotprod, i8mm, dan SVE, padahal CPU-nya mendukung. Hal ini
  merugikan GGUF.
- Kami menguji GGUF F16 dan BF16 untuk Gemma-1B 16-bit dalam 6 blok bersih. Di mesin ini, F16 lebih cepat, jadi
  F16 mewakili GGUF. Kecepatan BF16 hanya 0,44x dari QNM. Di laptop, hasil kedua file itu terbalik.
- Runtime QNM untuk LFM3 memiliki kernel cepat untuk AVX2 dan belum dioptimalkan untuk ARM. Selisih besar pada LFM3
  berasal dari runtime itu, bukan dari format filenya.

![Siapa yang lebih bagus di setiap uji; kecepatan QNM 16-bit memakai mode int4](../charts/local_00_ringkasan.png)

![Kecepatan di laptop; QNM 16-bit memakai mode int4](../charts/local_01_speed.png)

![Top-1 agreement dengan model asli](../charts/local_03_mirip.png)

![Kenaikan perplexity dari model asli](../charts/local_02_ppl.png)

![Hasil benchmark HellaSwag](../charts/local_04_hellaswag.png)

![Kecepatan di CPU ARM; QNM 16-bit memakai mode int4](../charts/local_05_speed_arm.png)

![Cara uji](../charts/local_06_cara_uji.png)

## Apakah blok QNM q4m sama dengan GGML Q4_0?

Kami membandingkan blok QNM dengan `LFM3-1.7B-Q4_0-pure-matched.gguf`, hasil `llama-quantize --pure Q4_0` bawaan dari GGUF BF16 resmi model yang sama. Kedua format memakai 18 byte per 32 weight, yaitu skala
f16 dan 16 byte kode 4-bit. QNM menyimpan elemen 2j dan 2j+1 di byte j. GGML Q4_0 menyimpan elemen j dan j+16.

- Formatnya identik. Tata letak blok dan perhitungannya sama, dan hanya urutan nibble yang berbeda. Semua 143 tensor q4m memberi nilai yang persis sama dengan dekode GGML Q4_0 setelah urutan nibble disusun ulang.
- 48,2% blok 18 byte identik byte demi byte dengan file GGUF (0 tensor identik penuh). Aturan kuantisasi atau pembulatannya berbeda.
- Jadi, selisih kualitas LFM3 berasal dari cara membulatkan weight, dan selisih kecepatannya berasal dari runtime.

## Tabel lengkap per kelompok

### LFM3-1.7B 4-bit

Acuan BF16 GGUF, perplexity 21,67. Jumlah parameter 1728801600.

| Varian | Format | File | MB | bpw | token/detik (rata-rata) | per ronde | perplexity | fold vs 16-bit |
|---|---|---|---:|---:|---:|---|---:|---:|
| QNM_q4m | QNM | `model.qnm` | 990,9 | 4,59 | 20,66 | 21,1 / 20,9 / 21,4 / 18,8 / 20,3 / 21,2 / 22,5 / 18,2 / 21,1 / 21,2 / 21,4 / 19,8 | 26,05 | 1,20 |
| QNM_q4m_act_q8 `QNM_CHAT_ACT=q8` | QNM | `model.qnm` | 990,9 | 4,59 | 19,56 | 19,5 / 18,5 / 19,9 / 14,8 / 20,6 / 18,4 / 22,1 / 20,2 / 20,9 / 19,9 / 21,1 / 18,9 | 26,08 | 1,20 |
| QNM_q4m_hugepage `QNM_CHAT_HUGEPAGE=1` | QNM | `model.qnm` | 990,9 | 4,59 | 20,96 | 18,4 / 20,6 / 18,9 / 21,4 / 23,1 / 18,2 / 20,7 / 23,4 / 23,0 / 22,2 / 21,9 / 19,8 | 26,05 | 1,20 |
| QNM_q4m_act_q8_hugepage `QNM_CHAT_ACT=q8` `QNM_CHAT_HUGEPAGE=1` | QNM | `model.qnm` | 990,9 | 4,59 | 21,18 | 20,2 / 20,9 / 19,4 / 21,3 / 22,2 / 18,7 / 19,8 / 22,8 / 22,9 / 22,2 / 23,5 / 20,5 | 26,08 | 1,20 |
| GGUF_Q4_0_matched | GGUF | `LFM3-1.7B-Q4_0-pure-matched.gguf` | 982,0 | 4,54 | 29,37 | 24,0 / 29,8 / 28,3 / 28,3 / 29,5 / 29,2 / 30,1 / 28,3 / 28,5 / 29,4 / 32,8 / 34,2 | 24,62 | 1,14 |

Untuk file berikut, kami hanya mengukur kualitas.

| File GGUF | perplexity | fold vs 16-bit |
|---|---:|---:|
| `LFM3-1.7B-QAD-Q4_0.gguf` | 22,55 | 1,04 |
| `LFM3-1.7B-Q4_K_M.gguf` | 22,43 | 1,03 |

### Gemma-3-270M

Acuan F16 GGUF, perplexity 83,89. Jumlah parameter 268098176.

| Varian | Format | File | MB | bpw | token/detik (rata-rata) | per ronde | perplexity | fold vs 16-bit |
|---|---|---|---:|---:|---:|---|---:|---:|
| QNM_4bit_2m | QNM | `gemma-3-270m-it-qnm-4bit-2m` | 295,1 | 8,81 | 26,85 | 23,8 / 22,9 / 24,8 / 25,0 / 27,7 / 24,7 / 30,6 / 27,1 / 29,8 / 28,6 / 28,7 / 28,5 | 95,75 | 1,14 |
| QNM_4bit_2m_softmax | QNM | `gemma-3-270m-it-qnm-4bit-2m` | 295,1 | 8,81 | 34,46 | 29,7 / 35,3 / 29,2 / 31,6 / 35,4 / 29,7 / 37,2 / 39,7 / 32,2 / 39,3 / 38,4 / 36,0 | 91,20 | 1,09 |
| GGUF_Q4_0_mirror_2m | GGUF | `gemma-3-270m-it-Q4_0-mirror-qnm4bit2m.gguf` | 301,7 | 9,00 | 72,08 | 64,5 / 72,4 / 69,6 / 47,6 / 71,7 / 76,9 / 75,6 / 84,7 / 71,1 / 68,8 / 78,8 / 83,5 | 89,73 | 1,07 |
| QNM_4bit | QNM | `gemma-3-270m-it-qnm-4bit` | 193,3 | 5,77 | 27,60 | 22,6 / 26,1 / 26,0 / 24,2 / 27,0 / 29,0 / 27,6 / 31,2 / 27,5 / 30,9 / 28,7 / 30,5 | 135,36 | 1,61 |
| QNM_4bit_softmax | QNM | `gemma-3-270m-it-qnm-4bit` | 193,3 | 5,77 | 37,02 | 29,9 / 38,5 / 28,9 / 38,1 / 38,4 / 32,5 / 36,8 / 42,3 / 40,5 / 38,3 / 40,7 / 39,3 | 126,27 | 1,51 |
| GGUF_Q4_0_mirror | GGUF | `gemma-3-270m-it-Q4_0-mirror-qnm4bit.gguf` | 199,9 | 5,97 | 109,06 | 110,9 / 121,1 / 93,6 / 104,4 / 114,8 / 98,0 / 115,2 / 111,9 / 114,2 / 122,3 / 110,6 / 91,7 | 103,68 | 1,24 |

Untuk file berikut, kami hanya mengukur kualitas.

| File GGUF | perplexity | fold vs 16-bit |
|---|---:|---:|
| `gemma-3-270m-it-Q4_0-pure.gguf` | 129,14 | 1,54 |
| `gemma-3-270m-it-Q4_0.gguf` | 96,83 | 1,15 |
| `gemma-3-270m-it-Q3_K_M.gguf` | 88,13 | 1,05 |
| `gemma-3-270m-it-Q4_K_M.gguf` | 85,44 | 1,02 |
| `gemma-3-270m-it-Q8_0.gguf` | 85,27 | 1,02 |

### Gemma-3-1B 4-bit

Acuan F16 GGUF, perplexity 43,39. Jumlah parameter 999885952.

| Varian | Format | File | MB | bpw | token/detik (rata-rata) | per ronde | perplexity | fold vs 16-bit |
|---|---|---|---:|---:|---:|---|---:|---:|
| QNM_4bit | QNM | `gemma-3-1b-it-qnm-4bit` | 584,8 | 4,68 | 13,16 | 13,3 / 11,5 / 12,8 / 13,1 / 14,0 / 13,6 / 14,5 / 13,6 / 14,0 / 11,6 / 12,8 / 13,2 | 52,66 | 1,21 |
| QNM_4bit_softmax | QNM | `gemma-3-1b-it-qnm-4bit` | 584,8 | 4,68 | 15,49 | 16,0 / 15,9 / 14,0 / 16,8 / 16,5 / 15,8 / 15,9 / 13,7 / 13,9 / 15,7 / 15,9 / 15,9 | 52,75 | 1,22 |
| GGUF_Q4_0_mirror | GGUF | `gemma-3-1b-it-Q4_0-mirror-qnm4bit.gguf` | 591,5 | 4,73 | 41,75 | 38,6 / 36,4 / 38,1 / 42,5 / 43,8 / 41,1 / 41,1 / 39,5 / 41,4 / 42,3 / 48,1 / 48,1 | 50,44 | 1,16 |

Untuk file berikut, kami hanya mengukur kualitas.

| File GGUF | perplexity | fold vs 16-bit |
|---|---:|---:|
| `gemma-3-1b-it-Q4_0-pure.gguf` | 50,98 | 1,17 |
| `gemma-3-1b-it-Q4_0.gguf` | 52,43 | 1,21 |
| `gemma-3-1b-it-Q3_K_M.gguf` | 46,72 | 1,08 |
| `gemma-3-1b-it-Q4_K_M.gguf` | 43,78 | 1,01 |
| `gemma-3-1b-it-Q8_0.gguf` | 43,24 | 1,00 |
| `gemma-3-1b-it-BF16.gguf` | 43,41 | 1,00 |

### Gemma-3-1B file 16-bit

Acuan F16 GGUF, perplexity 43,39. Jumlah parameter 999885952.

| Varian | Format | File | MB | bpw | token/detik (rata-rata) | per ronde | perplexity | fold vs 16-bit |
|---|---|---|---:|---:|---:|---|---:|---:|
| QNM_16bit | QNM | `gemma-3-1b-it-qnm-16bit` | 2002,8 | 16,02 | 13,58 | 11,4 / 12,8 / 14,2 / 13,8 / 13,3 / 14,3 / 13,7 / 14,1 / 13,4 / 12,4 / 11,8 / 13,2 / 13,8 / 14,9 / 15,0 / 13,9 / 14,2 / 12,4 / 12,7 / 13,8 / 14,0 / 14,5 / 14,2 / 14,2 | 54,75 | 1,26 |
| QNM_16bit_softmax | QNM | `gemma-3-1b-it-qnm-16bit` | 2002,8 | 16,02 | 15,84 | 14,7 / 13,9 / 13,8 / 17,0 / 17,1 / 17,1 / 17,4 / 16,6 / 15,5 / 15,3 / 16,8 / 16,4 / 15,9 / 13,3 / 14,9 / 14,2 / 12,7 / 13,6 / 14,9 / 14,9 / 15,8 / 15,1 / 15,3 / 13,0 / 17,3 / 16,9 / 16,7 / 17,1 / 17,4 / 16,8 / 18,1 / 17,5 / 17,3 / 16,8 / 16,9 / 16,2 | 53,38 | 1,23 |
| QNM_16bit_bf16_softmax | QNM | `gemma-3-1b-it-qnm-16bit` | 2002,8 | 16,02 | 10,12 | 10,4 / 9,0 / 10,4 / 10,3 / 10,6 / 10,3 / 10,5 / 9,9 / 9,2 / 9,8 / 9,9 / 9,9 / 10,9 / 10,9 / 9,7 / 10,4 / 10,4 / 9,0 / 10,2 / 10,4 / 10,5 / 10,0 / 10,2 / 10,1 | 43,34 | 1,00 |
| GGUF_F16 | GGUF | `gemma-3-1b-it-f16.gguf` | 2006,6 | 16,05 | 13,96 | 12,9 / 12,8 / 13,1 / 13,9 / 14,2 / 13,7 / 14,2 / 14,4 / 13,4 / 13,9 / 13,9 / 14,2 / 12,5 / 13,5 / 12,9 / 13,2 / 12,5 / 12,3 / 11,4 / 13,7 / 12,3 / 13,8 / 13,1 / 12,5 / 14,9 / 15,6 / 15,0 / 16,0 / 14,9 / 15,4 / 15,1 / 15,8 / 15,2 / 15,9 / 14,8 / 15,6 | 43,39 | 1,00 |
| GGUF_BF16 | GGUF | `gemma-3-1b-it-BF16.gguf` | 2006,6 | 16,05 | 15,06 | 15,3 / 15,9 / 15,8 / 13,8 / 14,5 / 14,7 / 15,4 / 16,0 / 15,4 / 14,4 / 16,1 / 14,9 / 13,4 / 15,2 / 15,1 / 15,2 / 13,9 / 15,3 / 15,1 / 15,3 / 15,0 / 15,4 / 15,1 / 15,2 | 43,41 | 1,00 |

Token/detik di tabel ini adalah rata-rata dari semua sesi, dan jumlah sesi setiap varian berbeda. Untuk membandingkan
kecepatan, gunakan rasio di ringkasan pasangan. Rasio itu hanya memakai blok yang memuat kedua format.

Untuk file berikut, kami hanya mengukur kualitas.

| File GGUF | perplexity | fold vs 16-bit |
|---|---:|---:|
| `gemma-3-1b-it-Q4_0-mirror-qnm4bit.gguf` | 50,44 | 1,16 |
| `gemma-3-1b-it-Q4_0-pure.gguf` | 50,98 | 1,17 |
| `gemma-3-1b-it-Q4_0.gguf` | 52,43 | 1,21 |
| `gemma-3-1b-it-Q3_K_M.gguf` | 46,72 | 1,08 |
| `gemma-3-1b-it-Q4_K_M.gguf` | 43,78 | 1,01 |
| `gemma-3-1b-it-Q8_0.gguf` | 43,24 | 1,00 |

## Catatan lain

- Runtime QNM C menambahkan template chat default ke prompt, jadi konteksnya sedikit lebih panjang. Pada konteks di
  bawah 200 token, pengaruhnya kecil dibanding perkalian matriks.
- Runtime QNM C dapat berhenti di token akhir sebelum 64 token. Kami tetap menghitung kecepatan per token decode.
- Tidak ada run yang berhenti sebelum 60 token decode.
- Runtime Python QNM Gemma memakai torch CPU, yaitu mode CPU bawaan dari PokDarTIK.
- Tabel lengkap memuat ukuran file dan bpw setiap varian.
- Kami tidak mengulang uji Nemotron dan BitNet. Angka lamanya ada di [`STUDI_AWAL.md`](STUDI_AWAL.md).
- Semua run berjalan di core yang ditentukan.
- `data/local_results.json` mencatat asal 55 file download (repo, revisi, ukuran, sha256) dan 5 file turunan.
