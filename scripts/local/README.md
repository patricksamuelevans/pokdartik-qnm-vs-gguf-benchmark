# Cara mengulang benchmark QNM vs GGUF

Script di folder ini mengulang benchmark kami di komputer Anda. Script men-download semua model, lalu mengukur
kecepatan decode dan perplexity. Setelah itu, script membuat laporan dari hasilnya.

Script bekerja dengan urutan berikut.

1. Men-download model QNM dan GGUF dari Hugging Face. Download yang terhenti dapat dilanjutkan.
   Script memeriksa sha256 setiap file yang memiliki sha256 di Hugging Face. Versi model,
   runtime, dan paket Python sama dengan versi di hasil kami.
2. Membuat GGUF turunan dari GGUF 16-bit dengan `llama-quantize` bawaan.
   - GGUF mirror untuk ketiga file QNM Gemma 4-bit (`make_mirror_gguf.py`). GGUF mirror
     memakai presisi per tensor yang sama dengan file QNM, jadi ukurannya setara.
     Tensor 4-bit di QNM menjadi Q4_0, dan tensor lain tetap 16-bit. Script membaca tipe
     tensor dengan kode pembaca dari runtime PokDarTIK, lalu memeriksa setiap tipe tensor.
     File ini adalah pasangan utama untuk Gemma.
   - GGUF Q4_0 `--pure` (semua tensor Q4_0) untuk LFM3, Gemma-270M, dan Gemma-1B. Pada
     LFM3, ukuran file ini setara dengan QNM, jadi file ini menjadi pasangan utama. Pada
     Gemma, file ini hanya muncul di tabel lengkap.
   - LFM3 F32 sebagai acuan di uji soal. Script mengubah BF16 ke F32 tanpa mengubah nilainya.
3. Memeriksa apakah blok QNM q4m sama dengan blok GGML Q4_0.
4. Mengukur kecepatan decode. Dengan `PQ_BUSY=1`, script mengukur QNM dan GGUF bergantian dalam blok
   pendek, dan mengulang blok yang terganggu. Tanpa `PQ_BUSY=1`, script menunggu sampai beban mesin
   rendah, lalu mengukur 4 ronde ABBA.
5. Membandingkan `OMP_WAIT_POLICY=passive` dengan setting default untuk llama.cpp.
6. Mengukur perplexity WikiText-2 dengan runtime asli setiap format.
7. Membuat `data/local_results.json`, `docs/LOCAL_RERUN.md`, tujuh gambar
   `charts/local_*.png`, dan blok ringkasan di `README.md` utama.

## Yang perlu disiapkan

- Linux atau WSL2 di Windows, CPU x86-64 dengan AVX2.
- Ruang disk sekitar 27 GB untuk model, ditambah beberapa GB untuk build dan venv.
- `git`, `curl`, `cmake`, `gcc`, `python3` dengan `venv`.
- Akun Hugging Face yang sudah menerima syarat di tiga repo Gemma berikut:
  [`WiTi4Bit/gemma-3-270m-it-qnm-4bit`](https://huggingface.co/WiTi4Bit/gemma-3-270m-it-qnm-4bit),
  [`WiTi4Bit/gemma-3-270m-it-qnm-4bit-2m`](https://huggingface.co/WiTi4Bit/gemma-3-270m-it-qnm-4bit-2m),
  [`WiTi4Bit/gemma-3-1b-it-qnm-4bit`](https://huggingface.co/WiTi4Bit/gemma-3-1b-it-qnm-4bit).
  Setelah itu, login sekali dengan `hf auth login`. Script mencari token secara otomatis,
  termasuk token Windows jika Anda memakai WSL. Script tidak pernah menyimpan token di hasil.

## Cara menjalankan

```bash
bash scripts/local/setup.sh     # sekali: llama.cpp, runtime QNM, venv, data WikiText
bash scripts/local/run_all.sh   # download, cek, kecepatan, PPL, laporan
```

Jika proses terhenti, jalankan `run_all.sh` lagi. Script melewati download, file, dan kelompok
yang sudah selesai. Di WSL2, biarkan jendela terminal tetap terbuka sampai muncul
`RUN_ALL_DONE`. WSL mematikan Linux, termasuk proses di latar belakang, jika tidak
ada terminal yang terhubung.

Kami mengukur hasil laporan ini di laptop yang sedang dipakai bekerja, dengan 4 core.
Gunakan perintah berikut untuk kondisi yang sama.

```bash
PQ_BUSY=1 PQ_CORES=0,2,4,6 PQ_THREADS=4 bash scripts/local/run_all.sh
```

Setelah itu, jalankan benchmark soal di bawah. Kemudian buat ulang laporan dengan
`~/pqbench/.venv/bin/python scripts/local/build_report.py`.

Tanpa waktu download, uji ini memerlukan sekitar 1 sampai 2 jam di laptop 6 core. Waktu untuk
men-download 27 GB model bergantung pada kecepatan internet Anda.

### Kecepatan di komputer x86 kedua

Uji pembanding ini memakai dua core khusus, jadi program lain tidak mengganggu. Pembatasan core membutuhkan `sudo` dan
hilang setelah komputer dinyalakan ulang.

```bash
for s in system.slice user.slice init.scope; do sudo systemctl set-property --runtime $s AllowedCPUs=0-1; done
sudo systemd-run --slice=pqbench.slice -p AllowedCPUs=2-3 --uid=$(id -un) --setenv=HOME=$HOME --working-directory=$PWD --pty \
  env PQ_CORES=2,3 PQ_THREADS=2 PQ_FOREIGN_ON=cores PQ_SESSION=speed_x86b_reserved \
  python3 scripts/local/paired_session.py lfm3 gemma270m_4bit gemma270m_2m gemma1b_4bit gemma1b_16bit
for s in system.slice user.slice init.scope; do sudo systemctl set-property --runtime $s AllowedCPUs=; done
```

Perintah di atas sudah mencakup GGUF F16 dan BF16. Buat ringkasannya dengan
`PQ_SESSION=speed_x86b_reserved PQ_SUMMARY_OUT=local_results_x86b.json` seperti contoh ARM di bawah.

Jika Anda mengulang sebuah pasangan di sesi baru, tulis `PQ_SESSION=sesi_lama,+sesi_baru`. Tanda `+` menggabungkan blok
kedua sesi. Tanpa tanda itu, sesi baru menggantikan sesi lama.

Pengaruh jumlah thread pada Gemma-1B 16-bit diukur dengan pasangan `gemma1b_16bit_bf16gguf`, `PQ_THREADS`, dan `PQ_CORES`
yang berbeda. `membw.c` mengukur kecepatan baca RAM, dan `summarize_threads.py` membuat ringkasannya.

Untuk script QNM 16-bit yang kedua, gunakan perintah yang sama dengan `PQ_SESSION=speed_x86b_reserved_new` dan pasangan
`gemma1b_16bit_new`. Buat ringkasannya dengan
`summarize_new_script.py speed_x86b_reserved_new local_16bit_new_script_x86b.json`.

### Kecepatan di mesin ARM

Uji ARM kami kecil dan terpisah dari uji utama. Pilih empat core dengan jenis yang sama untuk `PQ_CORES`.
Setelah uji selesai, salin `data/local_results_arm.json` ke repo di laptop. Kemudian jalankan `build_report.py`.

```bash
PQ_PPL_ONLY=1 bash scripts/local/setup.sh
PQ_PPL_ONLY=1 bash scripts/local/run_all.sh     # download model dan buat file GGUF
export PQ_CORES=16,17,18,19 PQ_THREADS=4 PQ_SESSION=speed_arm_quick
PQ_QUICK=1 PQ_BLOCKS=3 python3 scripts/local/paired_session.py lfm3 gemma270m_4bit gemma270m_2m gemma1b_4bit gemma1b_16bit
PQ_SUMMARY_OUT=local_results_arm.json ~/pqbench/.venv/bin/python scripts/local/summarize_local.py
```

### Benchmark soal

Perplexity saja tidak cukup. Karena itu, kami juga menguji kualitas dengan HellaSwag, yaitu soal pilihan
ganda yang populer untuk menguji model bahasa. QNM berjalan di runtime PokDarTIK dan GGUF berjalan
di llama.cpp. Keduanya menerima token yang persis sama.

Runtime QNM belum memiliki fitur pencatat skor, jadi kami menambahkannya. Kami tidak mengubah
perhitungan modelnya.

| Uji | Jumlah | Isi |
|---|---:|---|
| HellaSwag | 500 soal acak | memilih kelanjutan cerita yang paling masuk akal |
| WikiText-2 | 8.192 token | perplexity dan top-1 agreement dengan model asli |

```bash
B=scripts/local/bench; PY=~/pqbench/.venv/bin/python
$PY $B/make_items.py          # soal menjadi token, acakan tetap
PQ_THREADS=1 PQ_PROCS=4 python3 $B/bench_session.py   # bisa dilanjutkan jika terhenti
$PY $B/summarize_bench.py     # menulis data/local_bench.json
```

Kami menulis aturan penilaian di `summarize_bench.py` sebelum hasilnya ada. Pemenang adalah format
dengan angka yang lebih bagus. Jika rentang 95% selisihnya melewati nol, laporan menambahkan
`belum pasti`.

Environment variable berikut mengatur script.

| Variabel | Default | Arti |
|---|---|---|
| `PQ_ROOT` | `~/pqbench` | folder kerja untuk build, model, dan hasil mentah |
| `PQ_CORES` | CPU logis pertama tiap core (dari `lscpu`), maksimal 6 | CPU yang dipatok dengan `taskset` |
| `PQ_THREADS` | jumlah CPU di `PQ_CORES` | thread untuk semua runtime |
| `PQ_ROUNDS` | 4 | jumlah ronde kecepatan tanpa `PQ_BUSY`, urutan ABBA |
| `HF_TOKEN_FILE` | dicari otomatis | lokasi token Hugging Face |
| `PQ_NO_DOWNLOAD` | 0 | 1 = lewati langkah download sama sekali, misalnya di data seluler. File yang tidak ada dilewati dan dicatat sebagai hilang. |
| `PQ_BUSY` | 0 | 1 = uji kecepatan di komputer yang sedang dipakai. QNM dan GGUF diukur bergantian dalam blok pendek (`paired_session.py`), blok yang terganggu program lain diulang. |
| `PQ_PPL_ONLY` | 0 | 1 = uji perplexity saja. Bisa di CPU tanpa AVX2, misalnya ARM. |
| `PQ_JOB_TIMEOUT` | 1800 | batas detik satu proses kecepatan; yang lewat dicatat sebagai timeout |

### Script QNM 16-bit yang kedua

Uji ini terpisah dari pipeline utama dan memakai nama sesi sendiri. Langkah benchmark soal
membuat file `gemma.items`.

```bash
PQ_SESSION=speed_paired_16bit_new PQ_BLOCKS=3 PQ_CORES=0,2,4,6 PQ_THREADS=4 \
  python3 scripts/local/paired_session.py gemma1b_16bit_new
RT=$PQ_ROOT/src/runtime-gemma-3-1b-it-qnm-16bit/chat_runtime_int16_split4.py
awk '/^[A-Z]/{keep=($2 ~ /^wiki-/)} keep' $PQ_ROOT/data/bench/gemma.items > wiki.items
for m in avx2 int4 vnni-int8; do
  $PQ_ROOT/.venv/bin/python scripts/local/bench/score_gemma.py v2_$m softmax \
    $PQ_ROOT/models/gemma-3-1b-it-qnm-16bit $RT wiki.items 4 > $PQ_ROOT/results/bench/gemma1b__QNM_16bit_new_$m.txt
done
$PQ_ROOT/.venv/bin/python scripts/local/bench/summarize_new_script.py
```

Sebelum menjalankan perintah ini, export `PQ_ROOT`. Mode `vnni-int8` membutuhkan CPU dengan AVX-VNNI. Di CPU lain,
`int8_without_vnni.py` membuat kernel pengganti dengan hasil hitung yang sama. Kernel itu hanya untuk mengukur kualitas.

## Hasil

Hasil mentah ada di `$PQ_ROOT/results/`:

- `speed_paired/`, kecepatan per run dengan `PQ_BUSY=1`. Hasil yang kami terbitkan berasal dari sini
- `speed_local/`, kecepatan per run tanpa `PQ_BUSY`
- `omp_ablation/speed_session.json`, ablasi `OMP_WAIT_POLICY`
- `ppl_local.json` dan `ppl_local_logs/`, perplexity per model dan per jendela serta perbandingan
  jumlah token dari tokenizer llama.cpp dan tokenizer HF
- `qnm_vs_q4_0_bytes_lfm3.json`, perbandingan blok QNM q4m dan Q4_0
- `quantize_*.log`, log pembuatan file Q4_0 pure dan GGUF mirror

Script menyimpan file GGUF mirror di folder yang sama dengan GGUF 16-bit, misalnya
`gemma-3-270m-it-Q4_0-mirror-qnm4bit.gguf`, `gemma-3-270m-it-Q4_0-mirror-qnm4bit2m.gguf`,
dan `gemma-3-1b-it-Q4_0-mirror-qnm4bit.gguf`. Setiap file memiliki catatan `.json` berisi
jumlah tensor yang di-mirror, nama yang tidak terpetakan, serta byte dan bpw kedua file.

Hasil yang masuk repo:

- `data/local_results.json`
- `docs/LOCAL_RERUN.md`
- `charts/local_00_ringkasan.png`, `charts/local_06_cara_uji.png`, `charts/local_01_speed.png`, `charts/local_02_ppl.png`, `charts/local_03_mirip.png`, `charts/local_04_hellaswag.png`, dan `charts/local_05_speed_arm.png` jika ada data ARM
- blok di `README.md` di antara penanda `LOCAL_RERUN:START` dan `LOCAL_RERUN:END`

Script menulis semua path di hasil secara relatif atau sebagai `$PQ_ROOT`. Script juga menghapus path pribadi,
nama pengguna, dan nama host dari log.

## Aturan agar uji ini adil

- Script mengukur kedua format secara bergantian di mesin yang sama. `taskset` mengunci setiap proses ke satu
  CPU logis per core, dengan default 6 core. Semua runtime memakai jumlah thread yang sama. Di WSL2, `taskset`
  memilih CPU virtual (vCPU), jadi satu CPU per core fisik tidak terjamin.
- Dengan `PQ_BUSY=1`, urutan di setiap blok bolak-balik (A B C C B A). Hasilnya adalah median rasio dari 6 blok
  bersih. Tanpa `PQ_BUSY=1`, script menjalankan 4 ronde dengan urutan ABBA. Tidak ada varian yang lebih sering
  berjalan lebih dulu.
- Kami memakai 3 prompt, dan setiap prompt menghasilkan 64 token baru. Temperature-nya 0 dan konteksnya 512. Kecepatan decode berasal
  dari timer runtime itu sendiri. Kami menghitung waktu memilih kata untuk kedua runtime.
- Setiap format berjalan di runtime aslinya. QNM berjalan di runtime PokDarTIK dan GGUF berjalan di llama.cpp.
- Script tidak mengubah `OMP_WAIT_POLICY`. Uji awal kami memakai `passive`, dan setting itu memperlambat
  llama.cpp. Uji kecil di setiap run mencatat besar pengaruhnya.
- Kami juga menguji QNM LFM3 dengan setting cepat `QNM_CHAT_ACT=q8` dan `QNM_CHAT_HUGEPAGE=1`,
  secara terpisah dan bersama. Pasangan utama memakai varian
  QNM yang paling cepat. `QNM_CHAT_ACT=q8` mengubah perhitungan, jadi kami mengukur perplexity-nya sendiri.
- Kami menguji QNM Gemma 4-bit dengan attention dr9 default dan opsi softmax dari runtime-nya.
- QNM Gemma-1B 16-bit memakai `chat_runtime_int16_split4_only.py` dalam dua mode. Setiap mode memiliki perplexity sendiri.
  - Mode default mengubah weight ke int4 saat memuat model. Kami mengujinya dengan attention dr9 dan softmax.
  - Mode bf16 menghitung dengan 16-bit. Kami mengukur kecepatannya dengan softmax, dan kualitasnya dengan dr9 dan
    softmax.
- Repo yang sama memiliki script kedua dengan kernel C sendiri, `chat_runtime_int16_split4.py`. Mode default-nya membutuhkan CPU
  dengan AVX-VNNI. Kami menguji script itu secara terpisah. Caranya ada di bagian [Script QNM 16-bit yang kedua](#script-qnm-16-bit-yang-kedua).
- Untuk Gemma 4-bit, GGUF utama adalah GGUF mirror dengan presisi per tensor yang sama
  dengan file QNM. Untuk LFM3, GGUF utama adalah Q4_0 `--pure` yang setara ukuran. Jika
  file itu belum ada, script memakai file cadangan dan mencatatnya di laporan.
- GGUF Gemma-1B 16-bit tersedia dalam F16 dan BF16 dengan weight yang sama. Script memilih file yang
  lebih cepat di mesin itu. Di laptop kami, pilihannya BF16, dan di mesin ARM pilihannya F16. Pasangan `gemma1b_16bit_bf16gguf` adalah sesi terpisah untuk uji ini.
- Acuan perplexity adalah GGUF BF16 atau F16 dari keluarga model yang sama. Acuan itu berjalan di llama.cpp
  pada 4 jendela `[BOS] + 512` token WikiText-2 yang sama.
- Laporan mencatat ukuran file dan bpw setiap varian.
