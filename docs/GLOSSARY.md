# Daftar istilah

| Istilah | Arti |
|---|---|
| Weight | angka-angka di dalam model yang menentukan jawabannya |
| Kuantisasi | cara mengecilkan model dengan menyimpan weight dalam bit yang lebih sedikit, agar file lebih kecil dan model lebih cepat |
| Model asli | model 16-bit sebelum dikuantisasi, yang kami pakai sebagai acuan |
| QNM | format file model buatan PokDarTIK (WiTi4Bit) |
| GGUF | format model yang dipakai `llama.cpp`. Q4_0, Q8_0, F16, dan BF16 adalah variannya |
| GGUF mirror | GGUF yang kami buat agar presisi tiap tensornya sama dengan file QNM |
| Runtime | program yang menjalankan model. QNM di runtime PokDarTIK, GGUF di `llama.cpp` |
| bpw | rata-rata bit per weight. Makin kecil, filenya makin kecil |
| Token | potongan kata yang dibaca dan ditulis model |
| Token per detik | kecepatan menulis. Makin besar makin cepat |
| Perplexity (PPL) | metric untuk confusion model saat memprediksi token berikutnya. Makin kecil makin bagus |
| Fold perplexity | perplexity dibagi perplexity model asli. 1,00 berarti sama dengan model asli |
| Top-1 agreement | persentase prediksi token teratas yang sama dengan model asli. Makin tinggi makin bagus |
| HellaSwag | benchmark pilihan ganda, memilih kelanjutan cerita yang paling masuk akal |
| WikiText-2 | kumpulan teks Wikipedia yang umum dipakai untuk menguji model bahasa |
| Rentang 95% | perkiraan batas bawah dan atas suatu selisih. Jika rentangnya melewati nol, selisihnya belum pasti |
| Blok | satu putaran uji kecepatan, kedua format bergantian. Hasil akhirnya median semua blok bersih |
| Core dipatok | program dikunci ke core CPU tertentu agar kedua format memakai core yang sama |
| dr9, softmax | dua cara runtime QNM menghitung attention. softmax lebih cepat di laptop |
| Mode int4, bf16 | dua cara runtime QNM menjalankan file 16-bit. int4 lebih cepat, top-1 agreement bf16 lebih tinggi |
