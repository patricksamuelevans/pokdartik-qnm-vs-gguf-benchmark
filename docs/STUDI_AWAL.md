# Nemotron dan BitNet

Kami hanya menguji dua model ini di studi awal dan tidak mengulangnya. Mesinnya berbeda dan ukuran file GGUF-nya
tidak sama. Jangan bandingkan angka ini dengan [hasil utama](LOCAL_RERUN.md).

Kami mengukur kecepatan di PC x86 4 core (Core i3-8100T) dan DGX Spark ARM64 8 core. Kami menghitung perplexity dari
2.048 token WikiText-2. Makin kecil perplexity, makin bagus. Angka tebal lebih bagus.

## Nemotron 3.5 E2B

| | QNM | GGUF Q4_0 |
|---|---:|---:|
| Bit per weight | **4,56** | 5,76 |
| Perplexity | 366,1 | **290,3** |
| Token per detik, x86 | 7,8 | **12,6** |
| Token per detik, ARM | 2,9 | **5,3** |

GGUF lebih cepat dan perplexity-nya lebih bagus, tetapi filenya 26% lebih besar. Jadi, ukuran kedua file ini tidak
setara.

## BitNet 2B

| | QNM q1r | GGUF I2_S resmi | GGUF TQ2_0 |
|---|---:|---:|---:|
| Bit per weight | **3,91** | 3,94 | 3,99 |
| Perplexity | 20,05 (jalur cadangan) | tidak dapat diuji | 20,05 |
| Token per detik, x86 | 2,5 | tidak dapat diuji | **16,3** |
| Token per detik, ARM | 1,5 (jalur cadangan) | tidak valid | **14,0** |

- **QNM menyimpan weight resmi tanpa kehilangan.** Terhadap GGUF `I2_S` resmi, QNM lebih bagus karena file `I2_S`
  punya sedikit selisih weight.
- **GGUF `TQ2_0` lebih cepat** dan perplexity-nya sama. File ini buatan Synapticode, bukan file resmi. File ini
  membutuhkan perbaikan satu baris di `llama.cpp`.
- **Jalur cadangan** berarti PyTorch, karena program C QNM untuk BitNet hanya berjalan di x86.
- `llama.cpp` yang kami pakai tidak dapat memuat GGUF `I2_S` resmi.

Angka lengkap ada di [`data/studi_awal_nemotron_bitnet.json`](../data/studi_awal_nemotron_bitnet.json).
