# Deteksi Tingkat Keparahan Jerawat dari Foto Wajah

Aplikasi web berbasis AI yang menganalisis foto wajah, menandai lokasi dan jenis jerawat, lalu memperkirakan tingkat keparahannya.

### [Coba aplikasinya di sini](https://deteksi-jerawat.streamlit.app)

Tidak perlu instalasi. Jika aplikasi sedang tidur, klik tombol untuk membangunkannya dan tunggu sebentar.

Proyek ini adalah skripsi saya, **Ghani Fauzan**, di Program Studi Informatika, Universitas Pembangunan Nasional "Veteran" Jawa Timur (2026).

> **In English:** An AI web app that analyzes a face photo, locates and classifies acne lesions, and estimates acne severity. [Try the live demo](https://deteksi-jerawat.streamlit.app). Built with PyTorch and Streamlit as my undergraduate thesis. The [full report](laporan/skripsi-ghani-fauzan-en.pdf) is in English.

## Ringkasan

| | |
|---|---|
| **Masalah** | Banyak orang belum memahami jenis dan tingkat keparahan jerawatnya. |
| **Solusi** | Aplikasi yang memberi gambaran awal dari sebuah foto wajah. |
| **Data** | 1.635 foto wajah, dianotasi dengan pendampingan dokter. |
| **Hasil** | Model terbaik menebak kategori keparahan dengan benar pada sekitar 65% data uji. |
| **Teknologi** | Python, PyTorch, OpenCV, Streamlit, Google Colab |

## Cara kerja

```mermaid
flowchart LR
    A[Foto wajah] --> B[Kenali area wajah<br/>PSPNet]
    B --> C[Tandai jerawat<br/>UNet++]
    C --> D[Hitung skor<br/>GAGS]
    D --> E[Tingkat keparahan]
```

1. **Mengenali area wajah.** Model PSPNet membagi wajah menjadi dahi, pipi, hidung, dan dagu.
2. **Menandai jerawat.** Model UNet++ mencari empat jenis jerawat: komedo, papula, pustula, dan nodul.
3. **Menghitung skor.** Lokasi, jenis, dan luas jerawat digabung menjadi skor berdasarkan Global Acne Grading System (GAGS).
4. **Menampilkan hasil.** Aplikasi menunjukkan jenis jerawat, skor, dan kategori: Mild, Moderate, Severe, atau Very Severe.

## Yang saya kerjakan

- Mengumpulkan data primer dan menyiapkannya bersama dataset publik ACNE04.
- Melatih dua model deep learning untuk segmentasi gambar.
- Membandingkan metode preprocessing, optimizer, learning rate, dan jumlah epoch.
- Menguji model pada tiga skenario data untuk memilih yang terbaik.
- Membangun aplikasi web yang menjalankan kedua model.

## Hasil

Tiga skenario diuji untuk melihat pengaruh data terhadap kemampuan model:

| Skenario | Data latih | Data uji | Akurasi kategori | Macro F1 |
|---|---|---|---|---|
| 1 | Dataset publik | Dataset publik | 56,6% | 0,243 |
| 2 | Dataset publik | Data primer | 38,0% | 0,191 |
| **3** | **Gabungan** | **Gabungan** | **65,5%** | **0,299** |

**Temuan utama:** model yang hanya dilatih dengan dataset publik menurun saat diuji pada data primer. Skenario dengan data gabungan memberi hasil terbaik.

<details>
<summary>Detail teknis model terbaik (Skenario 3)</summary>

| Model | Tugas | mDice | mPA |
|---|---|---|---|
| PSPNet | Mengenali area wajah | 0,8808 | 0,9413 |
| UNet++ | Menandai jerawat | 0,5179 | 0,5747 |

- **mDice** mengukur seberapa tepat area tebakan model menutupi area sebenarnya. Nilai 1 berarti sempurna.
- **mPA** adalah rata-rata proporsi piksel yang ditebak benar di setiap kelas.
- **Macro F1** memberi bobot yang sama untuk setiap kategori, termasuk kategori yang datanya sedikit.

</details>

## Keterbatasan

- Aplikasi ini adalah alat analisis awal, **bukan pengganti diagnosis dokter**.
- Model sudah baik mengenali area wajah, tetapi masih kesulitan menandai jerawat yang kecil, terutama papula.
- Macro F1 masih rendah karena jumlah data tiap kategori tidak seimbang, dan data uji tidak memiliki contoh Very Severe.

## Isi repositori

| Lokasi | Isi |
|---|---|
| [`laporan/`](laporan/) | Laporan skripsi versi publik, berbahasa Inggris |
| [`app.py`](app.py) | Program utama aplikasi web |
| [`models/`](models/) | Kode dan bobot kedua model |
| [`utils/`](utils/) | Pengolahan gambar, perhitungan skor, dan visualisasi |
| [`notebooks/`](notebooks/) | Proses pelatihan, eksperimen, dan evaluasi model |

Baru pertama kali melihat proyek ini? Mulai dari abstrak dan Bab IV di [laporan](laporan/skripsi-ghani-fauzan-en.pdf).

## Menjalankan aplikasi

Memerlukan Python 3.12 dan [Git LFS](https://git-lfs.com). Setelah repositori di-clone, jalankan dari dalam foldernya:

```bash
git lfs pull
pip install -r requirements.txt
streamlit run app.py
```

Notebook dibuat untuk Google Colab dan memerlukan dataset yang tidak disertakan di sini.

## Privasi data

Foto wajah di laporan dan notebook disembunyikan untuk melindungi privasi responden. Lembar pengesahan dan pernyataan keaslian tidak disertakan, dan dataset tidak dibagikan.
