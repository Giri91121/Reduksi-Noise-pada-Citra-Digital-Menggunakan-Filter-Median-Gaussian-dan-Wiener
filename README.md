# Proyek Visi Komputer: Reduksi Noise pada Citra
**Mata Kuliah:** Visi Komputer — Semester Akhir 2025/2026

## Deskripsi
Proyek ini membandingkan tiga metode klasik untuk mereduksi noise pada citra digital:
- **Filter Median** — efektif untuk Salt-and-Pepper noise
- **Filter Gaussian** — melembutkan Gaussian noise
- **Filter Wiener** — mempertahankan tepi sekaligus mereduksi noise

Implementasi **tanpa OpenCV** dan **tanpa Deep Learning**, menggunakan NumPy murni
untuk konvolusi dan median filter.

---

## Struktur Proyek
```
project/
├── main.py           # Kode utama (filter, metrik, visualisasi)
├── test_image.png    # Citra uji (bisa diganti citra sendiri)
├── README.md         # Dokumentasi ini
└── output/           # Hasil eksperimen (dibuat otomatis)
    ├── original.png
    ├── noisy_gaussian.png
    ├── noisy_saltpepper.png
    ├── comparison_gaussian.png
    └── comparison_saltpepper.png
```

---

## Instalasi Dependensi

```bash
pip install numpy scipy matplotlib Pillow
```

> **Catatan:** Tidak menggunakan OpenCV, TensorFlow, PyTorch, atau Keras.

---

## Cara Menjalankan

### 1. Menggunakan citra sendiri
Letakkan file gambar (`.png` / `.jpg`) di folder yang sama dengan `main.py`,
lalu ganti nama menjadi `test_image.png`.

### 2. Jalankan program
```bash
python main.py
```

Program akan:
1. Menambahkan Gaussian noise dan Salt-and-Pepper noise ke citra
2. Menerapkan ketiga filter
3. Menghitung MSE, PSNR, dan SNR
4. Menyimpan semua hasil ke folder `output/`

---

## Metrik Evaluasi

| Metrik | Keterangan |
|--------|------------|
| **MSE** | Mean Squared Error — semakin kecil semakin baik |
| **PSNR** | Peak Signal-to-Noise Ratio (dB) — semakin tinggi semakin baik |
| **SNR** | Signal-to-Noise Ratio (dB) — semakin tinggi semakin baik |

---

## Algoritma yang Digunakan

### Filter Median (Manual)
- Tidak menggunakan fungsi median dari library image processing
- Kernel sliding window dengan padding refleksi
- Kompleksitas: O(H × W × k²)

### Filter Gaussian (Manual)
- Kernel Gaussian dibuat dari formula matematika
- Konvolusi 2D diimplementasikan manual dengan NumPy
- Parameter: ukuran kernel dan σ (sigma)

### Filter Wiener
- Menggunakan `scipy.signal.wiener` (bukan OpenCV)
- Filter adaptif berbasis statistik lokal
- Mempertahankan tepi lebih baik dari Gaussian

---

## Contoh Output
Setelah dijalankan, folder `output/` berisi:
- Citra asli, citra bernoisy, dan citra hasil setiap filter
- Plot perbandingan dengan histogram untuk setiap jenis noise
- Tabel metrik dicetak di terminal

---

## Lingkungan Pengembangan
- Python 3.10+
- numpy >= 1.24
- scipy >= 1.10
- matplotlib >= 3.7
- Pillow >= 9.0
