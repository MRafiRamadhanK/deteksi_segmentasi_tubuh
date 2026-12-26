# Tabel Evaluasi Kuantitatif Cabang A — Korpus Penuh `data/` (237 Gambar, `models/best.pt`)

- Total Motor Diuji: **332** (Matched YOLO26s-seg: **330/332**)
- Distribusi GT: `{'SEIN OFF': np.int64(200), 'SEIN KANAN ON': np.int64(67), 'SEIN KIRI ON': np.int64(65)}`
- **Catatan Transparansi:** Mencakup seluruh split `train + valid + test` Roboflow v7 (bukan *held-out test* ulang untuk `YOLO26s-seg`, dipakai untuk membandingkan logika Tahap 1–4 pada sampel besar).

| Tahap | Konfigurasi | Accuracy (%) | Macro-F1 (%) | Precision (%) | Recall (%) | Delta F1 | Cumu Delta F1 | FP Sein | Salah Sisi | FN Sein |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Baseline: YOLO26s-seg (Deteksi Mentah + Titik Tengah Bbox) | 86.14 | 78.68 | 78.12 | 79.53 | 0.00 | 0.00 | 8 | 38 | 0 |
| 2 | YOLO26s-seg + Sumbu Simetri Lampu Rem | 97.59 | 97.39 | 96.27 | 98.67 | +18.70 | +18.70 | 8 | 0 | 0 |
| 3 | YOLO26s-seg + Sumbu Simetri Lampu Rem + Filter Spasial ROI & Conf | 98.49 | 98.33 | 98.51 | 98.16 | +0.94 | +19.65 | 2 | 0 | 3 |
| 4 | YOLO26s-seg + Sumbu Simetri Lampu Rem + Filter Spasial ROI + HSV Core Hotspot (Full Cabang A) | 97.29 | 96.98 | 97.14 | 96.83 | -1.35 | +18.30 | 4 | 0 | 5 |
