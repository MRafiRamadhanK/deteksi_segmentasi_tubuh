# Tabel Evaluasi Kuantitatif Bertahap — YOLO26s-seg + Cabang A

- Total Motor Diuji: **84** (SEIN OFF=40, KIRI=26, KANAN=18)

| Tahap | Konfigurasi | Accuracy (%) | Macro-F1 (%) | Precision (%) | Recall (%) | Delta F1 | Cumu Delta F1 | FP Sein | Salah Sisi |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Baseline: YOLO26s-seg (Deteksi Mentah + Titik Tengah Bbox) | 84.52 | 80.05 | 80.06 | 80.48 | 0.00 | 0.00 | 0 | 13 |
| 2 | YOLO26s-seg + Sumbu Simetri Lampu Rem | 100.00 | 100.00 | 100.00 | 100.00 | +19.95 | +19.95 | 0 | 0 |
| 3 | YOLO26s-seg + Sumbu Simetri Lampu Rem + Filter Spasial ROI | 96.43 | 96.18 | 97.67 | 95.01 | -3.82 | +16.14 | 0 | 0 |
| 4 | YOLO26s-seg + Sumbu Simetri Lampu Rem + Filter Spasial ROI + Verifikasi Fotometrik HSV Core Hotspot (Full Cabang A) | 98.81 | 98.93 | 99.19 | 98.72 | +2.75 | +18.89 | 0 | 0 |