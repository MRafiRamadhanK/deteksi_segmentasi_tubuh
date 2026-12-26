# Hasil Validasi 2 — Evaluasi Kuantitatif Bertahap (Cabang B)

- Total Sampel GT Aktif: **83** motor dari **14** video
- Waktu Evaluasi: **927.4 dtk**

## 1. Tabel Aditif Klasifikasi Manuver (3 Kelas: Lurus / Belok Kiri / Belok Kanan)

| Tahap | Konfigurasi | Params | Accuracy (%) | Macro-F1 (%) | Delta F1 | Cumu Delta F1 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Baseline: YOLO26s-seg + Multi-Object Tracker + IPM Kinematics | 0 | 81.93 | 64.35 | 0.00 | 0.00 |
| 2 | YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN | 18,195 | 77.11 | 69.57 | +5.22 | +5.22 |
| 3 | YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN + BiGRU | 48,723 | 79.52 | 71.93 | +2.36 | +7.58 |
| 4 | YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN + BiGRU + Self-Attention (Full SpatioTemporalManeuverNet) | 53,427 | 79.52 | 71.86 | -0.08 | +7.50 |

## 2. Tabel Aditif End-to-End False Turn Signal

| Tahap | Konfigurasi | Binary F1 (%) | Delta Bin F1 | Cumu Delta Bin F1 | 7-Cls Macro-F1 (%) | TP | TN | FP | FN |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Baseline: YOLO26s-seg + Multi-Object Tracker + IPM Kinematics | 88.68 | 0.00 | 0.00 | 57.39 | 47 | 24 | 6 | 6 |
| 2 | YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN | 84.91 | -3.77 | -3.77 | 61.56 | 45 | 22 | 8 | 8 |
| 3 | YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN + BiGRU | 85.71 | +0.81 | -2.96 | 63.36 | 45 | 23 | 7 | 8 |
| 4 | YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN + BiGRU + Self-Attention (Full SpatioTemporalManeuverNet) | 84.91 | -0.81 | -3.77 | 64.10 | 45 | 22 | 8 | 8 |
