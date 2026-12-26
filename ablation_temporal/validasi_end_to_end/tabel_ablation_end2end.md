# Hasil Validasi 3 — Evaluasi End-to-End (Cabang A + Cabang B)

- Total Sampel GT Aktif: **83** motor dari **14** video asli (`videodataset/short/`, interval sistematis 60 frame)
- Akurasi Eksak 7-Kelas (Stage 4 Full System): **60/83 (72.29%)**
- Cabang A (deteksi sein + sumbu simetri + ROI + HSV hotspot) **dikunci sama persis** di seluruh tahap 1–4, sementara Cabang B ditambah bertahap.

## 1. Tabel Aditif End-to-End (Binary & 7-Class Macro-F1)

| Tahap | Konfigurasi | Binary F1 (%) | Delta Bin F1 | Cumu Delta Bin F1 | 7-Cls Macro-F1 (%) | Delta 7Cls F1 | Cumu Delta 7Cls F1 | TP | TN | FP | FN |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Baseline: YOLO26s-seg + Multi-Object Tracker + IPM Kinematics | 88.68 | 0.0 | 0.0 | 57.39 | 0.0 | 0.0 | 47 | 24 | 6 | 6 |
| 2 | YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN | 84.91 | -3.77 | -3.77 | 61.56 | 4.16 | 4.16 | 45 | 22 | 8 | 8 |
| 3 | YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN + BiGRU | 85.71 | 0.81 | -2.96 | 63.36 | 1.8 | 5.97 | 45 | 23 | 7 | 8 |
| 4 | YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN + BiGRU + Self-Attention (Full SpatioTemporalManeuverNet) | 84.91 | -0.81 | -3.77 | 64.10 | 0.74 | 6.71 | 45 | 22 | 8 | 8 |

## 2. Rincian Per Kelas — Stage 4 Full System (Cabang A + Cabang B)

| Kelas (`verdict_7`) | Jumlah (`n`) | Precision (%) | Recall (%) | F1-Score (%) |
|---|---:|---:|---:|---:|
| `ANOMALI_LUPA_MATI` | 45 | 94.4 | 75.6 | 84.0 |
| `BAHAYA_KANAN_KIRI` | 2 | 50.0 | 100.0 | 66.7 |
| `BAHAYA_KIRI_KANAN` | 6 | 85.7 | 100.0 | 92.3 |
| `NORMAL_LURUS` | 16 | 60.0 | 75.0 | 66.7 |
| `VALID_KANAN` | 6 | 0.0 | 0.0 | 0.0 |
| `VALID_KIRI` | 8 | 75.0 | 75.0 | 75.0 |
| **Rata-rata (`Macro-F1`)** | **83** | — | — | **64.10** |

## 3. Breakdown Pencahayaan (Siang vs Malam)

| Subset | Sampel | Tahap | Binary F1 (%) | 7-Cls Macro-F1 (%) |
|---|---:|---:|---:|---:|
| SIANG | 68 | 1 | 90.91 | 63.78 |
| SIANG | 68 | 2 | 87.36 | 65.45 |
| SIANG | 68 | 3 | 88.37 | 67.61 |
| SIANG | 68 | 4 | 87.36 | 68.71 |
| MALAM | 15 | 1 | 77.78 | 47.05 |
| MALAM | 15 | 2 | 73.68 | 69.97 |
| MALAM | 15 | 3 | 73.68 | 69.97 |
| MALAM | 15 | 4 | 73.68 | 69.97 |
