# Ringkasan Training Ulang Validasi 2 (Cabang B)

- **Dataset:** Total `9776` sekuens (Real=`3630`, Curriculum=`2880`)
- **Split (per track ID):** Train=`7022`, Val=`2754`
- **Hiperparameter:** `50` epoch, batch `64`, `AdamW(lr=0.0015, wd=0.0001)`, `CosineAnnealingLR`, `seed=42`

| Tahap | Konfigurasi | Params | Best Epoch | Val Acc (%) | Val Macro-F1 (%) | Latensi (ms) |
|---:|---|---:|:---:|---:|---:|---:|
| 1 | Baseline: YOLO26s-seg + Multi-Object Tracker + IPM Kinematics | 0 | - | 85.04 | 70.25 | 0.311 |
| 2 | YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN | 18,195 | 18/50 | 98.51 | 97.59 | 0.820 |
| 3 | YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN + BiGRU | 48,723 | 30/50 | 98.47 | 97.52 | 0.975 |
| 4 | YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN + BiGRU + Self-Attention (Full SpatioTemporalManeuverNet) | 53,427 | 21/50 | 98.47 | 97.51 | 1.152 |
