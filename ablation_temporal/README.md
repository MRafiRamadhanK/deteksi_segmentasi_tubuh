# Validasi Kuantitatif Bertahap — Sistem Deteksi False Turn Signal

Folder ini terbagi menjadi 2 tahap validasi kuantitatif sesuai arahan pembimbing:

---

## 1. Validasi 1 — `YOLO26s-seg` + Cabang A (`quantitative_cabangA/`)
Evaluasi bertahap pada dataset citra Roboflow (`84` motor: `40 SEIN OFF`, `26 SEIN KIRI ON`, `18 SEIN KANAN ON`) menggunakan [validasi_cabang_a_colab.ipynb](../../validasi_cabang_a_colab.ipynb):
- `Baseline: YOLO26s-seg (Deteksi Mentah + Titik Tengah Bbox)`
- `YOLO26s-seg + Sumbu Simetri Lampu Rem`
- `YOLO26s-seg + Sumbu Simetri Lampu Rem + Filter Spasial ROI`
- `YOLO26s-seg + Sumbu Simetri Lampu Rem + Filter Spasial ROI + Verifikasi Fotometrik HSV Core Hotspot (Full Cabang A)`

---

## 2. Validasi 2 — `YOLO26s-seg` + Tracker + IPM + `SpatioTemporalManeuverNet` (`validasi_cabangB/`)

### 4 Tahap Aditif yang Dibandingkan
1. `Baseline: YOLO26s-seg + Multi-Object Tracker + IPM Kinematics` *(aturan kinematika IPM statis, tanpa jaringan neural)*
2. `YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN`
3. `YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN + BiGRU`
4. `YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN + BiGRU + Self-Attention (Full SpatioTemporalManeuverNet)`

### Langkah 1 — Training Ulang Transparan (`train_cabangB_models.py`)
Jalankan dari root workspace (`deteksi_segmentasi_tubuh`) di Windows PowerShell:

```powershell
python ablation_temporal\validasi_cabangB\train_cabangB_models.py
```

*(Opsional: tambah `--epochs 60` atau `--rebuild-dataset` bila ingin mengekstrak ulang dataset dari awal.)*

**Output yang dihasilkan di `ablation_temporal/validasi_cabangB/`:**
- `dataset/seq_dataset_cabangB.npz` & `dataset/dataset_summary.json` — rincian jumlah sekuens dari video nyata `videodataset/` & *curriculum* IPM, beserta split `train/val` per track ID.
- `weights/02_tcn.pt`, `weights/03_tcn_bigru.pt`, `weights/04_full_spatiotemporal.pt` — bobot hasil training seragam & adil.
- `training_logs/training_config.json`, `training_history_per_epoch.csv`, `training_summary.csv`, `training_summary.md`, dan `training_curves_300dpi.png`.

### Langkah 2 — Anotasi Ground Truth Interval Adil (`gt_interval_labeler.py`)
Jalankan web lokal *blind* untuk memberi label kenyataan pada titik interval sistematis (default tiap `60` frame terproses / ~2 detik di `videodataset/short/`):

```powershell
python ablation_temporal\validasi_cabangB\gt_interval_labeler.py --step 60
```
*(Gunakan `--step 30` bila ingin interval tiap ~1 detik.)* Buka browser di `http://127.0.0.1:5200`, putar klip 2 detik sebelum frame target, klik `Sein Nyata` + `Manuver Nyata` per motor, lalu klik **Simpan & Lanjut**. Hasil tersimpan di `ablation_temporal/validasi_cabangB/gt_short_labels.csv`.

### Langkah 3 — Evaluasi Kuantitatif 4 Tahap Aditif (`eval_cabangB_quant.py`)
Setelah `gt_short_labels.csv` terisi, jalankan:

```powershell
python ablation_temporal\validasi_cabangB\eval_cabangB_quant.py
```

**Output di `ablation_temporal/validasi_cabangB/outputs/`:**
- `tabel_ablation_maneuver_3cls.csv`, `tabel_ablation_end2end.csv`, `breakdown_real_vs_ai.csv`, `tabel_ablation_cabangB.md`
- `chart_ablation_cabangB_maneuver_300dpi.png`, `chart_ablation_cabangB_end2end_300dpi.png`, `confusion_matrix_cabangB_300dpi.png`

