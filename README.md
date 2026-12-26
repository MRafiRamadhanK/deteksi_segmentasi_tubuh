# Deteksi False Turn Signal Sepeda Motor

> **Berbasis Two-Stage Spatial-Photometric Vision (`YOLO26s-seg`–HSV) & Ground-Plane Kinematics (IPM)**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![YOLO26s-seg](https://img.shields.io/badge/Detector-YOLO26s--seg-00A8E8)
![TensorRT](https://img.shields.io/badge/TensorRT-FP32%20384%C3%97960-76B900?logo=nvidia&logoColor=white)
![Flask](https://img.shields.io/badge/Web%20App-Flask%20MJPEG-000000?logo=flask&logoColor=white)
![Sensor](https://img.shields.io/badge/Sensor-Pure%20Monocular%20Camera--Only-0F766E)

**Penelitian Skripsi** — Program Studi Teknologi Informasi, Fakultas Teknik, Universitas Muhammadiyah Yogyakarta (UMY)

- **Penulis:** Muhammad Rafi Ramadhan Kartika (`20230140138`)
- **Dosen Pembimbing:** Muhammad Abdul Haq, S.Tr.T., M.Eng., Ph.D.

---

## Ringkasan Sistem

Sistem ini dirancang untuk mendeteksi **sinyal belok palsu (*false turn signal*)** sepeda motor—seperti pengendara yang lupa mematikan lampu sein saat melaju lurus, berbelok ke arah berlawanan dengan lampu sein aktif, maupun berbelok tanpa menyalakan sein—hanya menggunakan **kamera monokular tunggal (*pure monocular camera-only*)** tanpa sensor LiDAR, radar, atau komunikasi V2X.

### Fitur Utama

- **Deteksi & Segmentasi 3 Kelas (`YOLO26s-seg`):** Mendeteksi instans `motor`, `brake_light_motor`, dan `turn_signal_on` menggunakan akselerasi TensorRT FP32 (`384×960`) dengan *fallback* otomatis ke PyTorch (`.pt`).
- **Cabang A — *Spatial-Photometric Vision*:**
  - **Sumbu Simetri Lampu Rem:** Menentukan posisi sein kiri/kanan relatif terhadap pusat lampu rem 3D, bukan titik tengah kotak pembatas bodi motor.
  - **Filter Spasial ROI & Confidence:** Membatasi kandidat lampu sein di zona sayap spakbor (*fender wing ROI*).
  - **Verifikasi *HSV Core Hotspot*:** Menyaring emisi lampu sein asli dari pantulan terik sinar matahari (*sun glare*) dan bias cahaya lampu rem merah.
- **Cabang B — *Ground-Plane Kinematics & Temporal*:**
  - **Multi-Object Tracker + `AutoHorizonCalibrator`:** Melacak identitas lintas frame dan mengestimasi garis horizon secara adaptif.
  - ***Inverse Perspective Mapping* (IPM) & Kompensasi *Ego-Motion*:** Mengukur pergeseran lateral bidang tanah bebas *looming effect*, dilengkapi `BackgroundEgoFlow` dan mitigasi *close-cam pursuit / bottom-clip*.
  - **`SpatioTemporalManeuverNet` (`53.427` parameter):** Jaringan klasifikasi manuver 3 kelas (`Lurus`, `Belok Kiri`, `Belok Kanan`) dari jendela riwayat 20 frame.
- ***Decision State Machine* (7 Status Keamanan):** Menggabungkan keluaran Cabang A dan Cabang B menjadi `VALID_KIRI`, `VALID_KANAN`, `BAHAYA_KIRI_KANAN`, `BAHAYA_KANAN_KIRI`, `ANOMALI_LUPA_MATI`, `BELOK_TANPA_SEIN`, dan `NORMAL_LURUS`.
- **Antarmuka Web Flask & Mode Desktop:** Mendukung *Live Kamera USB*, *Putar Video / Dataset* (stride adaptif ≥ 45 FPS), *Analisis Foto Tunggal*, Radar Minimap BEV, perekaman MP4, dan pengambilan *snapshot*.

---

## Arsitektur Sistem

```mermaid
flowchart LR
    IN["Input Kamera Monokular\n(Live USB / Video / Foto)"] --> YOLO["YOLO26s-seg\n(motor, brake_light_motor, turn_signal_on)"]

    subgraph A["Cabang A: Spatial-Photometric Vision"]
        direction TB
        A1["Sumbu Simetri Lampu Rem"] --> A2["Filter Spasial Fender Wing ROI"] --> A3["Verifikasi Fotometrik HSV Core Hotspot"]
    end

    subgraph B["Cabang B: Ground-Plane Kinematics & Temporal"]
        direction TB
        B1["Multi-Object Tracker & AutoHorizonCalibrator"] --> B2["Proyeksi IPM + BackgroundEgoFlow"] --> B3["SpatioTemporalManeuverNet\n(1D-TCN + 1-Layer BiGRU + Self-Attention)"]
    end

    YOLO --> A1
    YOLO --> B1
    A3 --> DSM["Decision State Machine\n(7 Status Keamanan)"]
    B3 --> DSM
    DSM --> OUT["Overlay HUD, Radar Minimap BEV\n& Flask Web App / OpenCV Desktop"]
```

### Spesifikasi `SpatioTemporalManeuverNet`

Mengacu pada implementasi aktual di [`main_track_c_bev_ipm.py`](main_track_c_bev_ipm.py) (`class SpatioTemporalManeuverNet`, baris 594–637):

| Komponen | Spesifikasi Lapisan | Dimensi Keluaran |
| :--- | :--- | :---: |
| **Input** | Tensor fitur kinematika ternormalisasi (20 frame × 10 fitur) | `(B, 20, 10)` |
| **Feature Stem** | `Conv1d(10 -> 48, k=3, p=1) + GroupNorm(8) + GELU` | `(B, 48, 20)` |
| **Temporal Conv** | `1x DilatedTCNBlock(hidden=48, dilation=2, dropout=0.10)` | `(B, 48, 20)` |
| **Recurrent** | `1-Layer BiGRU(input=48, hidden=48, bidirectional=True)` | `(B, 20, 96)` |
| **Pooling** | `Self-Attention Pooling (Linear(96 -> 48) + Tanh + Linear(48 -> 1) + Softmax)` | `(B, 96)` |
| **Classifier Head** | `Linear(96 -> 48) + GELU + Dropout(0.15) + Linear(48 -> 3)` *(tanpa `LayerNorm`)* | `(B, 3)` |
| **Total Parameter** | **`53.427` parameter** *(~`0,21 MB` FP32)* | — |

---

## Hasil Validasi & Studi Ablasi (3 Jalur, 4 Tahap Aditif)

### 1. Validasi Cabang A — *Spatial-Photometric Vision*

Evaluasi bertahap pada korpus penuh Roboflow v7 (**`full_237`**, `237` gambar, `332` motor: `200` SEIN OFF, `67` KANAN, `65` KIRI):

| Tahap | Konfigurasi | Accuracy (%) | Macro-F1 (%) | Δ F1 | FP Sein | Salah Sisi |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | Baseline: `YOLO26s-seg` (Deteksi Mentah + Titik Tengah Bbox) | 86.14 | 78.68 | — | 8 | 38 |
| 2 | + Sumbu Simetri Lampu Rem | 97.59 | 97.39 | `+18.70` | 8 | **0** |
| 3 | + Filter Spasial ROI & Confidence | **98.49** | **98.33** | `+0.94` | **2** | **0** |
| 4 | + Verifikasi *HSV Core Hotspot* (Full Cabang A) | 97.29 | 96.98 | `-1.35` | 4 | **0** |

> **Catatan Pembanding (*Held-Out*):** Pada set evaluasi terpisah (`84` motor: `40` OFF, `26` KIRI, `18` KANAN), Tahap 4 justru naik dari `96.18%` (Tahap 3) menjadi **`98.93%` Macro-F1 (`+2.75`)** dengan **Accuracy `98.81%`**, **`FP = 0`**, dan **`Salah Sisi = 0`**.

![Grafik Ablasi Cabang A full_237](ablation_temporal/quantitative_cabangA/full_237/chart_ablation_full237_300dpi.png)

---

### 2. Validasi Cabang B — *SpatioTemporalManeuverNet*

> **Transparansi Data Latih Sekuens (`9.776` sekuens, `group_leakage = false`):**
> Data latih/validasi model temporal studi ablasi dipisah per ID lintasan motor (`7.022` latih / `2.754` validasi) dan terdiri atas **`3.630` sekuens** dari 6 video jalan raya nyata, **`2.880` sekuens** kurikulum kinematika, serta **`3.266` sekuens** dari **16 klip video sintetis AI generatif**. Video AI generatif **hanya** digunakan untuk melatih tiga bobot temporal studi ablasi (`02_tcn.pt`, `03_tcn_bigru.pt`, `04_full_spatiotemporal.pt`), **tidak** digunakan pada pelatihan detektor `YOLO26s-seg` (`models/best.pt`), dan **dikeluarkan 100% dari himpunan pengujian**.

- **Validasi Sekuens (`n = 2.754`):** Tahap 4 (*Full `SpatioTemporalManeuverNet`*) mencapai **Val Accuracy `98.47%`**, **Val Macro-F1 `97.51%`**, dan latensi **`1.152 ms`**.
- **Uji Kamera Nyata (3 Kelas Manuver):** Dievaluasi secara eksklusif pada **14 video kamera nyata** (`videodataset/short/`: 11 siang, 3 malam), **74 titik sampling interval 60 frame**, dengan **`83` motor aktif** hasil anotasi tertutup (*blind labeling*):

| Tahap | Konfigurasi | Params | Accuracy (%) | Macro-F1 (%) | Δ F1 | Kumulatif Δ F1 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | Baseline: `YOLO26s-seg` + Tracker + IPM Kinematics | 0 | **81.93** | 64.35 | — | — |
| 2 | + `1D-TCN` | 18,195 | 77.11 | 69.57 | `+5.22` | `+5.22` |
| 3 | + `1D-TCN` + `BiGRU` | 48,723 | 79.52 | **71.93** | `+2.36` | `+7.58` |
| 4 | + `1D-TCN` + `BiGRU` + `Self-Attention` (Full) | 53,427 | 79.52 | 71.86 | `-0.08` | **`+7.50`** |

Pada subset rekaman **malam hari**, penambahan modul temporal penuh meningkatkan Macro-F1 manuver secara signifikan (**`+29.47%`** terhadap baseline IPM).

![Grafik Ablasi Cabang B Manuver](ablation_temporal/validasi_cabangB/outputs/chart_ablation_cabangB_maneuver_300dpi.png)

---

### 3. Validasi End-to-End — 7 Kelas Status Keamanan (`n = 83` Motor Nyata)

Cabang A dikunci identik di seluruh tahap, sementara Cabang B ditambahkan secara bertahap:

| Tahap | Konfigurasi | Binary F1 (%) | 7-Class Macro-F1 (%) | Δ 7-Cls F1 | TP | TN | FP | FN |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Baseline: `YOLO26s-seg` + Tracker + IPM Kinematics | **88.68** | 57.39 | — | 47 | 24 | 6 | 6 |
| 2 | + `1D-TCN` | 84.91 | 61.56 | `+4.16` | 45 | 22 | 8 | 8 |
| 3 | + `1D-TCN` + `BiGRU` | 85.71 | 63.36 | `+1.80` | 45 | 23 | 7 | 8 |
| 4 | + `1D-TCN` + `BiGRU` + `Self-Attention` (Full) | 84.91 | **64.10** | `+0.74` (`+6.71` kum.) | 45 | 22 | 8 | 8 |

- **Akurasi Eksak 7 Kelas (Tahap 4 Full System):** **`60/83 (72.29%)`**.
- **Kepekaan Kasus Bahaya:** Recall **`100%`** pada `BAHAYA_KIRI_KANAN` (`6/6`, F1 `92.3%`) dan `BAHAYA_KANAN_KIRI` (`2/2`, F1 `66.7%`).
- **Peningkatan Malam Hari:** 7-Class Macro-F1 naik dari **`47.05% → 69.97%` (`+22.92%`)**.

![Grafik Ablasi End-to-End 7 Kelas](ablation_temporal/validasi_end_to_end/chart_ablation_cabangB_end2end_300dpi.png)

<details>
<summary><b>Lihat Confusion Matrix 7 Kelas (Stage 4 Full System)</b></summary>

![Confusion Matrix 7 Kelas Cabang B End-to-End](ablation_temporal/validasi_end_to_end/confusion_matrix_7cls_cabangB_300dpi.png)

</details>

---

## Struktur Repositori

```text
deteksi_segmentasi_tubuh/
├── main_track_c_bev_ipm.py         # Engine utama (YOLO26s-seg + HSV + IPM + SpatioTemporalManeuverNet)
├── web_app.py                      # Server Web App Flask (MJPEG, upload video/foto, live kamera, kontrol HUD)
├── requirements.txt                # Dependensi inti inferensi
├── .gitignore                      # Pengecualian bobot model, dataset, video, dan artefak besar
├── README.md
└── ablation_temporal/
    ├── README.md                   # Panduan reproduksi studi ablasi
    ├── quantitative_cabangA/       # Evaluasi Cabang A (held-out 84 motor & korpus penuh full_237)
    ├── validasi_cabangB/           # Training ulang, pelabelan GT blind, evaluasi, & log Cabang B
    └── validasi_end_to_end/        # Tabel & grafik 300 DPI hasil integrasi End-to-End 7 kelas
```

> **Catatan Folder Lokal (Diabaikan `.gitignore`):**
> Demi menjaga repositori GitHub tetap ringan, folder & berkas berikut tidak ikut diunggah: `models/` (`*.pt`, `*.engine`, `*.onnx`), `videodataset/`, `data/`, `penulisan/`, `arsip_lama/`, `ablation_temporal/validasi_end_to_end/frames/`, `ablation_temporal/validasi_cabangB/dataset/*.npz`, dan `log_frame_by_frame_cabangB.csv`.

---

## Instalasi & Persiapan Bobot Model

1. **Clone repositori & buat *virtual environment* (Windows PowerShell):**
   ```powershell
   git clone https://github.com/MRafiRamadhanK/deteksi_segmentasi_tubuh.git
   cd deteksi_segmentasi_tubuh
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Instal dependensi:**
   ```powershell
   pip install -r requirements.txt
   # Tambahan untuk Web App Flask:
   pip install flask
   # Tambahan untuk menjalankan ulang skrip studi ablasi:
   pip install scikit-learn matplotlib
   # Opsional (untuk akselerasi TensorRT .engine pada GPU NVIDIA):
   # pip install tensorrt
   ```

3. **Siapkan bobot model di folder `models/`:**
   Fungsi `resolve_default_model_path()` pada [`main_track_c_bev_ipm.py`](main_track_c_bev_ipm.py) memilih backend tercepat secara otomatis dengan urutan prioritas:
   - `models/best_rect_384x960.engine` *(prioritas utama — TensorRT FP32 rectangular)*
   - `models/best_rect_416x960.engine`
   - `models/best.engine`
   - `models/best.pt` *(fallback PyTorch)*
   - `models/jalur_b_temporal_bigru.pt` *(bobot `SpatioTemporalManeuverNet`)*

---

## Cara Menjalankan

### 1. Mode Web App Flask (Default, port `5000`)

```powershell
python web_app.py
```
Atau melalui entry point utama (otomatis membuka tab browser ke `http://127.0.0.1:5000`):
```powershell
python main_track_c_bev_ipm.py
```

Opsi tambahan yang tersedia:
```powershell
python main_track_c_bev_ipm.py --port 5050 --no-browser -c 0
```

### 2. Mode Desktop OpenCV & Ekspor Video

```powershell
# Preview desktop OpenCV
python main_track_c_bev_ipm.py --desktop --source videodataset/contoh.mp4

# Render & ekspor video tanpa membuka jendela preview
python main_track_c_bev_ipm.py --desktop --source videodataset/contoh.mp4 --save-video hasil.mp4 --no-display
```

### 3. Reproduksi Studi Ablasi

Panduan lengkap tersedia di [`ablation_temporal/README.md`](ablation_temporal/README.md). Ringkasan perintahnya:

```powershell
# Validasi 1: Cabang A (Spatial-Photometric)
python ablation_temporal\quantitative_cabangA\eval_cabang_a_local.py

# Validasi 2: Training ulang 3 model temporal Cabang B
python ablation_temporal\validasi_cabangB\train_cabangB_models.py

# Anotasi Ground Truth interval tertutup (blind labeling, default step 60 frame)
python ablation_temporal\validasi_cabangB\gt_interval_labeler.py --step 60

# Evaluasi kuantitatif 4 tahap aditif (Cabang B & End-to-End)
python ablation_temporal\validasi_cabangB\eval_cabangB_quant.py
```

---

## Spesifikasi Hardware Uji & Keterbatasan

- **Hardware Target:** NVIDIA GeForce GTX 1650 (4 GB VRAM), runtime TensorRT FP32 (`384×960`), Windows PowerShell.
- **Keterbatasan yang Didokumentasikan:**
  - Kelas `BELOK_TANPA_SEIN` belum muncul pada titik sampling sistematis interval 60 frame (`n = 0`).
  - Intensitas lampu sein yang redup di bawah terik siang hari masih memengaruhi performa kelas `VALID_KANAN` (`0/6`).
  - Penggunaan 16 klip video sintetis AI generatif membantu menyeimbangkan skenario langka pada data latih studi ablasi Cabang B, namun memiliki perbedaan domain terhadap rekaman kamera nyata (sehingga evaluasi akhir tetap bertumpu 100% pada 14 video nyata).

---

## Sitasi

```bibtex
@misc{kartika2026falseturnsignal,
  author       = {Muhammad Rafi Ramadhan Kartika},
  title        = {Deteksi False Turn Signal Sepeda Motor Berbasis Two-Stage Spatial-Photometric Vision (YOLO26s-seg--HSV) dan Ground-Plane Kinematics (IPM)},
  year         = {2026},
  howpublished = {Skripsi, Program Studi Teknologi Informasi, Fakultas Teknik, Universitas Muhammadiyah Yogyakarta},
  url          = {https://github.com/MRafiRamadhanK/deteksi_segmentasi_tubuh}
}
```
