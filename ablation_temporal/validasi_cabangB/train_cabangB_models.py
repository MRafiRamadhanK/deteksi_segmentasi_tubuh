# -*- coding: utf-8 -*-
"""
Skrip Training Ulang Transparan untuk Validasi 2 (Cabang B — Poin 1b & 2):
Melatih ulang secara seragam & adil 3 varian arsitektur neural:
  - Tahap 2: YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN
  - Tahap 3: YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN + BiGRU
  - Tahap 4: YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN + BiGRU + Self-Attention (Full SpatioTemporalManeuverNet)

Serta mengevaluasi Tahap 1 (Baseline IPM Kinematics Rule) pada split validasi yang sama.

CATATAN PENTING:
  - Sumber data, rasio train/val (tanpa kebocoran track), jumlah epoch, optimizer,
    learning rate, loss function, dan log per-epoch dicatat lengkap ke folder
    `ablation_temporal/validasi_cabangB/training_logs/`.
  - Tidak mengubah `models/jalur_b_temporal_bigru.pt`, `web_app.py`, maupun `main_track_c_bev_ipm.py`.
"""
import argparse
import csv
import glob
import json
import os
import random
import sys
import time
from collections import Counter

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

CABANG_B_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(os.path.dirname(CABANG_B_DIR))
for _p in (WORKSPACE_DIR, CABANG_B_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from main_track_c_bev_ipm import (
    FEAT_DIM,
    SEQ_LEN,
    FalseTurnSignalEngine,
    resolve_default_model_path,
)
from models_cabangB import (
    CABANG_B_STAGES,
    CLASS_NAMES_3,
    build_stage_model,
    count_parameters,
)

DATASET_DIR = os.path.join(WORKSPACE_DIR, "videodataset")
OUT_DATASET_DIR = os.path.join(CABANG_B_DIR, "dataset")
OUT_WEIGHTS_DIR = os.path.join(CABANG_B_DIR, "weights")
OUT_LOGS_DIR = os.path.join(CABANG_B_DIR, "training_logs")


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


MIRROR_FLIP_INDICES = (0, 1, 2, 3, 6, 7, 9)


def mirror_sequence_and_label(seq: np.ndarray, label: int):
    """Refleksi simetri kiri-kanan eksak agar model 100% bebas bias arah."""
    m_seq = seq.copy()
    m_seq[:, MIRROR_FLIP_INDICES] *= -1.0
    if label == 1:
        m_label = 2
    elif label == 2:
        m_label = 1
    else:
        m_label = 0
    return m_seq, m_label


def teacher_margin_label(seq_np: np.ndarray, mh_end_1080: float = 100.0):
    """
    Silver-standard teacher kinematika 3D murni (tanpa input sein, anti-leakage):
      - Menggabungkan net_x_lat + isyarat intrinsik 3D (bank, yaw, W/H).
      - Meredam false turn saat menyalip cepat (dh_end) dan papasan tepi (vray_end).
      - Margin ketat: |score| >= 1.25 & mh >= 55px (1080p) untuk BELOK, |score| <= 0.48 untuk LURUS.
    """
    net_x_end = float(np.mean(seq_np[-3:, 3]))
    dh_end = float(seq_np[-1, 4])
    dv_end = float(seq_np[-1, 5])
    bank_end = float(np.mean(seq_np[-4:, 6]))
    yaw_end = float(np.mean(seq_np[-4:, 7]))
    dwh_end = float(np.mean(seq_np[-4:, 8]))
    vray_end = float(seq_np[-1, 9])

    intrinsic = 0.55 * yaw_end + 0.45 * bank_end
    if dwh_end > 0.35 and abs(intrinsic) > 0.25:
        intrinsic *= 1.25

    kin = net_x_end
    if abs(dh_end) > 0.22 and (kin * intrinsic) <= 0.08:
        kin *= 0.38
    if abs(vray_end) > 0.55 and dv_end > 0.25 and (vray_end * kin) > 0 and abs(yaw_end) < 0.25:
        kin *= 0.45

    if kin * intrinsic >= 0:
        score = kin + 0.45 * intrinsic
    else:
        score = 0.72 * kin + 0.30 * intrinsic

    if score >= 1.25 and mh_end_1080 >= 55.0:
        return 2
    if score <= -1.25 and mh_end_1080 >= 55.0:
        return 1
    if abs(score) <= 0.48:
        return 0
    return None


def label_real_trajectory(seq_np: np.ndarray, mh_end_1080: float = 100.0):
    """Alias kompatibilitas ke `teacher_margin_label`."""
    return teacher_margin_label(seq_np, mh_end_1080=mh_end_1080)


def extract_video_sequences(
    video_dir: str = DATASET_DIR,
    source_prefix: str = "real",
    max_real_per_video: int = 600,
    stride_collect: int = 3,
):
    """Mengekstrak sekuens nyata (20, 10) dari seluruh video di `video_dir`."""
    video_paths = sorted(glob.glob(os.path.join(video_dir, "*")))
    video_paths = [p for p in video_paths if os.path.splitext(p)[1].lower() in (".mp4", ".avi", ".mov", ".mkv")]
    if not video_paths:
        raise FileNotFoundError(f"Tidak ada file video ditemukan di '{video_dir}'.")

    engine = FalseTurnSignalEngine(model_path=resolve_default_model_path(), horizon_ratio=0.32)
    print(f"[EKSTRAKSI:{source_prefix.upper()}] Dir={video_dir} | Engine={engine.device.upper()} ({engine.gpu_label})")

    all_seqs, all_labels, all_groups, all_sources = [], [], [], []
    per_video_stats = {}

    for vpath in video_paths:
        vname = os.path.basename(vpath)
        engine.reset_tracking()
        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            print(f"  [SKIP] Gagal membuka {vname}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if (fps and 5 < fps < 120) else 30.0
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        proc_stride = 2 if fps >= 45.0 else 1

        v_seqs, v_labels, v_groups = [], [], []
        f_idx = 0
        proc_idx = 0

        print(f"  -> Memproses {vname} ({total_f} frame, {fps:.2f} FPS, stride={proc_stride}) ...")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if f_idx % proc_stride != 0:
                f_idx += 1
                continue

            engine.process_frame(frame, is_photo=False)
            if proc_idx >= 15 and (proc_idx % stride_collect == 0):
                # Catatan: engine.process_frame() sudah menulis ego_du_norm (termasuk fallback
                # EGO: FLOW saat crowd_n < 2) ke setiap bt.seq_steps, jadi tidak perlu
                # menghitung ulang step_ego di sini.
                for tid, tr in engine.trackers.items():
                    bt = tr.bev_tracker
                    # Hanya side-clip (tepi kiri/kanan) yang dianggap invalid untuk pelatihan.
                    # Bottom-clip tidak lagi membekukan: anchor bergeser ke lampu rem / pusat
                    # mask / pusat bbox (anchor_mode) sehingga data tetap bisa dipakai.
                    if len(bt.seq_steps) < 12 or bt.last_side_clipped:
                        continue
                    # Rekonstruksi window terbaru tanpa mengubah buffer internal engine
                    steps_list = list(bt.seq_steps)
                    if len(steps_list) < SEQ_LEN:
                        steps_list = [steps_list[0]] * (SEQ_LEN - len(steps_list)) + steps_list
                    from main_track_c_bev_ipm import build_sequence_tensor_from_window

                    seq_np = build_sequence_tensor_from_window(
                        steps_list,
                        engine.vp_calibrator.w,
                        engine.vp_calibrator.h,
                        engine.vp_calibrator.y_vp,
                    )
                    mh_end_1080 = float(steps_list[-1]["mh"]) * (1080.0 / max(1.0, float(engine.vp_calibrator.h)))
                    lbl = teacher_margin_label(seq_np, mh_end_1080=mh_end_1080)
                    if lbl is not None:
                        gid = f"{source_prefix}::{vname}::tid{tid}"
                        v_seqs.append(seq_np)
                        v_labels.append(lbl)
                        v_groups.append(gid)
                        m_seq, m_lbl = mirror_sequence_and_label(seq_np, lbl)
                        v_seqs.append(m_seq)
                        v_labels.append(m_lbl)
                        v_groups.append(gid)
            proc_idx += 1
            f_idx += 1
            if len(v_seqs) >= max_real_per_video:
                break

        cap.release()
        cls_cnt = Counter(v_labels)
        per_video_stats[vname] = {
            "total": len(v_seqs),
            "lurus": cls_cnt.get(0, 0),
            "kiri": cls_cnt.get(1, 0),
            "kanan": cls_cnt.get(2, 0),
        }
        print(
            f"     Ekstrak {len(v_seqs)} sekuens | "
            f"Lurus={cls_cnt.get(0, 0)}, Kiri={cls_cnt.get(1, 0)}, Kanan={cls_cnt.get(2, 0)}"
        )
        all_seqs.extend(v_seqs)
        all_labels.extend(v_labels)
        all_groups.extend(v_groups)
        all_sources.extend([f"{source_prefix}:{vname}"] * len(v_seqs))

    del engine
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return (
        np.asarray(all_seqs, dtype=np.float32),
        np.asarray(all_labels, dtype=np.int64),
        np.asarray(all_groups),
        np.asarray(all_sources),
        per_video_stats,
    )


def generate_ipm_curriculum_sequences(per_class: int = 900, seed: int = 42):
    """
    Kurikulum counterfactual 5 skenario hard-case (setia pada resep asli
    `main_jalur_b_temporal_dl.py` + mirror symmetry dengan group ID sama):
      - Skenario A (LURUS - Menyalip Cepat): dh/dv naik, sedikit swerve, motor tegak.
      - Skenario B (LURUS - Kamera Ego Belok / Goyangan Ego Besar): ego_du besar, motor tegak.
      - Skenario C (LURUS - Papasan Tepi Jalan): |vray| besar, dv naik, tanpa rotasi yaw.
      - Skenario D (BELOK - Pindah Lajur / Belok Simpang Standar): S-curve + bank + yaw + W/H.
      - Skenario E (BELOK - Pursuit Ikut Belok): step_du kecil, ego_du berlawanan, bank/yaw/W/H kuat.
    """
    if int(per_class) <= 0:
        print("[CURRICULUM] Dinonaktifkan (per_class=0).")
        return (
            np.zeros((0, SEQ_LEN, FEAT_DIM), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype="<U32"),
            np.zeros((0,), dtype="<U32"),
        )

    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, SEQ_LEN, dtype=np.float32)
    num_per_scenario = max(1, int(round(int(per_class) * 0.40)))
    seqs, labels, groups, sources = [], [], [], []

    def _clip_seq(s: np.ndarray) -> np.ndarray:
        s[:, 0] = np.clip(s[:, 0], -3.5, 3.5)
        s[:, 1] = np.clip(s[:, 1], -4.0, 4.0)
        s[:, 2] = np.clip(s[:, 2], -3.5, 3.5)
        s[:, 3] = np.clip(s[:, 3], -4.0, 4.0)
        s[:, 4] = np.clip(s[:, 4], -1.5, 2.5)
        s[:, 5] = np.clip(s[:, 5], -3.0, 3.0)
        s[:, 6] = np.clip(s[:, 6], -2.5, 2.5)
        s[:, 7] = np.clip(s[:, 7], -2.5, 2.5)
        s[:, 8] = np.clip(s[:, 8], -2.5, 2.5)
        s[:, 9] = np.clip(s[:, 9], -1.2, 1.2)
        return s

    def _add_with_mirror(seq_arr: np.ndarray, lbl: int, gid: str, src: str):
        s_clean = _clip_seq(seq_arr.astype(np.float32, copy=False))
        seqs.append(s_clean)
        labels.append(lbl)
        groups.append(gid)
        sources.append(src)
        m_seq, m_lbl = mirror_sequence_and_label(s_clean, lbl)
        seqs.append(m_seq)
        labels.append(m_lbl)
        groups.append(gid)
        sources.append(src)

    # Loop 1: Skenario A (Menyalip Cepat, 65%) & Skenario C (Papasan Tepi, 35%) -> LURUS
    for idx in range(num_per_scenario):
        seq = np.zeros((SEQ_LEN, FEAT_DIM), dtype=np.float32)
        is_overtake = bool(rng.random() < 0.65)
        side = float(rng.choice([-1.0, 1.0]))
        if is_overtake:
            dh = float(rng.uniform(0.30, 1.25)) * t + rng.normal(0.0, 0.04, size=SEQ_LEN)
            dv = float(rng.uniform(0.35, 1.60)) * t + rng.normal(0.0, 0.05, size=SEQ_LEN)
            vray = side * float(rng.uniform(0.20, 0.55)) + rng.normal(0.0, 0.04, size=SEQ_LEN)
            swerve_amp = side * float(rng.uniform(0.10, 0.45))
            curve = swerve_amp * np.sin(np.pi * t)
            ego_ch = rng.normal(0.0, 0.18, size=SEQ_LEN)
            net_lat = curve + rng.normal(0.0, 0.05, size=SEQ_LEN)
            cum_x = net_lat + np.cumsum(ego_ch) / 15.0
            step_du = np.diff(cum_x, prepend=cum_x[0]) * 4.5 + rng.normal(0.0, 0.08, size=SEQ_LEN)
            bank = rng.normal(0.0, 0.14, size=SEQ_LEN)
            yaw = rng.normal(0.0, 0.12, size=SEQ_LEN)
            dwh = rng.normal(0.0, 0.10, size=SEQ_LEN)
            src_name = "curr_A_overtake"
        else:
            vray = side * float(rng.uniform(0.55, 0.95)) + rng.normal(0.0, 0.04, size=SEQ_LEN)
            dv = float(rng.uniform(0.35, 1.60)) * t + rng.normal(0.0, 0.05, size=SEQ_LEN)
            dh = float(rng.uniform(0.20, 0.95)) * t + rng.normal(0.0, 0.04, size=SEQ_LEN)
            radial_leak = side * float(rng.uniform(0.15, 0.55)) * t
            ego_ch = rng.normal(0.0, 0.16, size=SEQ_LEN)
            net_lat = radial_leak + rng.normal(0.0, 0.05, size=SEQ_LEN)
            cum_x = net_lat + np.cumsum(ego_ch) / 15.0
            step_du = np.diff(cum_x, prepend=cum_x[0]) * 4.5 + rng.normal(0.0, 0.08, size=SEQ_LEN)
            bank = rng.normal(0.0, 0.12, size=SEQ_LEN)
            yaw = rng.normal(0.0, 0.10, size=SEQ_LEN)
            dwh = rng.normal(0.0, 0.08, size=SEQ_LEN)
            src_name = "curr_C_sidepass"

        seq[:, 0], seq[:, 1], seq[:, 2], seq[:, 3] = step_du, cum_x, ego_ch, net_lat
        seq[:, 4], seq[:, 5], seq[:, 6], seq[:, 7], seq[:, 8], seq[:, 9] = dh, dv, bank, yaw, dwh, vray
        _add_with_mirror(seq, 0, f"curr::AC::{idx}", src_name)

    # Loop 2: Skenario B (Kamera Ego Belok / Goyangan Ego Besar) -> LURUS
    for idx in range(num_per_scenario):
        seq = np.zeros((SEQ_LEN, FEAT_DIM), dtype=np.float32)
        side = float(rng.choice([-1.0, 1.0]))
        ego_rate = side * float(rng.uniform(0.45, 2.20))
        wave = float(rng.uniform(-0.25, 0.25)) * np.sin(2.0 * np.pi * t + float(rng.uniform(0.0, 3.14)))
        ego_ch = ego_rate + wave + rng.normal(0.0, 0.10, size=SEQ_LEN)
        residual = np.clip(rng.normal(0.0, 0.18), -0.42, 0.42) * t + rng.normal(0.0, 0.04, size=SEQ_LEN)
        step_du = ego_ch + rng.normal(0.0, 0.10, size=SEQ_LEN)
        cum_raw = np.cumsum(ego_ch) / 10.0 + residual
        dh = float(rng.uniform(-0.20, 0.25)) * t + rng.normal(0.0, 0.04, size=SEQ_LEN)
        dv = -0.5 * dh + rng.normal(0.0, 0.04, size=SEQ_LEN)
        bank = rng.normal(0.0, 0.12, size=SEQ_LEN)
        yaw = rng.normal(0.0, 0.10, size=SEQ_LEN)
        dwh = rng.normal(0.0, 0.08, size=SEQ_LEN)
        vray = rng.normal(0.0, 0.18, size=SEQ_LEN)

        seq[:, 0], seq[:, 1], seq[:, 2], seq[:, 3] = step_du, cum_raw, ego_ch, residual
        seq[:, 4], seq[:, 5], seq[:, 6], seq[:, 7], seq[:, 8], seq[:, 9] = dh, dv, bank, yaw, dwh, vray
        _add_with_mirror(seq, 0, f"curr::B::{idx}", "curr_B_egoturn")

    # Loop 3: Skenario D (Pindah Lajur / Belok Simpang Standar) -> BELOK (dimirror Kanan <-> Kiri)
    for idx in range(num_per_scenario):
        seq = np.zeros((SEQ_LEN, FEAT_DIM), dtype=np.float32)
        onset = float(rng.uniform(0.22, 0.55))
        s_raw = 1.0 / (1.0 + np.exp(-8.0 * (t - onset)))
        s_curve = (s_raw - s_raw[0]) / max(1e-5, float(s_raw[-1] - s_raw[0]))
        amp_lat = float(rng.uniform(1.35, 2.80))
        net_lat = amp_lat * s_curve + rng.normal(0.0, 0.05, size=SEQ_LEN)
        ego_ch = rng.normal(0.0, 0.25, size=SEQ_LEN)
        cum_x = net_lat + np.cumsum(ego_ch) / 15.0
        step_du = np.diff(cum_x, prepend=cum_x[0]) * 4.5 + rng.normal(0.0, 0.08, size=SEQ_LEN)
        bank = float(rng.uniform(0.45, 1.35)) * s_curve + rng.normal(0.0, 0.07, size=SEQ_LEN)
        yaw = float(rng.uniform(0.45, 1.45)) * s_curve + rng.normal(0.0, 0.07, size=SEQ_LEN)
        dwh = float(rng.uniform(0.25, 0.85)) * s_curve + rng.normal(0.0, 0.05, size=SEQ_LEN)
        dh = float(rng.uniform(-0.22, 0.45)) * t + rng.normal(0.0, 0.04, size=SEQ_LEN)
        dv = -0.6 * dh + rng.normal(0.0, 0.04, size=SEQ_LEN)
        vray = np.clip(0.25 * net_lat, -1.0, 1.0) + rng.normal(0.0, 0.04, size=SEQ_LEN)

        seq[:, 0], seq[:, 1], seq[:, 2], seq[:, 3] = step_du, cum_x, ego_ch, net_lat
        seq[:, 4], seq[:, 5], seq[:, 6], seq[:, 7], seq[:, 8], seq[:, 9] = dh, dv, bank, yaw, dwh, vray
        _add_with_mirror(seq, 2, f"curr::D::{idx}", "curr_D_turn")

    # Loop 4: Skenario E (Pursuit Ikut Belok Membuntuti Motor Depan) -> BELOK (dimirror Kanan <-> Kiri)
    for idx in range(num_per_scenario):
        seq = np.zeros((SEQ_LEN, FEAT_DIM), dtype=np.float32)
        onset = float(rng.uniform(0.18, 0.50))
        s_raw = 1.0 / (1.0 + np.exp(-7.5 * (t - onset)))
        s_curve = (s_raw - s_raw[0]) / max(1e-5, float(s_raw[-1] - s_raw[0]))
        net_lat = float(rng.uniform(0.42, 1.65)) * s_curve + rng.normal(0.0, 0.05, size=SEQ_LEN)
        ego_ch = -float(rng.uniform(0.65, 2.20)) * (0.3 + 0.7 * s_curve) + rng.normal(0.0, 0.08, size=SEQ_LEN)
        step_du = rng.normal(0.0, 0.10, size=SEQ_LEN) + 0.18 * np.diff(net_lat, prepend=net_lat[0]) * 4.5
        cum_x = rng.normal(0.0, 0.12) * t + rng.normal(0.0, 0.05, size=SEQ_LEN)
        bank = float(rng.uniform(0.65, 1.65)) * s_curve + rng.normal(0.0, 0.07, size=SEQ_LEN)
        yaw = float(rng.uniform(0.65, 1.70)) * s_curve + rng.normal(0.0, 0.07, size=SEQ_LEN)
        dwh = float(rng.uniform(0.30, 0.90)) * s_curve + rng.normal(0.0, 0.05, size=SEQ_LEN)
        dh = float(rng.uniform(-0.25, 0.35)) * t + rng.normal(0.0, 0.04, size=SEQ_LEN)
        dv = -0.5 * dh + rng.normal(0.0, 0.04, size=SEQ_LEN)
        vray = rng.normal(0.0, 0.12, size=SEQ_LEN)

        seq[:, 0], seq[:, 1], seq[:, 2], seq[:, 3] = step_du, cum_x, ego_ch, net_lat
        seq[:, 4], seq[:, 5], seq[:, 6], seq[:, 7], seq[:, 8], seq[:, 9] = dh, dv, bank, yaw, dwh, vray
        _add_with_mirror(seq, 2, f"curr::E::{idx}", "curr_E_pursuit_turn")

    c_cnt = Counter(labels)
    print(
        f"[CURRICULUM 5-SKENARIO] Total={len(seqs)} (num_per_scenario={num_per_scenario}) | "
        f"Lurus={c_cnt.get(0, 0)}, Kiri={c_cnt.get(1, 0)}, Kanan={c_cnt.get(2, 0)}"
    )

    return (
        np.asarray(seqs, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        np.asarray(groups),
        np.asarray(sources),
    )


def build_or_load_dataset(args):
    os.makedirs(OUT_DATASET_DIR, exist_ok=True)
    npz_path = os.path.join(OUT_DATASET_DIR, "seq_dataset_cabangB.npz")
    meta_path = os.path.join(OUT_DATASET_DIR, "dataset_summary.json")

    if os.path.isfile(npz_path) and not args.rebuild_dataset:
        print(f"[DATASET] Memuat dataset cache: {npz_path}")
        d = np.load(npz_path, allow_pickle=False)
        return (
            d["X_train"], d["y_train"],
            d["X_val"], d["y_val"],
            json.loads(open(meta_path, encoding="utf-8").read()) if os.path.isfile(meta_path) else {},
        )

    per_video_stats = {}
    if args.skip_real_video:
        X_real = np.zeros((0, SEQ_LEN, FEAT_DIM), dtype=np.float32)
        y_real = np.zeros((0,), dtype=np.int64)
        g_real = np.zeros((0,), dtype="<U32")
        s_real = np.zeros((0,), dtype="<U32")
    else:
        X_real, y_real, g_real, s_real, per_video_stats = extract_video_sequences(
            video_dir=DATASET_DIR,
            source_prefix="real",
            max_real_per_video=args.max_real_per_video,
            stride_collect=3,
        )

    per_ai_stats = {}
    if (not args.no_ai_videos) and args.ai_video_dir and os.path.isdir(args.ai_video_dir):
        X_ai, y_ai, g_ai, s_ai, per_ai_stats = extract_video_sequences(
            video_dir=args.ai_video_dir,
            source_prefix="ai",
            max_real_per_video=args.max_ai_per_video,
            stride_collect=2,
        )
    else:
        X_ai = np.zeros((0, SEQ_LEN, FEAT_DIM), dtype=np.float32)
        y_ai = np.zeros((0,), dtype=np.int64)
        g_ai = np.zeros((0,), dtype="<U32")
        s_ai = np.zeros((0,), dtype="<U32")

    X_curr, y_curr, g_curr, s_curr = generate_ipm_curriculum_sequences(
        per_class=args.curriculum_per_class, seed=args.seed
    )

    parts_X = [p for p in (X_real, X_ai, X_curr) if len(p) > 0]
    parts_y = [p for p in (y_real, y_ai, y_curr) if len(p) > 0]
    parts_g = [p for p in (g_real, g_ai, g_curr) if len(p) > 0]
    parts_s = [p for p in (s_real, s_ai, s_curr) if len(p) > 0]
    X_all = np.concatenate(parts_X, axis=0)
    y_all = np.concatenate(parts_y, axis=0)
    g_all = np.concatenate(parts_g, axis=0)
    s_all = np.concatenate(parts_s, axis=0)

    # Grouped split berdasarkan track ID (anti track leakage)
    rng = np.random.default_rng(args.seed)
    unique_groups = sorted(set(g_all.tolist()))
    rng.shuffle(unique_groups)
    n_val_groups = max(1, int(round(len(unique_groups) * args.val_ratio)))
    val_group_set = set(unique_groups[:n_val_groups])

    is_val = np.array([g in val_group_set for g in g_all], dtype=bool)
    X_train, y_train = X_all[~is_val], y_all[~is_val]
    X_val, y_val = X_all[is_val], y_all[is_val]

    # Acak urutan train
    perm = rng.permutation(len(X_train))
    X_train, y_train = X_train[perm], y_train[perm]

    np.savez_compressed(
        npz_path,
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
    )

    tr_cnt = Counter(y_train.tolist())
    va_cnt = Counter(y_val.tolist())
    real_cnt = Counter(y_real.tolist())
    curr_cnt = Counter(y_curr.tolist())

    summary = {
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "total_sequences": int(len(X_all)),
        "real_sequences_total": int(len(X_real)),
        "real_per_class": {"lurus": real_cnt.get(0, 0), "kiri": real_cnt.get(1, 0), "kanan": real_cnt.get(2, 0)},
        "real_per_video": per_video_stats,
        "curriculum_sequences_total": int(len(X_curr)),
        "curriculum_per_class": {"lurus": curr_cnt.get(0, 0), "kiri": curr_cnt.get(1, 0), "kanan": curr_cnt.get(2, 0)},
        "ai_sequences_total": int(len(X_ai)),
        "ai_per_class": {
            "lurus": int((y_ai == 0).sum()) if len(y_ai) else 0,
            "kiri": int((y_ai == 1).sum()) if len(y_ai) else 0,
            "kanan": int((y_ai == 2).sum()) if len(y_ai) else 0,
        },
        "ai_per_video": per_ai_stats,
        "train_total": int(len(X_train)),
        "train_per_class": {"lurus": tr_cnt.get(0, 0), "kiri": tr_cnt.get(1, 0), "kanan": tr_cnt.get(2, 0)},
        "val_total": int(len(X_val)),
        "val_per_class": {"lurus": va_cnt.get(0, 0), "kiri": va_cnt.get(1, 0), "kanan": va_cnt.get(2, 0)},
        "group_leakage": False,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[DATASET SIAP] Total={len(X_all)} (Real={len(X_real)}, AI={len(X_ai)}, Curriculum={len(X_curr)})")
    print(f"  Train={len(X_train)} | Val={len(X_val)} (Split terpisah per track ID)")
    return X_train, y_train, X_val, y_val, summary


def augment_batch_on_the_fly(xb: torch.Tensor) -> torch.Tensor:
    """Augmentasi ringan realistis saat training agar tahan noise kamera & getaran jalan."""
    noise = torch.randn_like(xb) * 0.045
    scale = 0.92 + 0.16 * torch.rand((xb.size(0), 1, 1), device=xb.device)
    out = xb.clone()
    out[:, :, :6] = out[:, :, :6] * scale
    return out + noise


@torch.no_grad()
def evaluate_model(model: nn.Module, X_val: np.ndarray, y_val: np.ndarray, device: str, criterion=None):
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=256,
        shuffle=False,
    )
    preds, trues = [], []
    tot_loss = 0.0
    n_items = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits, _ = model(xb)
        if criterion is not None:
            tot_loss += float(criterion(logits, yb).item()) * xb.size(0)
        n_items += xb.size(0)
        preds.extend(logits.argmax(dim=-1).cpu().numpy().tolist())
        trues.extend(yb.cpu().numpy().tolist())

    acc = accuracy_score(trues, preds) * 100.0
    _, _, f1, _ = precision_recall_fscore_support(trues, preds, labels=[0, 1, 2], average="macro", zero_division=0)
    return {
        "val_loss": tot_loss / max(1, n_items),
        "val_acc": acc,
        "val_macro_f1": f1 * 100.0,
    }


@torch.no_grad()
def measure_latency_ms(model: nn.Module, device: str, batch_size: int = 16, iters: int = 60) -> float:
    model.eval()
    dummy = torch.randn((batch_size, SEQ_LEN, FEAT_DIM), dtype=torch.float32, device=device)
    for _ in range(10):
        model(dummy)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        model(dummy)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return ((time.perf_counter() - t0) / iters) * 1000.0


def train_single_stage(stage: dict, X_train, y_train, X_val, y_val, args, device: str):
    set_all_seeds(args.seed)
    model = build_stage_model(stage, hidden_dim=48).to(device)
    n_params = count_parameters(model)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    cls_counts = np.bincount(y_train, minlength=3).astype(np.float32)
    inv_freq = cls_counts.sum() / (3.0 * np.maximum(1.0, cls_counts))
    w_np = np.sqrt(inv_freq)
    w_np[0] *= float(args.lurus_weight)
    cls_weights = torch.tensor(w_np, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=0.04)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_f1 = -1.0
    best_loss = 1e9
    best_epoch = 0
    best_state = None
    best_metrics = None
    history = []

    print(f"\n[TRAIN] Tahap {stage['id']}: {stage['full_name']} | Params={n_params:,}")
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            xb = augment_batch_on_the_fly(xb)
            optimizer.zero_grad()
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            ep_loss += float(loss.item()) * xb.size(0)
            n_seen += xb.size(0)

        scheduler.step()
        tr_loss = ep_loss / max(1, n_seen)
        val_m = evaluate_model(model, X_val, y_val, device, criterion=criterion)

        history.append({
            "stage_id": stage["id"],
            "stage_key": stage["key"],
            "epoch": ep,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(val_m["val_loss"], 5),
            "val_acc": round(val_m["val_acc"], 3),
            "val_macro_f1": round(val_m["val_macro_f1"], 3),
            "lr": round(scheduler.get_last_lr()[0], 6),
        })

        if (val_m["val_macro_f1"] > best_f1 + 1e-4) or (
            abs(val_m["val_macro_f1"] - best_f1) <= 1e-4 and val_m["val_loss"] < best_loss
        ):
            best_f1 = val_m["val_macro_f1"]
            best_loss = val_m["val_loss"]
            best_epoch = ep
            best_metrics = val_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            print(
                f"  Epoch {ep:02d}/{args.epochs} | TrainLoss={tr_loss:.4f} | "
                f"ValLoss={val_m['val_loss']:.4f} | ValAcc={val_m['val_acc']:.2f}% | ValF1={val_m['val_macro_f1']:.2f}%"
            )

    ckpt_path = os.path.join(OUT_WEIGHTS_DIR, f"{stage['key']}.pt")
    torch.save(
        {
            "state_dict": best_state,
            "stage_id": stage["id"],
            "stage_key": stage["key"],
            "full_name": stage["full_name"],
            "use_tcn": stage["use_tcn"],
            "use_bigru": stage["use_bigru"],
            "use_attn": stage["use_attn"],
            "seq_len": SEQ_LEN,
            "feat_dim": FEAT_DIM,
            "hidden_dim": 48,
            "params": n_params,
            "best_epoch": best_epoch,
            "total_epochs": args.epochs,
            "seed": args.seed,
            "val_acc": best_metrics["val_acc"] / 100.0,
            "val_macro_f1": best_metrics["val_macro_f1"] / 100.0,
            "val_loss": best_metrics["val_loss"],
            "class_names": CLASS_NAMES_3,
        },
        ckpt_path,
    )

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    lat_ms = measure_latency_ms(model, device)
    print(f"  [SAVED] {ckpt_path} | BestEpoch={best_epoch} | ValAcc={best_metrics['val_acc']:.2f}% | ValF1={best_metrics['val_macro_f1']:.2f}%")

    return {
        "Tahap": stage["id"],
        "Konfigurasi": stage["full_name"],
        "Params": n_params,
        "Best Epoch": f"{best_epoch}/{args.epochs}",
        "Val Acc (%)": round(best_metrics["val_acc"], 2),
        "Val Macro-F1 (%)": round(best_metrics["val_macro_f1"], 2),
        "Val Loss": round(best_metrics["val_loss"], 4),
        "Latensi GPU (ms, b=16)": round(lat_ms, 3),
        "Weights": os.path.relpath(ckpt_path, WORKSPACE_DIR),
    }, history


def plot_training_curves(all_history: list, out_png: str):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    colors = {2: "#f59e0b", 3: "#0284c7", 4: "#10b981"}
    labels = {
        2: "2. + 1D-TCN",
        3: "3. + 1D-TCN + BiGRU",
        4: "4. + Self-Attention (Full)",
    }

    for sid in (2, 3, 4):
        rows = [h for h in all_history if h["stage_id"] == sid]
        eps = [r["epoch"] for r in rows]
        axes[0].plot(eps, [r["val_loss"] for r in rows], color=colors[sid], linewidth=2.0, label=f"{labels[sid]} (Val)")
        axes[0].plot(eps, [r["train_loss"] for r in rows], color=colors[sid], linewidth=1.1, linestyle="--", alpha=0.55)
        axes[1].plot(eps, [r["val_macro_f1"] for r in rows], color=colors[sid], linewidth=2.0, label=labels[sid])

    axes[0].set_title("Kurva Loss Training & Validasi per Epoch", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Kurva Val Macro-F1 (%) per Epoch", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Macro-F1 (%)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8.5, loc="lower right")

    plt.suptitle("Log Training Ulang Transparan — Validasi 2 (Cabang B)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Training ulang transparan Tahap 2-4 Validasi Cabang B.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--max-real-per-video", type=int, default=600)
    parser.add_argument("--curriculum-per-class", type=int, default=900,
                        help="Basis jumlah kurikuler (total = 3x nilai ini; Lurus dibesarkan "
                             "menurut CURRICULUM_CLASS_MIX ~66/17/17).")
    parser.add_argument("--rebuild-dataset", action="store_true")
    parser.add_argument("--skip-real-video", action="store_true")
    parser.add_argument("--ai-video-dir", type=str, default=r"D:\Perkuliahan\PureTugasKuliah\Skripsi\File Pendukung\dummy ai")
    parser.add_argument("--max-ai-per-video", type=int, default=300)
    parser.add_argument("--no-ai-videos", action="store_true")
    parser.add_argument("--lurus-weight", type=float, default=1.15)
    args = parser.parse_args()

    os.chdir(WORKSPACE_DIR)
    os.makedirs(OUT_WEIGHTS_DIR, exist_ok=True)
    os.makedirs(OUT_LOGS_DIR, exist_ok=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device} | Epochs={args.epochs} | Batch={args.batch_size} | LR={args.lr} | Seed={args.seed}")

    X_train, y_train, X_val, y_val, ds_summary = build_or_load_dataset(args)

    summary_rows = []
    all_history = []

    # Evaluasi Tahap 1 Baseline Rule
    s1 = CABANG_B_STAGES[0]
    rule_net = build_stage_model(s1).to(device)
    m1 = evaluate_model(rule_net, X_val, y_val, device, criterion=nn.CrossEntropyLoss())
    lat1 = measure_latency_ms(rule_net, device)
    summary_rows.append({
        "Tahap": s1["id"],
        "Konfigurasi": s1["full_name"],
        "Params": 0,
        "Best Epoch": "-",
        "Val Acc (%)": round(m1["val_acc"], 2),
        "Val Macro-F1 (%)": round(m1["val_macro_f1"], 2),
        "Val Loss": round(m1["val_loss"], 4),
        "Latensi GPU (ms, b=16)": round(lat1, 3),
        "Weights": "(Rule Kinematika IPM, tanpa .pt)",
    })

    # Latih Tahap 2, 3, 4
    for stage in CABANG_B_STAGES[1:]:
        s_row, hist = train_single_stage(stage, X_train, y_train, X_val, y_val, args, device)
        summary_rows.append(s_row)
        all_history.extend(hist)

    # Simpan log lengkap
    cfg_out = {
        "hyperparameters": vars(args),
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR(eta_min=1e-5)",
        "loss_function": "CrossEntropyLoss(label_smoothing=0.05)",
        "dataset_summary": ds_summary,
    }
    with open(os.path.join(OUT_LOGS_DIR, "training_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg_out, f, indent=2)

    hist_path = os.path.join(OUT_LOGS_DIR, "training_history_per_epoch.csv")
    with open(hist_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["stage_id", "stage_key", "epoch", "train_loss", "val_loss", "val_acc", "val_macro_f1", "lr"])
        w.writeheader()
        w.writerows(all_history)

    sum_csv = os.path.join(OUT_LOGS_DIR, "training_summary.csv")
    sum_fields = ["Tahap", "Konfigurasi", "Params", "Best Epoch", "Val Acc (%)", "Val Macro-F1 (%)", "Val Loss", "Latensi GPU (ms, b=16)", "Weights"]
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sum_fields)
        w.writeheader()
        w.writerows(summary_rows)

    md_lines = [
        "# Ringkasan Training Ulang Validasi 2 (Cabang B)",
        "",
        f"- **Dataset:** Total `{ds_summary.get('total_sequences', '-')}` sekuens (Real=`{ds_summary.get('real_sequences_total', '-')}`, Curriculum=`{ds_summary.get('curriculum_sequences_total', '-')}`)",
        f"- **Split (per track ID):** Train=`{ds_summary.get('train_total', '-')}`, Val=`{ds_summary.get('val_total', '-')}`",
        f"- **Hiperparameter:** `{args.epochs}` epoch, batch `{args.batch_size}`, `AdamW(lr={args.lr}, wd={args.weight_decay})`, `CosineAnnealingLR`, `seed={args.seed}`",
        "",
        "| Tahap | Konfigurasi | Params | Best Epoch | Val Acc (%) | Val Macro-F1 (%) | Latensi (ms) |",
        "|---:|---|---:|:---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        md_lines.append(
            f"| {r['Tahap']} | {r['Konfigurasi']} | {r['Params']:,} | {r['Best Epoch']} | {r['Val Acc (%)']:.2f} | {r['Val Macro-F1 (%)']:.2f} | {r['Latensi GPU (ms, b=16)']:.3f} |"
        )
    with open(os.path.join(OUT_LOGS_DIR, "training_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    plot_training_curves(all_history, os.path.join(OUT_LOGS_DIR, "training_curves_300dpi.png"))
    print(f"\n[SELESAI] Semua bobot .pt & log training tersimpan di: {CABANG_B_DIR}")


if __name__ == "__main__":
    main()
