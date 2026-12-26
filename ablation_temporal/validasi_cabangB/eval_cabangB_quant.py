# -*- coding: utf-8 -*-
"""
Evaluator Kuantitatif 4 Tahap Aditif Validasi 2 (Cabang B — Poin 1b & 3):
  1. Baseline: YOLO26s-seg + Multi-Object Tracker + IPM Kinematics
  2. YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN
  3. YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN + BiGRU
  4. YOLO26s-seg + Multi-Object Tracker + IPM + 1D-TCN + BiGRU + Self-Attention (Full SpatioTemporalManeuverNet)

Menghasilkan tabel format aditif (Metric | Delta | Cumu Delta), confusion matrix 300 DPI,
grafik perbandingan 300 DPI, serta rincian transparan (All vs Real vs AI, Siang vs Malam).
"""
import argparse
import csv
import os
import sys
import time
from collections import defaultdict

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

CABANG_B_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(os.path.dirname(CABANG_B_DIR))
for _p in (WORKSPACE_DIR, CABANG_B_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from main_track_c_bev_ipm import FalseTurnSignalEngine, resolve_default_model_path
from models_cabangB import CABANG_B_STAGES, count_parameters, load_stage_model

MANEUVER_CLASSES = ["LURUS", "BELOK_KIRI", "BELOK_KANAN"]
VERDICT7_CLASSES = [
    "NORMAL_LURUS",
    "VALID_KIRI",
    "VALID_KANAN",
    "ANOMALI_LUPA_MATI",
    "BELOK_TANPA_SEIN",
    "BAHAYA_KIRI_KANAN",
    "BAHAYA_KANAN_KIRI",
]
VALID_VERDICTS = {"NORMAL_LURUS", "VALID_KIRI", "VALID_KANAN"}


def parse_engine_result(motor_res: dict):
    """Memetakan 1 dict hasil dari `engine.last_motor_results` ke label standar."""
    man_raw = str(motor_res.get("maneuver", "")).upper()
    if "BELOK KIRI" in man_raw:
        pred_man = "BELOK_KIRI"
    elif "BELOK KANAN" in man_raw:
        pred_man = "BELOK_KANAN"
    else:
        pred_man = "LURUS"

    left_on = bool(motor_res.get("left_on", False))
    right_on = bool(motor_res.get("right_on", False))
    if left_on and right_on:
        pred_sig = "KIRI" if pred_man == "BELOK_KIRI" else "KANAN"
    elif left_on:
        pred_sig = "KIRI"
    elif right_on:
        pred_sig = "KANAN"
    else:
        pred_sig = "MATI"

    vt = str(motor_res.get("verdict", "")).upper()
    if "BAHAYA" in vt:
        if "SEIN KIRI" in vt:
            v7 = "BAHAYA_KIRI_KANAN"
        elif "SEIN KANAN" in vt:
            v7 = "BAHAYA_KANAN_KIRI"
        else:
            v7 = "BAHAYA_KIRI_KANAN" if pred_sig == "KIRI" else "BAHAYA_KANAN_KIRI"
    elif "VALID" in vt:
        v7 = "VALID_KIRI" if "KIRI" in vt else "VALID_KANAN"
    elif "ANOMALI" in vt or "LUPA" in vt:
        v7 = "ANOMALI_LUPA_MATI"
    elif "TANPA SEIN" in vt:
        v7 = "BELOK_TANPA_SEIN"
    else:
        if pred_man == "LURUS":
            v7 = "NORMAL_LURUS" if pred_sig == "MATI" else "ANOMALI_LUPA_MATI"
        elif pred_man == "BELOK_KIRI":
            v7 = "VALID_KIRI" if pred_sig == "KIRI" else ("BAHAYA_KANAN_KIRI" if pred_sig == "KANAN" else "BELOK_TANPA_SEIN")
        else:
            v7 = "VALID_KANAN" if pred_sig == "KANAN" else ("BAHAYA_KIRI_KANAN" if pred_sig == "KIRI" else "BELOK_TANPA_SEIN")

    pred_bin = 0 if v7 in VALID_VERDICTS else 1
    return pred_sig, pred_man, v7, pred_bin


def bbox_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua


def match_motor_result(gt_bbox, motor_results: list):
    """Mencocokkan GT bbox ke `engine.last_motor_results` berdasarkan IoU terbaik atau jarak terdekat."""
    if not motor_results:
        return None
    best_iou, best_item = 0.0, None
    for mr in motor_results:
        iou = bbox_iou(gt_bbox, mr["bbox"])
        if iou > best_iou:
            best_iou = iou
            best_item = mr
    if best_iou >= 0.25:
        return best_item

    gx = 0.5 * (gt_bbox[0] + gt_bbox[2])
    gy = 0.5 * (gt_bbox[1] + gt_bbox[3])
    max_dim = max(gt_bbox[2] - gt_bbox[0], gt_bbox[3] - gt_bbox[1], 40.0)
    best_dist, near_item = 1e9, None
    for mr in motor_results:
        b = mr["bbox"]
        mx, my = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
        d = ((gx - mx) ** 2 + (gy - my) ** 2) ** 0.5
        if d < best_dist:
            best_dist = d
            near_item = mr
    return near_item if best_dist <= max_dim else None


def compute_additive_table(df_subset: pd.DataFrame, stage_params: dict):
    """Menghitung tabel aditif 3-kelas Manuver & End-to-End False Turn Signal."""
    man_rows = []
    e2e_rows = []
    cm_dict = {}

    y_man_true = df_subset["gt_maneuver"].values
    y_v7_true = df_subset["gt_verdict_7"].values
    y_bin_true = df_subset["gt_binary_anomaly"].astype(int).values
    active_man_labels = [c for c in MANEUVER_CLASSES if c in set(y_man_true.tolist())]
    active_v7_labels = [c for c in VERDICT7_CLASSES if c in set(y_v7_true.tolist())]

    base_mf1 = base_macc = prev_mf1 = prev_macc = None
    base_bf1 = base_7f1 = prev_bf1 = prev_7f1 = None

    for st in CABANG_B_STAGES:
        sid = st["id"]
        y_man_pred = df_subset[f"pred_man_s{sid}"].values
        y_v7_pred = df_subset[f"pred_v7_s{sid}"].values
        y_bin_pred = df_subset[f"pred_bin_s{sid}"].astype(int).values

        m_acc = accuracy_score(y_man_true, y_man_pred) * 100.0
        m_p, m_r, m_f1, _ = precision_recall_fscore_support(
            y_man_true, y_man_pred, labels=active_man_labels, average="macro", zero_division=0
        )
        m_p, m_r, m_f1 = m_p * 100.0, m_r * 100.0, m_f1 * 100.0

        if base_mf1 is None:
            base_mf1, base_macc = m_f1, m_acc
            d_mf1 = c_mf1 = d_macc = c_macc = 0.0
        else:
            d_mf1, c_mf1 = m_f1 - prev_mf1, m_f1 - base_mf1
            d_macc, c_macc = m_acc - prev_macc, m_acc - base_macc
        prev_mf1, prev_macc = m_f1, m_acc

        cm_dict[sid] = confusion_matrix(y_man_true, y_man_pred, labels=MANEUVER_CLASSES)
        man_rows.append({
            "Tahap": sid,
            "Konfigurasi": st["full_name"],
            "Params": stage_params.get(sid, 0),
            "Accuracy (%)": round(m_acc, 2),
            "Macro-F1 (%)": round(m_f1, 2),
            "Precision (%)": round(m_p, 2),
            "Recall (%)": round(m_r, 2),
            "Delta F1": f"{d_mf1:+.2f}" if sid > 1 else "0.00",
            "Cumu Delta F1": f"{c_mf1:+.2f}" if sid > 1 else "0.00",
            "Delta Acc": f"{d_macc:+.2f}" if sid > 1 else "0.00",
            "Cumu Delta Acc": f"{c_macc:+.2f}" if sid > 1 else "0.00",
        })

        # End-to-End 7-class + Binary Anomaly
        v7_acc = accuracy_score(y_v7_true, y_v7_pred) * 100.0
        _, _, v7_f1, _ = precision_recall_fscore_support(
            y_v7_true, y_v7_pred, labels=active_v7_labels, average="macro", zero_division=0
        )
        v7_f1 *= 100.0

        b_acc = accuracy_score(y_bin_true, y_bin_pred) * 100.0
        b_p, b_r, b_f1, _ = precision_recall_fscore_support(
            y_bin_true, y_bin_pred, labels=[0, 1], average="binary", pos_label=1, zero_division=0
        )
        b_p, b_r, b_f1 = b_p * 100.0, b_r * 100.0, b_f1 * 100.0
        tp = int(((y_bin_true == 1) & (y_bin_pred == 1)).sum())
        tn = int(((y_bin_true == 0) & (y_bin_pred == 0)).sum())
        fp = int(((y_bin_true == 0) & (y_bin_pred == 1)).sum())
        fn = int(((y_bin_true == 1) & (y_bin_pred == 0)).sum())

        if base_bf1 is None:
            base_bf1, base_7f1 = b_f1, v7_f1
            d_bf1 = c_bf1 = d_7f1 = c_7f1 = 0.0
        else:
            d_bf1, c_bf1 = b_f1 - prev_bf1, b_f1 - base_bf1
            d_7f1, c_7f1 = v7_f1 - prev_7f1, v7_f1 - base_7f1
        prev_bf1, prev_7f1 = b_f1, v7_f1

        e2e_rows.append({
            "Tahap": sid,
            "Konfigurasi": st["full_name"],
            "Binary Acc (%)": round(b_acc, 2),
            "Binary Precision (%)": round(b_p, 2),
            "Binary Recall (%)": round(b_r, 2),
            "Binary F1 (%)": round(b_f1, 2),
            "Delta Binary F1": f"{d_bf1:+.2f}" if sid > 1 else "0.00",
            "Cumu Delta Binary F1": f"{c_bf1:+.2f}" if sid > 1 else "0.00",
            "7-Cls Acc (%)": round(v7_acc, 2),
            "7-Cls Macro-F1 (%)": round(v7_f1, 2),
            "Delta 7Cls F1": f"{d_7f1:+.2f}" if sid > 1 else "0.00",
            "Cumu Delta 7Cls F1": f"{c_7f1:+.2f}" if sid > 1 else "0.00",
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        })

    return man_rows, e2e_rows, cm_dict


def plot_charts(man_rows, e2e_rows, cm_dict, out_dir: str, e2e_out_dir: str = None):
    if e2e_out_dir is None:
        e2e_out_dir = out_dir
    os.makedirs(e2e_out_dir, exist_ok=True)
    short_labels = [
        "1. Baseline\n(Tracker + IPM)",
        "2. + 1D-TCN",
        "3. + 1D-TCN\n+ BiGRU",
        "4. + Self-Attention\n(Full Net)",
    ]

    # Chart 1: Maneuver 3-Class
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    x = np.arange(len(man_rows))
    w = 0.34
    accs = [r["Accuracy (%)"] for r in man_rows]
    f1s = [r["Macro-F1 (%)"] for r in man_rows]

    b1 = ax.bar(x - w / 2, accs, w, label="Accuracy (%)", color="#0284c7", edgecolor="#0b2240", linewidth=0.8)
    b2 = ax.bar(x + w / 2, f1s, w, label="Macro-F1 (%)", color="#10b981", edgecolor="#065f46", linewidth=0.8)
    for bar, val in zip(b1, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for bar, val, r in zip(b2, f1s, man_rows):
        dtxt = "" if r["Tahap"] == 1 else f"\n({r['Delta F1']})"
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%{dtxt}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065f46")

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 116)
    ax.set_ylabel("Skor (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("Evaluasi Kuantitatif Bertahap Klasifikasi Manuver (Validasi 2 — Cabang B)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "chart_ablation_cabangB_maneuver_300dpi.png"), dpi=300)
    plt.close(fig)

    # Chart 2: End-to-End Binary F1 & 7-Class Macro-F1
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    bf1s = [r["Binary F1 (%)"] for r in e2e_rows]
    v7f1s = [r["7-Cls Macro-F1 (%)"] for r in e2e_rows]
    b1 = ax.bar(x - w / 2, bf1s, w, label="Binary Anomaly F1 (%)", color="#0284c7", edgecolor="#0b2240", linewidth=0.8)
    b2 = ax.bar(x + w / 2, v7f1s, w, label="7-Class Macro-F1 (%)", color="#f59e0b", edgecolor="#78350f", linewidth=0.8)
    for bar, val, r in zip(b1, bf1s, e2e_rows):
        dtxt = "" if r["Tahap"] == 1 else f"\n({r['Delta Binary F1']})"
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%{dtxt}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0c4a6e")
    for bar, val, r in zip(b2, v7f1s, e2e_rows):
        dtxt = "" if r["Tahap"] == 1 else f"\n({r['Delta 7Cls F1']})"
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%{dtxt}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#78350f")

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 116)
    ax.set_ylabel("Skor (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("Evaluasi Kuantitatif Bertahap End-to-End False Turn Signal (Validasi 2)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(e2e_out_dir, "chart_ablation_cabangB_end2end_300dpi.png"), dpi=300)
    plt.close(fig)

    # Chart 3: Confusion Matrix 1x4 (pure matplotlib, tanpa seaborn)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), dpi=300)
    cm_lbls = ["LURUS", "KIRI", "KANAN"]
    for idx, st in enumerate(CABANG_B_STAGES):
        ax = axes[idx]
        cm = cm_dict[st["id"]]
        vmax = max(1, int(cm.max()))
        ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=vmax)
        ax.set_xticks(np.arange(len(cm_lbls)))
        ax.set_yticks(np.arange(len(cm_lbls)))
        ax.set_xticklabels(cm_lbls, fontsize=9)
        ax.set_yticklabels(cm_lbls, fontsize=9)
        for r_i in range(cm.shape[0]):
            for c_i in range(cm.shape[1]):
                val = int(cm[r_i, c_i])
                txt_col = "white" if val > vmax * 0.55 else "#0f172a"
                ax.text(c_i, r_i, str(val), ha="center", va="center", color=txt_col, fontsize=11, fontweight="bold")
        ax.set_title(short_labels[idx].replace("\n", " ") + f"\nAcc={man_rows[idx]['Accuracy (%)']:.1f}% | F1={man_rows[idx]['Macro-F1 (%)']:.1f}%", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Prediksi")
        if idx == 0:
            ax.set_ylabel("Ground Truth")

    plt.suptitle("Confusion Matrix 3 Kelas Manuver — Validasi 2 (4 Tahap Aditif)", fontsize=12, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix_cabangB_300dpi.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix_7cls(df_detail: pd.DataFrame, e2e_rows, out_dir: str):
    short_labels = [
        "1. Baseline (Tracker + IPM)",
        "2. + 1D-TCN",
        "3. + 1D-TCN + BiGRU",
        "4. + Self-Attention (Full Net)",
    ]
    display_lbls = [
        "Normal\n(Lurus)",
        "Valid\nKiri",
        "Valid\nKanan",
        "Sein Ga\nBelok",
        "Belok Ga\nSein",
        "Sein Kiri\nBelok Kanan",
        "Sein Kanan\nBelok Kiri",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 13.0), dpi=300)
    axes_flat = axes.ravel()
    for idx, st in enumerate(CABANG_B_STAGES):
        ax = axes_flat[idx]
        sid = st["id"]
        cm = confusion_matrix(
            df_detail["gt_verdict_7"],
            df_detail[f"pred_v7_s{sid}"],
            labels=VERDICT7_CLASSES,
        )
        vmax = max(1, int(cm.max()))
        ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=vmax)
        ax.set_xticks(np.arange(len(display_lbls)))
        ax.set_yticks(np.arange(len(display_lbls)))
        ax.set_xticklabels(display_lbls, fontsize=8.5, rotation=30, ha="right")
        ax.set_yticklabels(display_lbls, fontsize=8.5)
        for r_i in range(cm.shape[0]):
            for c_i in range(cm.shape[1]):
                val = int(cm[r_i, c_i])
                if val > vmax * 0.55:
                    txt_col = "white"
                    fw = "bold"
                elif val > 0:
                    txt_col = "#0f172a"
                    fw = "bold"
                else:
                    txt_col = "#94a3b8"
                    fw = "normal"
                ax.text(c_i, r_i, str(val), ha="center", va="center", color=txt_col, fontsize=10, fontweight=fw)
        ax.set_title(
            f"{short_labels[idx]}\n7-Cls F1={e2e_rows[idx]['7-Cls Macro-F1 (%)']:.2f}% | Bin F1={e2e_rows[idx]['Binary F1 (%)']:.2f}%",
            fontsize=10.5,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel("Prediksi", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Ground Truth", fontsize=9.5, fontweight="bold")

    plt.suptitle(
        "Confusion Matrix 7 Kelas End-to-End False Turn Signal — Validasi 2 (4 Tahap Aditif)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    plt.savefig(os.path.join(out_dir, "confusion_matrix_7cls_cabangB_300dpi.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluasi Kuantitatif 4 Tahap Aditif Validasi 2 (Cabang B).")
    parser.add_argument("--gt-csv", default=os.path.join(CABANG_B_DIR, "gt_short_labels.csv"))
    parser.add_argument("--video-dir", default=os.path.join("videodataset", "short"))
    parser.add_argument("--weights-dir", default=os.path.join(CABANG_B_DIR, "weights"))
    parser.add_argument("--out-dir", default=os.path.join(CABANG_B_DIR, "outputs"))
    args = parser.parse_args()

    os.chdir(WORKSPACE_DIR)
    if not os.path.isfile(args.gt_csv):
        raise FileNotFoundError(
            f"File GT '{args.gt_csv}' belum ada. Jalankan dulu:\n"
            f"  python ablation_temporal\\validasi_cabangB\\gt_interval_labeler.py"
        )

    df_gt = pd.read_csv(args.gt_csv, encoding="utf-8-sig")
    df_gt = df_gt[df_gt["skipped"].astype(int) == 0].copy()
    if len(df_gt) == 0:
        raise RuntimeError("Tidak ada sampel aktif (non-skipped) di gt_short_labels.csv.")

    os.makedirs(args.out_dir, exist_ok=True)
    engine = FalseTurnSignalEngine(model_path=resolve_default_model_path(), horizon_ratio=0.32)
    engine.show_mask = False
    engine.show_bev = False
    engine.show_horizon = False
    print(f"[INFO] Engine aktif: {engine.device.upper()} ({engine.gpu_label}) | {engine.backend_label}")

    stage_models = {}
    stage_params = {}
    for st in CABANG_B_STAGES:
        m = load_stage_model(st, args.weights_dir, device=engine.device)
        stage_models[st["id"]] = m
        stage_params[st["id"]] = count_parameters(m)

    # Kelompokkan GT per video -> per frame_t
    by_video = defaultdict(lambda: defaultdict(list))
    for _, row in df_gt.iterrows():
        by_video[row["video"]][int(row["frame_t"])].append(row.to_dict())

    pred_records = {}
    frame_logs = []
    t0 = time.time()

    for vrel, frames_map in sorted(by_video.items()):
        vpath = os.path.join(args.video_dir, vrel)
        if not os.path.isfile(vpath):
            raise FileNotFoundError(f"Video tidak ditemukan: {vpath}")

        target_frames = sorted(frames_map.keys())
        max_f = max(target_frames)

        cap = cv2.VideoCapture(vpath)
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if (fps and 5 < fps < 120) else 30.0
        proc_stride = 2 if fps >= 45.0 else 1

        # Cache decoded frames sekali per video agar 4 tahap berjalan cepat & adil
        decoded_frames = []
        f_idx = 0
        while f_idx <= max_f + proc_stride:
            ret, fr = cap.read()
            if not ret:
                break
            if f_idx % proc_stride == 0:
                decoded_frames.append((f_idx, fr))
            f_idx += 1
        cap.release()

        print(f"[EVAL] {vrel} | {len(target_frames)} titik uji | {len(decoded_frames)} frame terproses (stride={proc_stride})")

        for st in CABANG_B_STAGES:
            sid = st["id"]
            engine.seq_net = stage_models[sid]
            engine.reset_tracking()

            target_idx = 0
            for cur_f, fr in decoded_frames:
                engine.process_frame(fr.copy(), is_photo=False)
                for mr_f in engine.last_motor_results:
                    frame_logs.append({
                        "video": vrel,
                        "stage": sid,
                        "frame_t": int(cur_f),
                        "track_id": mr_f["id"],
                        "bbox_x1": mr_f["bbox"][0],
                        "bbox_y1": mr_f["bbox"][1],
                        "bbox_x2": mr_f["bbox"][2],
                        "bbox_y2": mr_f["bbox"][3],
                        "ego_source": mr_f.get("ego_source", ""),
                        "ego_du": mr_f.get("ego_du", 0.0),
                        "bottom_clipped": int(bool(mr_f.get("bottom_clipped", False))),
                        "side_clipped": int(bool(mr_f.get("side_clipped", False))),
                        "warm_frames": int(mr_f.get("warm_frames", 0)),
                        "left_on": int(bool(mr_f.get("left_on", False))),
                        "right_on": int(bool(mr_f.get("right_on", False))),
                        "maneuver": mr_f.get("maneuver", ""),
                        "verdict": mr_f.get("verdict", ""),
                        "p_lurus": mr_f.get("p_lurus", 1.0),
                        "p_kiri": mr_f.get("p_kiri", 0.0),
                        "p_kanan": mr_f.get("p_kanan", 0.0),
                    })
                while target_idx < len(target_frames) and cur_f >= target_frames[target_idx]:
                    tf = target_frames[target_idx]
                    for g_row in frames_map[tf]:
                        key = (vrel, tf, int(g_row["motor_idx"]))
                        if key not in pred_records:
                            pred_records[key] = dict(g_row)
                        gt_b = [float(g_row["bbox_x1"]), float(g_row["bbox_y1"]), float(g_row["bbox_x2"]), float(g_row["bbox_y2"])]
                        mr = match_motor_result(gt_b, engine.last_motor_results)
                        if mr is None:
                            psig, pman, pv7, pbin = "MATI", "LURUS", "NORMAL_LURUS", 0
                            matched_flag = 0
                        else:
                            psig, pman, pv7, pbin = parse_engine_result(mr)
                            matched_flag = 1
                        pred_records[key][f"matched_s{sid}"] = matched_flag
                        pred_records[key][f"pred_sig_s{sid}"] = psig
                        pred_records[key][f"pred_man_s{sid}"] = pman
                        pred_records[key][f"pred_v7_s{sid}"] = pv7
                        pred_records[key][f"pred_bin_s{sid}"] = pbin
                        if mr is None:
                            pred_records[key][f"p_lurus_s{sid}"] = 1.0
                            pred_records[key][f"p_kiri_s{sid}"] = 0.0
                            pred_records[key][f"p_kanan_s{sid}"] = 0.0
                            pred_records[key][f"warm_s{sid}"] = 0
                            pred_records[key][f"ego_src_s{sid}"] = ""
                            pred_records[key][f"ego_du_s{sid}"] = 0.0
                            pred_records[key][f"bot_clip_s{sid}"] = 0
                            pred_records[key][f"side_clip_s{sid}"] = 0
                        else:
                            pred_records[key][f"p_lurus_s{sid}"] = mr.get("p_lurus", 1.0)
                            pred_records[key][f"p_kiri_s{sid}"] = mr.get("p_kiri", 0.0)
                            pred_records[key][f"p_kanan_s{sid}"] = mr.get("p_kanan", 0.0)
                            pred_records[key][f"warm_s{sid}"] = int(mr.get("warm_frames", 0))
                            pred_records[key][f"ego_src_s{sid}"] = mr.get("ego_source", "")
                            pred_records[key][f"ego_du_s{sid}"] = mr.get("ego_du", 0.0)
                            pred_records[key][f"bot_clip_s{sid}"] = int(bool(mr.get("bottom_clipped", False)))
                            pred_records[key][f"side_clip_s{sid}"] = int(bool(mr.get("side_clipped", False)))
                    target_idx += 1

    df_detail = pd.DataFrame(list(pred_records.values()))
    df_detail.sort_values(["video", "frame_t", "motor_idx"], inplace=True)
    df_detail.to_csv(os.path.join(args.out_dir, "detail_prediksi_cabangB.csv"), index=False, encoding="utf-8-sig")
    if frame_logs:
        pd.DataFrame(frame_logs).to_csv(
            os.path.join(args.out_dir, "log_frame_by_frame_cabangB.csv"),
            index=False,
            encoding="utf-8-sig",
        )

    # Verifikasi konsistensi deteksi sisi kiri (YOLO + Tracker + HSV) antar ke-4 tahap
    for sid in (2, 3, 4):
        same_match = int((df_detail["matched_s1"] == df_detail[f"matched_s{sid}"]).sum())
        same_sig = int((df_detail["pred_sig_s1"] == df_detail[f"pred_sig_s{sid}"]).sum())
        print(f"[CHECK] Konsistensi S1 vs S{sid}: matched={same_match}/{len(df_detail)}, sinyal_sein={same_sig}/{len(df_detail)}")

    e2e_out_dir = os.path.join(os.path.dirname(CABANG_B_DIR), "validasi_end_to_end")
    os.makedirs(e2e_out_dir, exist_ok=True)
    man_rows, e2e_rows, cm_dict = compute_additive_table(df_detail, stage_params)
    pd.DataFrame(man_rows).to_csv(os.path.join(args.out_dir, "tabel_ablation_maneuver_3cls.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(e2e_rows).to_csv(os.path.join(e2e_out_dir, "tabel_ablation_end2end.csv"), index=False, encoding="utf-8-sig")

    # Breakdown subset transparan (ALL, REAL_ONLY, AI_SUPPLEMENTARY, SIANG, MALAM)
    subsets = [
        ("ALL_CLIPS", df_detail),
        ("REAL_ONLY", df_detail[df_detail["is_ai"].astype(int) == 0]),
        ("AI_SUPPLEMENTARY", df_detail[df_detail["is_ai"].astype(int) == 1]),
        ("SIANG", df_detail[df_detail["lighting"] == "siang"]),
        ("MALAM", df_detail[df_detail["lighting"] == "malam"]),
    ]
    bd_rows = []
    for s_name, sdf in subsets:
        if len(sdf) == 0:
            continue
        m_sub, e_sub, _ = compute_additive_table(sdf, stage_params)
        for mr, er in zip(m_sub, e_sub):
            bd_rows.append({
                "Subset": s_name,
                "Sampel": len(sdf),
                "Tahap": mr["Tahap"],
                "Konfigurasi": mr["Konfigurasi"],
                "Man_Acc (%)": mr["Accuracy (%)"],
                "Man_MacroF1 (%)": mr["Macro-F1 (%)"],
                "Bin_F1 (%)": er["Binary F1 (%)"],
                "7Cls_MacroF1 (%)": er["7-Cls Macro-F1 (%)"],
            })
    pd.DataFrame(bd_rows).to_csv(os.path.join(args.out_dir, "breakdown_real_vs_ai.csv"), index=False, encoding="utf-8-sig")

    plot_charts(man_rows, e2e_rows, cm_dict, args.out_dir, e2e_out_dir=e2e_out_dir)
    plot_confusion_matrix_7cls(df_detail, e2e_rows, e2e_out_dir)

    # Tulis Markdown report
    md = [
        "# Hasil Validasi 2 — Evaluasi Kuantitatif Bertahap (Cabang B)",
        "",
        f"- Total Sampel GT Aktif: **{len(df_detail)}** motor dari **{df_detail['video'].nunique()}** video",
        f"- Waktu Evaluasi: **{time.time() - t0:.1f} dtk**",
        "",
        "## 1. Tabel Aditif Klasifikasi Manuver (3 Kelas: Lurus / Belok Kiri / Belok Kanan)",
        "",
        "| Tahap | Konfigurasi | Params | Accuracy (%) | Macro-F1 (%) | Delta F1 | Cumu Delta F1 |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in man_rows:
        md.append(f"| {r['Tahap']} | {r['Konfigurasi']} | {r['Params']:,} | {r['Accuracy (%)']:.2f} | {r['Macro-F1 (%)']:.2f} | {r['Delta F1']} | {r['Cumu Delta F1']} |")

    md.extend([
        "",
        "## 2. Tabel Aditif End-to-End False Turn Signal",
        "",
        "| Tahap | Konfigurasi | Binary F1 (%) | Delta Bin F1 | Cumu Delta Bin F1 | 7-Cls Macro-F1 (%) | TP | TN | FP | FN |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in e2e_rows:
        md.append(f"| {r['Tahap']} | {r['Konfigurasi']} | {r['Binary F1 (%)']:.2f} | {r['Delta Binary F1']} | {r['Cumu Delta Binary F1']} | {r['7-Cls Macro-F1 (%)']:.2f} | {r['TP']} | {r['TN']} | {r['FP']} | {r['FN']} |")

    with open(os.path.join(args.out_dir, "tabel_ablation_cabangB.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"\n[SELESAI] Output Cabang B -> {args.out_dir}")
    print(f"[SELESAI] Output End-to-End -> {e2e_out_dir}")


if __name__ == "__main__":
    main()
