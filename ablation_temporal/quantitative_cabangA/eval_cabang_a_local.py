# -*- coding: utf-8 -*-
"""
Evaluasi Lokal Validasi 1 (Cabang A) pada SELURUH 237 gambar korpus `data/`
menggunakan `models/best.pt` (YOLO26s-seg, imgsz=960, 3 kelas) tanpa training ulang.
Output disimpan terpisah di `ablation_temporal/quantitative_cabangA/full_237/`
sehingga hasil held-out 84 motor yang lama tidak tertimpa.
"""
import argparse
import os
import sys
from collections import Counter

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from ultralytics import YOLO

CABANG_A_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(os.path.dirname(CABANG_A_DIR))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from main_track_c_bev_ipm import extract_lamp_hotspot

CLS_MOTOR = 5
CLS_BRAKE = 1
CLS_LEFT_OFF = 2
CLS_LEFT_ON = 3
CLS_RIGHT_OFF = 6
CLS_RIGHT_ON = 7

IMG_SCALE = 1280.0
MIN_LAMP_PX = 8.0
MIN_MOTOR_PX = 22.0
CONF_MOTOR = 0.20
CONF_PHOTO = 0.35
HOTSPOT_V = 220
CONTRAST_MIN = 1.15

LABEL_NAMES = ["SEIN OFF", "SEIN KIRI ON", "SEIN KANAN ON"]
STAGES = [
    (1, "Baseline: YOLO26s-seg (Deteksi Mentah + Titik Tengah Bbox)"),
    (2, "YOLO26s-seg + Sumbu Simetri Lampu Rem"),
    (3, "YOLO26s-seg + Sumbu Simetri Lampu Rem + Filter Spasial ROI & Conf"),
    (4, "YOLO26s-seg + Sumbu Simetri Lampu Rem + Filter Spasial ROI + HSV Core Hotspot (Full Cabang A)"),
]


def poly_to_bbox(coords, img_w, img_h):
    xs = np.array(coords[0::2], dtype=np.float64)
    ys = np.array(coords[1::2], dtype=np.float64)
    w_n = (xs.max() - xs.min()) * IMG_SCALE
    h_n = (ys.max() - ys.min()) * IMG_SCALE
    x1 = float(np.clip(xs.min() * img_w, 0, img_w - 1))
    y1 = float(np.clip(ys.min() * img_h, 0, img_h - 1))
    x2 = float(np.clip(xs.max() * img_w, 0, img_w - 1))
    y2 = float(np.clip(ys.max() * img_h, 0, img_h - 1))
    return [x1, y1, x2, y2], float(w_n), float(h_n)


def parse_raw_image_motors(img_p, lbl_p):
    img = cv2.imread(str(img_p))
    if img is None:
        return None
    h, w = img.shape[:2]
    gt_motors, gt_brakes, gt_l_on, gt_r_on, gt_l_off, gt_r_off = [], [], [], [], [], []
    with open(lbl_p, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            cid = int(parts[0])
            coords = [float(x) for x in parts[1:]]
            bbox, w_n, h_n = poly_to_bbox(coords, w, h)
            if cid == CLS_MOTOR and w_n >= MIN_MOTOR_PX and h_n >= MIN_MOTOR_PX:
                gt_motors.append(bbox)
            elif cid == CLS_BRAKE:
                gt_brakes.append(bbox)
            elif cid == CLS_LEFT_ON and w_n >= MIN_LAMP_PX and h_n >= MIN_LAMP_PX:
                gt_l_on.append(bbox)
            elif cid == CLS_RIGHT_ON and w_n >= MIN_LAMP_PX and h_n >= MIN_LAMP_PX:
                gt_r_on.append(bbox)
            elif cid == CLS_LEFT_OFF and w_n >= MIN_LAMP_PX and h_n >= MIN_LAMP_PX:
                gt_l_off.append(bbox)
            elif cid == CLS_RIGHT_OFF and w_n >= MIN_LAMP_PX and h_n >= MIN_LAMP_PX:
                gt_r_off.append(bbox)

    motors_out = []
    for m_idx, mb in enumerate(gt_motors):
        mx1, my1, mx2, my2 = mb
        mw, mh = max(1.0, mx2 - mx1), max(1.0, my2 - my1)
        px, py = 0.20 * mw, 0.15 * mh

        def inside_motor(lb):
            cx = 0.5 * (lb[0] + lb[2])
            cy = 0.5 * (lb[1] + lb[3])
            return (mx1 - px <= cx <= mx2 + px) and (my1 + 0.20 * mh <= cy <= my2 + py)

        has_l_on = any(inside_motor(b) for b in gt_l_on)
        has_r_on = any(inside_motor(b) for b in gt_r_on)
        has_off_ann = any(inside_motor(b) for b in gt_l_off) or any(inside_motor(b) for b in gt_r_off)
        has_brake_ann = any(inside_motor(b) for b in gt_brakes)

        if has_l_on and has_r_on:
            continue
        elif has_l_on:
            gt_cls = 1
        elif has_r_on:
            gt_cls = 2
        else:
            gt_cls = 0

        motors_out.append({
            "gt_idx": m_idx,
            "bbox": mb,
            "gt_cls": gt_cls,
            "has_off_ann": has_off_ann,
            "has_brake_ann": has_brake_ann,
        })
    return {"w": w, "h": h, "motors": motors_out}


def iou_xyxy(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, ua + ub - inter)


def match_gt_to_pred(gt_motors, pred_motors, iou_thr=0.40):
    pairs = []
    for gi, gm in enumerate(gt_motors):
        for pi, pm in enumerate(pred_motors):
            v = iou_xyxy(gm["bbox"], pm["bbox"])
            if v >= iou_thr:
                pairs.append((v, gi, pi))
    pairs.sort(reverse=True)
    used_g, used_p, out = set(), set(), {}
    for _, gi, pi in pairs:
        if gi not in used_g and pi not in used_p:
            used_g.add(gi)
            used_p.add(pi)
            out[gi] = pred_motors[pi]["bbox"]
    return out


def decide_signal_stage(frame_bgr, motor_bbox, raw_brakes, raw_turns, stage=4):
    if motor_bbox is None:
        return 0, 0.0, 0, False
    h_img, w_img = frame_bgr.shape[:2]
    mx1, my1, mx2, my2 = motor_bbox
    mw, mh = max(1.0, mx2 - mx1), max(1.0, my2 - my1)
    pad_x, pad_y = 0.20 * mw, 0.15 * mh

    has_brake = False
    center_ref_x = 0.5 * (mx1 + mx2)
    center_ref_y = my1 + 0.70 * mh
    bw, bh = 0.25 * mw, 0.14 * mh

    if stage >= 2:
        m_brakes = [
            b for b in raw_brakes
            if (mx1 - pad_x <= 0.5 * (b["bbox"][0] + b["bbox"][2]) <= mx2 + pad_x
                and my1 + 0.30 * mh <= b["bbox"][3] <= my2 + pad_y
                and b["conf"] >= 0.20)
        ]
        if m_brakes:
            m_brakes.sort(key=lambda x: x["conf"], reverse=True)
            bx1, by1, bx2, by2 = m_brakes[0]["bbox"]
            has_brake = True
            center_ref_x = 0.5 * (bx1 + bx2)
            center_ref_y = 0.5 * (by1 + by2)
            bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)

    left_best, right_best = 0.0, 0.0
    max_conf_seen, best_vp, best_hs = 0.0, 0, False

    for t in raw_turns:
        tx1, ty1, tx2, ty2 = t["bbox"]
        tcx, tcy = 0.5 * (tx1 + tx2), 0.5 * (ty1 + ty2)
        if not (mx1 - pad_x <= tcx <= mx2 + pad_x and my1 <= tcy <= my2 + pad_y):
            continue

        max_conf_seen = max(max_conf_seen, t["conf"])
        crop = frame_bgr[max(0, int(ty1)):min(h_img, int(ty2)), max(0, int(tx1)):min(w_img, int(tx2))]
        is_hs, _, v_peak, _, _, _, amb_d = extract_lamp_hotspot(
            crop, min_v_hotspot=HOTSPOT_V, min_contrast=CONTRAST_MIN
        )
        if v_peak > best_vp:
            best_vp = v_peak
        if is_hs:
            best_hs = True

        accepted = False
        if stage <= 2:
            accepted = (t["conf"] >= 0.15)
        else:
            # Stage 3 & 4: Filter spasial ROI ketat di sekitar lampu rem / spakbor belakang
            in_body_y = (my1 + 0.25 * mh <= tcy <= my2 + pad_y)
            if not in_body_y:
                continue
            if has_brake:
                in_cluster_x = (center_ref_x - max(1.90 * bw, 0.38 * mw) <= tcx <= center_ref_x + max(1.90 * bw, 0.38 * mw))
                in_cluster_y = (max(my1 + 0.25 * mh, center_ref_y - max(24.0, 1.35 * bh)) <= tcy <= min(my2, max(my1 + 0.76 * mh, center_ref_y + max(42.0, 2.80 * bh))))
                if not (in_cluster_x and in_cluster_y):
                    continue
            else:
                if not (my1 + 0.40 * mh <= tcy <= my1 + 0.78 * mh):
                    continue

            if stage == 3:
                accepted = (t["conf"] >= CONF_PHOTO)
            else:
                if t["conf"] >= CONF_PHOTO and (is_hs or v_peak >= 215):
                    accepted = True
                elif t["conf"] >= 0.25 and is_hs and v_peak >= 225 and amb_d >= 0.20:
                    accepted = True

        if accepted:
            if tcx < center_ref_x:
                left_best = max(left_best, t["conf"])
            else:
                right_best = max(right_best, t["conf"])

    if left_best > 0.0 and right_best > 0.0:
        pred = 1 if left_best >= right_best else 2
    elif left_best > 0.0:
        pred = 1
    elif right_best > 0.0:
        pred = 2
    else:
        pred = 0
    return pred, max_conf_seen, best_vp, best_hs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join(WORKSPACE_DIR, "data"))
    parser.add_argument("--model", default=os.path.join(WORKSPACE_DIR, "models", "best.pt"))
    parser.add_argument("--max-sein-off", type=int, default=200)
    parser.add_argument("--out-dir", default=os.path.join(CABANG_A_DIR, "full_237"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Model  : {args.model} ({device})")
    print(f"[INFO] Data   : {args.data_dir} (max SEIN OFF = {args.max_sein_off})")
    print(f"[INFO] Output : {args.out_dir}")

    all_pos, all_off_hard, all_off_other = [], [], []
    total_imgs = 0
    for sp in ["train", "valid", "test"]:
        img_dir = os.path.join(args.data_dir, sp, "images")
        lbl_dir = os.path.join(args.data_dir, sp, "labels")
        if not os.path.isdir(img_dir):
            continue
        for fname in sorted(os.listdir(img_dir)):
            stem, ext = os.path.splitext(fname)
            if ext.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            lbl_p = os.path.join(lbl_dir, stem + ".txt")
            if not os.path.isfile(lbl_p):
                continue
            img_p = os.path.join(img_dir, fname)
            parsed = parse_raw_image_motors(img_p, lbl_p)
            if not parsed or not parsed["motors"]:
                continue
            total_imgs += 1
            for m in parsed["motors"]:
                entry = (img_p, fname, sp, m)
                if m["gt_cls"] in (1, 2):
                    all_pos.append(entry)
                elif m["has_off_ann"]:
                    all_off_hard.append(entry)
                else:
                    all_off_other.append(entry)

    # Prioritaskan SEIN OFF hard-negative yang punya anotasi lampu mati & rem
    all_off_hard.sort(key=lambda x: (0 if x[3]["has_brake_ann"] else 1, x[1]))
    all_off_other.sort(key=lambda x: (0 if x[3]["has_brake_ann"] else 1, x[1]))
    selected_off = (all_off_hard + all_off_other)[:args.max_sein_off]
    selected = all_pos + selected_off

    by_img = {}
    for img_p, fname, sp, m in selected:
        by_img.setdefault(img_p, {"name": fname, "split": sp, "motors": []})["motors"].append(m)

    gt_cnt = Counter(LABEL_NAMES[m["gt_cls"]] for _, _, _, m in selected)
    print(f"[DATA] {total_imgs} gambar teranotasi | Terpakai: {len(by_img)} gambar | Total motor: {len(selected)} | {dict(gt_cnt)}")
    print(f"       SEIN OFF pool: hard={len(all_off_hard)}, other={len(all_off_other)} -> diambil {len(selected_off)}")

    model = YOLO(args.model)
    per_motor_rows = []
    matched = 0
    for img_p, rec in sorted(by_img.items()):
        frame = cv2.imread(img_p)
        res = model.predict(frame, imgsz=960, conf=0.10, iou=0.50, device=device, verbose=False)[0]
        pred_motors, raw_brakes, raw_turns = [], [], []
        if res.boxes is not None and len(res.boxes) > 0:
            for box, cid, cf in zip(
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.cls.cpu().numpy().astype(int),
                res.boxes.conf.cpu().numpy(),
            ):
                cname = model.names[int(cid)].lower()
                b_list = [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
                if "motor" in cname and not any(k in cname for k in ["brake", "rem", "turn", "sein", "light"]):
                    if cf >= CONF_MOTOR:
                        pred_motors.append({"bbox": b_list, "conf": float(cf)})
                elif "brake" in cname or "rem" in cname:
                    raw_brakes.append({"bbox": b_list, "conf": float(cf)})
                elif ("turn" in cname or "sein" in cname) and "off" not in cname and "mati" not in cname:
                    raw_turns.append({"bbox": b_list, "conf": float(cf)})

        gt_to_pred = match_gt_to_pred(rec["motors"], pred_motors, iou_thr=0.40)
        for gi, gm in enumerate(rec["motors"]):
            pm_bbox = gt_to_pred.get(gi)
            if pm_bbox is not None:
                matched += 1
            row = {
                "image_name": rec["name"],
                "orig_split": rec["split"],
                "gt_idx": gm["gt_idx"],
                "motor_detected": int(pm_bbox is not None),
                "has_off_ann": int(gm["has_off_ann"]),
                "gt_cls": gm["gt_cls"],
                "gt_label": LABEL_NAMES[gm["gt_cls"]],
            }
            d_conf, d_vp, d_hs = 0.0, 0, False
            for sid, _ in STAGES:
                pc, mc, vp, hs = decide_signal_stage(frame, pm_bbox, raw_brakes, raw_turns, stage=sid)
                row[f"pred_s{sid}"] = pc
                row[f"pred_label_s{sid}"] = LABEL_NAMES[pc]
                if sid == 4:
                    d_conf, d_vp, d_hs = mc, vp, hs
            row["max_turn_conf"] = round(d_conf, 3)
            row["best_v_peak"] = d_vp
            row["best_is_hs"] = int(d_hs)
            per_motor_rows.append(row)

    df = pd.DataFrame(per_motor_rows)
    df.to_csv(os.path.join(args.out_dir, "detail_prediksi_full237.csv"), index=False, encoding="utf-8-sig")

    summary_rows, cm_dict = [], {}
    prev_f1, base_f1 = None, None
    y_true = df["gt_cls"].to_numpy()
    for sid, sname in STAGES:
        y_pred = df[f"pred_s{sid}"].to_numpy()
        acc = accuracy_score(y_true, y_pred) * 100.0
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)
        p, r, f1 = p * 100.0, r * 100.0, f1 * 100.0
        if base_f1 is None:
            base_f1 = f1
        d_f1 = 0.0 if prev_f1 is None else (f1 - prev_f1)
        c_f1 = f1 - base_f1
        prev_f1 = f1

        fp_sein = int(((y_true == 0) & (y_pred != 0)).sum())
        wrong_side = int((((y_true == 1) & (y_pred == 2)) | ((y_true == 2) & (y_pred == 1))).sum())
        fn_sein = int((((y_true != 0) & (y_pred == 0))).sum())
        cm_dict[sid] = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        summary_rows.append({
            "Tahap": sid,
            "Konfigurasi": sname,
            "Accuracy (%)": round(acc, 2),
            "Macro-F1 (%)": round(f1, 2),
            "Precision (%)": round(p, 2),
            "Recall (%)": round(r, 2),
            "Delta F1": f"{d_f1:+.2f}" if sid > 1 else "0.00",
            "Cumu Delta F1": f"{c_f1:+.2f}" if sid > 1 else "0.00",
            "FP Sein": fp_sein,
            "Salah Sisi": wrong_side,
            "FN Sein": fn_sein,
        })

    pd.DataFrame(summary_rows).to_csv(os.path.join(args.out_dir, "tabel_ablation_full237.csv"), index=False, encoding="utf-8-sig")

    md = [
        "# Tabel Evaluasi Kuantitatif Cabang A — Korpus Penuh `data/` (237 Gambar, `models/best.pt`)",
        "",
        f"- Total Motor Diuji: **{len(df)}** (Matched YOLO26s-seg: **{matched}/{len(df)}**)",
        f"- Distribusi GT: `{dict(df['gt_label'].value_counts())}`",
        "- **Catatan Transparansi:** Mencakup seluruh split `train + valid + test` Roboflow v7 (bukan *held-out test* ulang untuk `YOLO26s-seg`, dipakai untuk membandingkan logika Tahap 1–4 pada sampel besar).",
        "",
        "| Tahap | Konfigurasi | Accuracy (%) | Macro-F1 (%) | Precision (%) | Recall (%) | Delta F1 | Cumu Delta F1 | FP Sein | Salah Sisi | FN Sein |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        md.append(f"| {r['Tahap']} | {r['Konfigurasi']} | {r['Accuracy (%)']:.2f} | {r['Macro-F1 (%)']:.2f} | {r['Precision (%)']:.2f} | {r['Recall (%)']:.2f} | {r['Delta F1']} | {r['Cumu Delta F1']} | {r['FP Sein']} | {r['Salah Sisi']} | {r['FN Sein']} |")
    with open(os.path.join(args.out_dir, "tabel_ablation_full237.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    # Charts
    short_labels = ["1. Baseline\n(Bbox Mid)", "2. + Sumbu\nLampu Rem", "3. + Filter ROI\n& Conf", "4. + HSV Hotspot\n(Full Cabang A)"]
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    x = np.arange(len(summary_rows))
    w = 0.34
    accs = [r["Accuracy (%)"] for r in summary_rows]
    f1s = [r["Macro-F1 (%)"] for r in summary_rows]
    b1 = ax.bar(x - w / 2, accs, w, label="Accuracy (%)", color="#0284c7", edgecolor="#0b2240", linewidth=0.8)
    b2 = ax.bar(x + w / 2, f1s, w, label="Macro-F1 (%)", color="#10b981", edgecolor="#065f46", linewidth=0.8)
    for bar, val in zip(b1, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for bar, val, r in zip(b2, f1s, summary_rows):
        dtxt = "" if r["Tahap"] == 1 else f"\n({r['Delta F1']})"
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%{dtxt}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065f46")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_ylabel("Skor (%)", fontsize=10.5, fontweight="bold")
    ax.set_title(f"Evaluasi Kuantitatif Cabang A — Korpus Penuh data/ (n={len(df)} motor)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "chart_ablation_full237_300dpi.png"), dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.1), dpi=300)
    cm_lbls = ["OFF", "KIRI", "KANAN"]
    for idx, (sid, _) in enumerate(STAGES):
        ax = axes[idx]
        cm = cm_dict[sid]
        vmax = max(1, int(cm.max()))
        ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=vmax)
        ax.set_xticks(np.arange(3)); ax.set_yticks(np.arange(3))
        ax.set_xticklabels(cm_lbls, fontsize=9); ax.set_yticklabels(cm_lbls, fontsize=9)
        for ri in range(3):
            for ci in range(3):
                v = int(cm[ri, ci])
                ax.text(ci, ri, str(v), ha="center", va="center", color=("white" if v > vmax * 0.55 else "#0f172a"), fontsize=11, fontweight="bold")
        ax.set_title(short_labels[idx].replace("\n", " ") + f"\nAcc={summary_rows[idx]['Accuracy (%)']:.1f}% | F1={summary_rows[idx]['Macro-F1 (%)']:.1f}%", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Prediksi")
        if idx == 0:
            ax.set_ylabel("Ground Truth")
    plt.suptitle(f"Confusion Matrix 3 Kelas — Cabang A Korpus Penuh data/ (n={len(df)} motor)", fontsize=12, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "confusion_matrix_full237_300dpi.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\n" + "\n".join(md))
    print(f"[SELESAI] Semua output tersimpan di: {args.out_dir}")


if __name__ == "__main__":
    main()
