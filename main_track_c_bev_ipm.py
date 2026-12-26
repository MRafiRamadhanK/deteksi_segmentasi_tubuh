"""
=============================================================================
METODE 3: BIRD'S EYE VIEW / INVERSE PERSPECTIVE MAPPING (IPM)
File: main_track_c_bev_ipm.py
=============================================================================
Konsep Utama:
  - Pada citra kamera 2D biasa, distorsi perspektif trapesium jalan menyebabkan
    gerakan maju kamera memicu efek optic-flow mengembang (looming effect).
  - Melalui Inverse Perspective Mapping (IPM), bidang tanah diproyeksikan secara
    homografi ke tampilan ortografis tampak atas (Bird's Eye View / Top-Down).
  - Pada tampilan tampak atas (BEV):
      * Sumbu Y adalah gerakan longitudinal murni (maju/mundur).
      * Sumbu X adalah pergeseran lateral murni (ke kanan / ke kiri).
      * Skala jarak seragam (1 meter di depan = sejumlah piksel konstan),
        tidak terdistorsi oleh jarak dekat atau jauh.
  - Dilengkapi RADAR MINIMAP BEV real-time interaktif di pojok kanan atas!

Fitur & Kontrol Interaktif:
  - Spasi             : Pause / Play freeze
  - Panah Kanan / 'd' : Skip +5 Detik (Mode Video)
  - Panah Kiri / 'a'  : Rewind -5 Detik (Mode Video)
  - 'c'               : Ganti Source Langsung (Video <-> Kamera USB / Webcam)
  - 'f'               : Toggle Uncapped GPU Speed <-> Normal Video FPS Sync
  - 'b'               : Toggle Tampilan Radar Minimap BEV
  - 'm'               : Toggle Visualisasi Overlay Mask Segmentasi (GPU Tensor)
  - 'h'               : Toggle Garis Batas Horizon ROI (Langit)
  - '[' / ']'         : Geser Batas Horizon ROI Naik / Turun secara Real-Time
  - 'w'               : Toggle Visualisasi Kotak Spatial ROI & Sayap Spakbor
  - 's'               : Simpan Snapshot Layar
  - 'r'               : Mulai / Berhenti Rekam Hasil Deteksi ke 1 File Video (.mp4)
  - 'q'               : Keluar

Cara Export 1 File Video Hasil Deteksi untuk Dosen (H.264 MP4 siap WhatsApp/HP):
  - Rekam interaktif saat jalan (tekan 'R')  : python main_track_c_bev_ipm.py --width 1280
  - Render otomatis 1 video penuh (headless) : python main_track_c_bev_ipm.py --source videodataset/ringroad_maghrib.MP4 --save-video recordings/demo_dosen.mp4 --width 1280 --no-display
  - Render potongan 30 detik mulai detik 10  : python main_track_c_bev_ipm.py --source videodataset/ringroad_maghrib.MP4 --save-video recordings/demo_30s.mp4 --start-sec 10 --duration 30 --width 1280 --no-display

Cara Menjalankan dengan Kamera Langsung (USB Camera / Webcam Laptop):
  - Otomatis cari kamera USB / Laptop : python main_track_c_bev_ipm.py --camera 0
  - Kamera eksternal USB (indeks 1)   : python main_track_c_bev_ipm.py --camera 1
  - Atau lewat argumen --source       : python main_track_c_bev_ipm.py --source 0
=============================================================================
"""

import os
import sys
import json
import time
import math
import queue
import threading
import argparse
from datetime import datetime
from collections import deque
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO

SEQ_LEN = 20
FEAT_DIM = 10
DEFAULT_SEQ_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "jalur_b_temporal_bigru.pt")

# Batasi thread spinning CPU pada OpenCV & PyTorch agar CPU tidak melonjak 80-100%
cv2.setNumThreads(2)
torch.set_num_threads(2)
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


def resolve_default_model_path():
    """Pilih model tercepat secara otomatis: Rectangular TensorRT -> Square TensorRT -> PyTorch."""
    for cand in [
        "models/best_rect_384x960.engine",
        "models/best_rect_416x960.engine",
        "models/best.engine",
        "models/best.pt",
    ]:
        if os.path.exists(cand):
            return cand
    return "models/best.pt"


def read_engine_imgsz(engine_path):
    """Membaca dimensi input [H, W] yang tertanam pada header JSON file TensorRT .engine."""
    try:
        with open(engine_path, "rb") as f:
            n = int.from_bytes(f.read(4), "little")
            meta = json.loads(f.read(n).decode("utf-8"))
            imgsz = meta.get("imgsz")
            if isinstance(imgsz, (list, tuple)) and len(imgsz) == 2:
                return int(imgsz[0]), int(imgsz[1])
            if isinstance(imgsz, int):
                return imgsz, imgsz
    except Exception:
        pass
    return None


def parse_args():
    parser = argparse.ArgumentParser(description="Metode 3: Bird's Eye View Ground Plane Tracking (Video & Live USB Camera)")
    parser.add_argument("--source", type=str, default="videodataset/ringroad_maghrib.mp4",
                        help="Path file video ATAU indeks kamera ('0', '1', 'cam', 'usb')")
    parser.add_argument("--camera", "-c", type=int, default=None,
                        help="Gunakan kamera langsung yang dicolok ke laptop (contoh: --camera 0 atau --camera 1 untuk kamera USB eksternal)")
    parser.add_argument("--cam-width", type=int, default=1280, help="Resolusi lebar kamera USB/Webcam (default: 1280)")
    parser.add_argument("--cam-height", type=int, default=720, help="Resolusi tinggi kamera USB/Webcam (default: 720)")
    parser.add_argument("--cam-fps", type=int, default=30, help="Target FPS kamera USB/Webcam (default: 30)")
    default_model = resolve_default_model_path()
    parser.add_argument("--model", type=str, default=default_model, help="Path model YOLO26s-seg (.engine TensorRT atau .pt)")
    parser.add_argument("--conf-motor", type=float, default=0.20, help="Confidence threshold motor (default: 0.20)")
    parser.add_argument("--conf-near", type=float, default=0.42, help="Conf threshold lampu dekat (default: 0.42)")
    parser.add_argument("--conf-far", type=float, default=0.52, help="Conf threshold lampu luar (default: 0.52)")
    parser.add_argument("--hotspot-v", type=int, default=220, help="Ambang batas V core hotspot (default: 220)")
    parser.add_argument("--contrast-min", type=float, default=1.15, help="Rasio kontras minimum (default: 1.15)")
    parser.add_argument("--width", type=int, default=0, help="Lebar visualisasi (0 = native resolusi asli tanpa resize, default: 0)")
    parser.add_argument("--imgsz", type=int, default=None, help="Resolusi input inferensi YOLO (default: None / auto 640)")
    parser.add_argument("--hold", type=int, default=0, help="Hold frame anti-flicker (default: auto)")
    parser.add_argument("--horizon", type=float, default=0.32, help="Proporsi bagian atas/langit yang di-skip YOLO (default: 0.32 = 32%% atas)")
    parser.add_argument("--sync-fps", action="store_true", default=False, help="Sinkronkan jeda frame dengan FPS asli video (default: False agar GPU bekerja maksimal tanpa jeda)")
    parser.add_argument("--show-horizon", action="store_true", default=True, help="Tampilkan garis batas Horizon ROI")
    parser.add_argument("--show-mask", action="store_true", default=True, help="Tampilkan overlay mask segmentasi YOLO26s-seg")
    parser.add_argument("--show-wings", action="store_true", default=False, help="Tampilkan visualisasi kotak ROI")
    parser.add_argument("--show-bev", action="store_true", default=True, help="Tampilkan minimap Bird's Eye View")
    parser.add_argument("--save-video", "-o", type=str, default=None,
                        help="Langsung rekam/export hasil deteksi ke 1 file .mp4 (contoh: recordings/demo_dosen.mp4 atau 'auto')")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Mulai render dari detik ke-N (khusus mode video, default: 0)")
    parser.add_argument("--duration", type=float, default=0.0, help="Batas durasi video hasil export dalam detik (0 = sampai akhir video)")
    parser.add_argument("--no-display", action="store_true", default=False, help="Render tanpa membuka jendela preview (lebih cepat untuk export video)")
    parser.add_argument("--desktop", action="store_true", default=False, help="Jalankan pada jendela OpenCV Desktop lama (default: buka Web App di browser)")
    parser.add_argument("--port", type=int, default=5000, help="Port server Web App browser (default: 5000)")
    parser.add_argument("--no-browser", action="store_true", default=False, help="Jalankan Web App tanpa otomatis membuka tab browser")
    return parser.parse_args()


def is_key_right(k):
    if k == -1: return False
    return k in [2555904, 65363, 83] or (k & 0xFF) in [83, ord('d'), ord('D'), ord('l'), ord('L')]


def is_key_left(k):
    if k == -1: return False
    return k in [2424832, 65361, 81] or (k & 0xFF) in [81, ord('a'), ord('A'), ord('j'), ord('J')]


def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea + 1e-6)


class MotorAssociationTracker:
    def __init__(self, iou_thresh=0.25, max_distance=130):
        self.next_id = 1
        self.tracks = {}
        self.iou_thresh = iou_thresh
        self.max_distance = max_distance

    def update(self, detected_boxes, frame_h=1080):
        matched = {}
        unmatched_dets = list(range(len(detected_boxes)))
        eff_max_dist = self.max_distance * (float(frame_h) / 1080.0)

        for tid, tdata in list(self.tracks.items()):
            best_iou = 0.0
            best_idx = -1
            for d_idx in unmatched_dets:
                iou = compute_iou(tdata["bbox"], detected_boxes[d_idx])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = d_idx
            if best_iou >= self.iou_thresh and best_idx != -1:
                matched[best_idx] = tid
                self.tracks[tid]["bbox"] = detected_boxes[best_idx]
                self.tracks[tid]["miss"] = 0
                unmatched_dets.remove(best_idx)
            else:
                t_cx = (tdata["bbox"][0] + tdata["bbox"][2]) / 2.0
                t_cy = (tdata["bbox"][1] + tdata["bbox"][3]) / 2.0
                best_dist = float("inf")
                best_dist_idx = -1
                for d_idx in unmatched_dets:
                    dbox = detected_boxes[d_idx]
                    d_cx = (dbox[0] + dbox[2]) / 2.0
                    d_cy = (dbox[1] + dbox[3]) / 2.0
                    dist = math.hypot(d_cx - t_cx, d_cy - t_cy)
                    if dist < best_dist and dist < eff_max_dist:
                        best_dist = dist
                        best_dist_idx = d_idx
                if best_dist_idx != -1:
                    matched[best_dist_idx] = tid
                    self.tracks[tid]["bbox"] = detected_boxes[best_dist_idx]
                    self.tracks[tid]["miss"] = 0
                    unmatched_dets.remove(best_dist_idx)
                else:
                    self.tracks[tid]["miss"] += 1

        for d_idx in unmatched_dets:
            new_id = self.next_id
            self.next_id += 1
            matched[d_idx] = new_id
            self.tracks[new_id] = {"bbox": detected_boxes[d_idx], "miss": 0}

        for tid in list(self.tracks.keys()):
            if self.tracks[tid]["miss"] > 35:
                del self.tracks[tid]

        return [matched[i] for i in range(len(detected_boxes))]


class AutoHorizonCalibrator:
    """
    Kalibrasi mandiri titik hilang optik jalan (Optical Vanishing Point cx, y_vp)
    secara online dari lintasan objek motor tegak yang melintas secara longitudinal.
    Menghilangkan kebocoran paralaks radial saat menyalip atau berpapasan.
    """
    def __init__(self, orig_w=1920, orig_h=1080, init_y_ratio=0.425):
        self.w = float(orig_w)
        self.h = float(orig_h)
        self.cx = 0.50 * self.w
        self.y_vp = float(init_y_ratio) * self.h
        self.samples = deque(maxlen=45)

    def observe_ray(self, u1: float, v1: float, u2: float, v2: float, bank_deg: float):
        dv = v2 - v1
        du = u2 - u1
        scale_h = self.h / 1080.0
        # Hanya gunakan lintasan mendekat/menjauh yang cukup panjang di sisi kiri/kanan dari motor tegak
        if abs(dv) < (28.0 * scale_h) or abs(u2 - self.cx) < 0.12 * self.w or abs(bank_deg) > 10.0:
            return
        if abs(du) < (2.5 * scale_h):
            return
        v_est = v1 + (self.cx - u1) * (dv / du)
        if 0.33 * self.h <= v_est <= 0.54 * self.h:
            self.samples.append(float(v_est))
            if len(self.samples) >= 3:
                med = float(np.median(self.samples))
                self.y_vp = 0.65 * self.y_vp + 0.35 * med


def extract_intrinsic_motor_cues(masks_gpu, mask_idx, motor_bbox, y_horizon, h_orig, w_orig,
                                 brake_bbox=None, fallback_lean_deg=0.0):
    """
    Jalur A — Target-Centric Intrinsic 3D Cues (Murni 1 Kamera, < 0.3 ms di GPU):
      1. Rear-Tire Mask Contact X: Titik kontak ban belakang pada 22% bagian bawah mask motor.
      2. Allocentric-Compensated Banking Roll Angle: Kemiringan sumbu utama mask motor yang
         dikompensasi terhadap kemiringan perspektif sudut pandang lensa (viewing ray).
      3. Egocentric Taillight Eccentricity: Pergeseran posisi lampu rem terhadap pusat massa
         mask bodi motor untuk membedakan motor disalip lurus vs benar-benar berbelok.
      4. Border-Clipping Guard: Mendeteksi saat bodi/ban motor terpotong tepi bawah/samping layar.
    """
    mx1, my1, mx2, my2 = motor_bbox
    mw = max(1.0, float(mx2 - mx1))
    mh = max(1.0, float(my2 - my1))
    bbox_cx = 0.5 * (mx1 + mx2)
    aspect_wh = mw / mh
    view_ray = (bbox_cx - 0.5 * w_orig) / max(1.0, 0.5 * w_orig)  # [-1.0 kiri .. +1.0 kanan]

    scale_h = float(h_orig) / 1080.0
    is_side_clipped = (
        mx1 <= int(0.022 * w_orig)
        or mx2 >= int(0.978 * w_orig)
    )
    is_bottom_clipped = (my2 >= int(0.965 * h_orig))
    is_border_clipped = is_side_clipped or is_bottom_clipped
    anchor_mode = "tire"

    tire_x = bbox_cx
    reg_tilt_deg = 0.0
    has_clean_mask = False
    mask_cx_full = bbox_cx

    if masks_gpu is not None and mask_idx is not None and 0 <= mask_idx < masks_gpu.shape[0]:
        hm, wm = masks_gpu.shape[1], masks_gpu.shape[2]
        h_roi = max(2, h_orig - y_horizon)
        w_roi = max(2, w_orig)
        gain = min(hm / float(h_roi), wm / float(w_roi))
        pad_w = (wm - w_roi * gain) * 0.5
        pad_h = (hm - h_roi * gain) * 0.5

        kx1 = int(max(0, math.floor(mx1 * gain + pad_w)))
        kx2 = int(min(wm, math.ceil(mx2 * gain + pad_w)))
        ky1 = int(max(0, math.floor((max(y_horizon, my1) - y_horizon) * gain + pad_h)))
        ky2 = int(min(hm, math.ceil((max(y_horizon, my2) - y_horizon) * gain + pad_h)))

        if (kx2 - kx1) >= 4 and (ky2 - ky1) >= 6:
            with torch.no_grad():
                sub = masks_gpu[mask_idx, ky1:ky2, kx1:kx2] > 0.45
                ys, xs = torch.where(sub)
                if ys.numel() >= 16:
                    has_clean_mask = True
                    xs_f = xs.float()
                    ys_f = ys.float()
                    cx_m = float(xs_f.mean().item())
                    cy_m = float(ys_f.mean().item())
                    up_y = cy_m - ys_f
                    dx_m = xs_f - cx_m
                    var_y = float((up_y * up_y).mean().item())
                    if var_y > 1e-3:
                        cov_xy = float((dx_m * up_y).mean().item())
                        reg_tilt_deg = float(np.clip(math.degrees(math.atan(cov_xy / var_y)), -35.0, 35.0))

                    mask_cx_full = ((kx1 + cx_m) - pad_w) / max(1e-6, gain)

                    if not is_border_clipped:
                        h_sub = float(ky2 - ky1)
                        bot_sel = ys_f >= (0.78 * h_sub)
                        if int(bot_sel.sum().item()) >= 4:
                            bot_cx = float(xs_f[bot_sel].mean().item())
                            raw_tire_x = ((kx1 + bot_cx) - pad_w) / max(1e-6, gain)
                            tire_x = float(np.clip(0.65 * raw_tire_x + 0.35 * bbox_cx, mx1 + 0.15 * mw, mx2 - 0.15 * mw))

    if is_bottom_clipped and not is_side_clipped:
        if brake_bbox is not None:
            tire_x = float(0.5 * (brake_bbox[0] + brake_bbox[2]))
            anchor_mode = "brake_bottom"
        elif has_clean_mask:
            tire_x = float(mask_cx_full)
            anchor_mode = "mask_bottom"
        else:
            tire_x = float(bbox_cx)
            anchor_mode = "bbox_bottom"

    if has_clean_mask:
        bank_deg = float(np.clip(reg_tilt_deg + 14.0 * view_ray, -28.0, 28.0))
        visual_lean_deg = float(np.clip(0.65 * bank_deg + 0.35 * fallback_lean_deg, -25.0, 25.0))
    else:
        bank_deg = float(np.clip(fallback_lean_deg, -25.0, 25.0))
        visual_lean_deg = bank_deg

    yaw_ecc_score = 0.0
    has_yaw_ecc = False
    if brake_bbox is not None and mh >= (65.0 * scale_h) and not is_side_clipped:
        bcx = 0.5 * (brake_bbox[0] + brake_bbox[2])
        raw_ecc = (bcx - mask_cx_full) / mw
        # Kompensasi sudut pandang allocentric: motor lurus di sisi kanan memiliki raw_ecc ~ +0.30 * view_ray
        ego_ecc = raw_ecc - 0.30 * view_ray
        # Nilai positif = moncong mengarah ke kanan; nilai negatif = moncong mengarah ke kiri
        yaw_ecc_score = float(np.clip(-ego_ecc, -0.45, 0.45))
        has_yaw_ecc = True

    return {
        "tire_x": tire_x,
        "tire_y": float(my2),
        "mh": mh,
        "mw": mw,
        "aspect_wh": aspect_wh,
        "view_ray": view_ray,
        "bank_deg": bank_deg,
        "visual_lean_deg": visual_lean_deg,
        "yaw_ecc_score": yaw_ecc_score,
        "has_yaw_ecc": has_yaw_ecc,
        "has_clean_mask": has_clean_mask,
        "is_border_clipped": is_border_clipped,
        "is_side_clipped": is_side_clipped,
        "is_bottom_clipped": is_bottom_clipped,
        "anchor_mode": anchor_mode,
    }


def compute_step_crowd_ego_du_with_count(active_dt_trackers):
    """
    Collective Multi-Motor Motion Consensus:
    Konsensus frame-to-frame (step) pergeseran sudut kamera perekam (ego-pan)
    dari seluruh objek motor aktif setelah dibersihkan dari paralaks longitudinal.
    """
    vals = [
        dt.step_du_corr_norm
        for dt in active_dt_trackers
        if len(dt.kin_history) >= 3 and not dt.last_border_clipped
    ]
    n = len(vals)
    if n < 2:
        return 0.0, n
    if n == 2:
        if vals[0] * vals[1] > 0:
            return 0.85 * math.copysign(min(abs(vals[0]), abs(vals[1])), vals[0]), n
        return 0.0, n
    med = float(np.median(vals))
    if abs(med) < 1e-5:
        return 0.0, n
    same_sign = sum(1 for v in vals if v * med > 0)
    return (0.88 * med if (same_sign / float(n)) >= 0.65 else 0.0), n


def compute_step_crowd_ego_du(active_dt_trackers) -> float:
    ego_du, _ = compute_step_crowd_ego_du_with_count(active_dt_trackers)
    return ego_du


class BackgroundEgoFlow:
    """
    Estimasi ego-pan horizontal kamera dari sparse optical flow background
    (dengan area motor di-masking) sebagai fallback saat konsensus keramaian < 2 motor.
    """
    def __init__(self, target_w: int = 480, alpha: float = 0.28, gain: float = 0.88):
        self.target_w = int(target_w)
        self.alpha = float(alpha)
        self.gain = float(gain)
        self.prev_gray = None
        self.smooth_du_norm = 0.0

    def reset(self):
        self.prev_gray = None
        self.smooth_du_norm = 0.0

    def update(self, frame_bgr, motor_boxes, y_horizon: int, compute_flow: bool = True) -> float:
        if frame_bgr is None or frame_bgr.size == 0:
            return 0.0
        h_orig, w_orig = frame_bgr.shape[:2]
        if w_orig > self.target_w:
            scale = self.target_w / float(w_orig)
            sw = self.target_w
            sh = max(2, int(round(h_orig * scale)))
            small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_LINEAR)
        else:
            scale = 1.0
            small = frame_bgr
            sw, sh = w_orig, h_orig

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None or self.prev_gray.shape != gray.shape or not compute_flow:
            self.prev_gray = gray
            if not compute_flow:
                self.smooth_du_norm *= 0.7
            return 0.0

        mask = np.full((sh, sw), 255, dtype=np.uint8)
        mask[:int(0.10 * sh), :] = 0
        mask[int(0.84 * sh):, :] = 0
        for box in motor_boxes:
            mx1, my1, mx2, my2 = box
            mw = max(1, mx2 - mx1)
            mh = max(1, my2 - my1)
            px = int(0.15 * mw)
            py = int(0.12 * mh)
            ex1 = max(0, int((mx1 - px) * scale))
            ex2 = min(sw, int((mx2 + px) * scale))
            ey2 = min(sh, int((my2 + py) * scale))
            if my1 <= y_horizon + int(0.04 * h_orig):
                ey1 = 0
            else:
                ey1 = max(0, int((my1 - py) * scale))
            if ex2 > ex1 and ey2 > ey1:
                mask[ey1:ey2, ex1:ex2] = 0

        pts = cv2.goodFeaturesToTrack(
            self.prev_gray,
            maxCorners=160,
            qualityLevel=0.015,
            minDistance=14,
            mask=mask,
            blockSize=5,
        )
        if pts is None or len(pts) < 12:
            self.prev_gray = gray
            self.smooth_du_norm *= 0.8
            return 0.0

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            gray,
            pts,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        if next_pts is None or status is None:
            self.prev_gray = gray
            self.smooth_du_norm *= 0.8
            return 0.0

        st = status.ravel() == 1
        p0_list, p1_list = [], []
        for idx, ok_flag in enumerate(st):
            if not ok_flag:
                continue
            nx, ny = int(round(next_pts[idx, 0, 0])), int(round(next_pts[idx, 0, 1]))
            if 0 <= nx < sw and 0 <= ny < sh and mask[ny, nx] > 0:
                p0_list.append(pts[idx, 0])
                p1_list.append(next_pts[idx, 0])

        if len(p0_list) < 10:
            self.prev_gray = gray
            self.smooth_du_norm *= 0.8
            return 0.0

        p0 = np.asarray(p0_list, dtype=np.float32)
        p1 = np.asarray(p1_list, dtype=np.float32)
        M, inliers = cv2.estimateAffinePartial2D(
            p0,
            p1,
            method=cv2.RANSAC,
            ransacReprojThreshold=2.5,
            maxIters=500,
            confidence=0.99,
        )
        if M is None or inliers is None:
            self.prev_gray = gray
            self.smooth_du_norm *= 0.8
            return 0.0

        inlier_cnt = int(inliers.sum())
        scale_est = math.hypot(float(M[0, 0]), float(M[0, 1]))
        if inlier_cnt < 8 or (inlier_cnt / float(len(p0))) < 0.45 or not (0.90 <= scale_est <= 1.12):
            self.prev_gray = gray
            self.smooth_du_norm *= 0.8
            return 0.0

        cx, cy = 0.5 * sw, 0.5 * sh
        du_center = (float(M[0, 0]) * cx + float(M[0, 1]) * cy + float(M[0, 2])) - cx
        raw_du_norm = float(np.clip(du_center / float(sw), -0.08, 0.08))
        self.smooth_du_norm = (1.0 - self.alpha) * self.smooth_du_norm + self.alpha * raw_du_norm
        self.prev_gray = gray
        if abs(self.smooth_du_norm) < 1e-4:
            return 0.0
        return float(self.gain * self.smooth_du_norm)


class BirdEyeViewProjector:
    """
    Mengelola transformasi homografi IPM dari bidang kamera ke bidang tanah tampak atas (BEV)
    yang terkunci secara geometris pada titik hilang jalan (Optical Vanishing Point cx, y_vp).
    """
    def __init__(self, orig_w=1920, orig_h=1080, bev_w=280, bev_h=340, y_vp_ratio=0.425):
        self.orig_w = orig_w
        self.orig_h = orig_h
        self.bev_w = bev_w
        self.bev_h = bev_h
        self.cx = 0.50 * orig_w
        self.y_vp = float(y_vp_ratio) * orig_h
        self._build_homography()

    def _build_homography(self):
        src_y_bot = 0.96 * self.orig_h
        src_half_bot = 0.42 * self.orig_w
        src_y_top = max(self.y_vp + 0.055 * self.orig_h, 0.485 * self.orig_h)
        denom = max(20.0, src_y_bot - self.y_vp)
        src_half_top = max(0.035 * self.orig_w, src_half_bot * ((src_y_top - self.y_vp) / denom))

        src = np.float32([
            [self.cx - src_half_top, src_y_top],
            [self.cx + src_half_top, src_y_top],
            [self.cx + src_half_bot, src_y_bot],
            [self.cx - src_half_bot, src_y_bot],
        ])
        dst = np.float32([
            [self.bev_w * 0.22, self.bev_h * 0.08],
            [self.bev_w * 0.78, self.bev_h * 0.08],
            [self.bev_w * 0.78, self.bev_h * 0.92],
            [self.bev_w * 0.22, self.bev_h * 0.92],
        ])
        self.H_ipm = cv2.getPerspectiveTransform(src, dst)
        self.H_inv = cv2.getPerspectiveTransform(dst, src)

    def update_vanishing_point(self, cx: float, y_vp: float):
        if abs(y_vp - self.y_vp) > 1.5 or abs(cx - self.cx) > 1.5:
            self.cx = float(cx)
            self.y_vp = float(y_vp)
            self._build_homography()

    def project_point(self, px, py):
        pt = np.array([[[float(px), float(py)]]], dtype=np.float32)
        pt_bev = cv2.perspectiveTransform(pt, self.H_ipm)[0][0]
        return float(pt_bev[0]), float(pt_bev[1])


class DilatedTCNBlock(nn.Module):
    """Residual Dilated 1D Temporal Convolution untuk menangkap turunan gerak multi-skala."""
    def __init__(self, channels: int, dilation: int = 2, dropout: float = 0.10):
        super().__init__()
        pad = dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=pad, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, dilation=1)
        self.norm2 = nn.GroupNorm(8, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.gelu(self.norm1(self.conv1(x)))
        out = self.drop(out)
        out = self.norm2(self.conv2(out))
        return F.gelu(out + x)


class SpatioTemporalManeuverNet(nn.Module):
    """
    Jaringan Klasifikasi Manuver Motor Murni Monokular (FP32, ~53K parameter):
      Input  : Tensor (B, T=20, F=10)
      Output : (logits [B, 3], attn_weights [B, T])
    """
    def __init__(self, in_features: int = FEAT_DIM, hidden_dim: int = 48, num_classes: int = 3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_features, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
        )
        self.tcn = DilatedTCNBlock(hidden_dim, dilation=2, dropout=0.10)
        self.bigru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        gru_out_dim = hidden_dim * 2
        self.attn_proj = nn.Linear(gru_out_dim, hidden_dim)
        self.attn_score = nn.Linear(hidden_dim, 1, bias=False)
        self.head = nn.Sequential(
            nn.Linear(gru_out_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor):
        feat = x.transpose(1, 2)
        feat = self.tcn(self.stem(feat))
        seq = feat.transpose(1, 2)
        gru_out, _ = self.bigru(seq)

        scores = self.attn_score(torch.tanh(self.attn_proj(gru_out))).squeeze(-1)
        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), gru_out).squeeze(1)

        logits = self.head(context)
        return logits, attn_weights


def build_sequence_tensor_from_window(window_steps, vp_w: float, vp_h: float, y_vp: float) -> np.ndarray:
    """
    Mengubah riwayat 20 frame dari 1 motor menjadi matriks fitur ternormalisasi (20, 10)
    yang invarian terhadap posisi lajur awal (translation-invariant).
    """
    seq = np.zeros((SEQ_LEN, FEAT_DIM), dtype=np.float32)
    base = window_steps[0]
    u0, v0, mh0, wh0 = base["u"], base["v"], max(12.0, base["mh"]), base["wh"]
    x_lat0 = base["x_lat"]

    cum_du_corr = 0.0
    cum_ego_du = 0.0

    for t_idx, st in enumerate(window_steps):
        step_du_corr = st["step_du_corr_norm"]
        step_ego_du = st["ego_du_norm"]
        if t_idx > 0:
            cum_du_corr += step_du_corr
            cum_ego_du += step_ego_du

        denom = max(0.15 * vp_h, 0.5 * (st["v"] + v0) - y_vp)
        net_x_lat = ((cum_du_corr - cum_ego_du) * vp_w) / denom
        cum_x_lat = st["x_lat"] - x_lat0
        dh_rate = (st["mh"] - mh0) / mh0
        dv_norm = (st["v"] - v0) / max(1.0, 0.20 * vp_h)
        bank_norm = st["bank"] / 18.0
        yaw_norm = st["yaw"] / 0.20
        dwh_norm = (st["wh"] - wh0) / 0.20
        vray_norm = st["vray"]

        seq[t_idx, 0] = float(np.clip(step_du_corr * 35.0, -3.5, 3.5))
        seq[t_idx, 1] = float(np.clip(cum_x_lat / 0.25, -4.0, 4.0))
        seq[t_idx, 2] = float(np.clip(step_ego_du * 35.0, -3.5, 3.5))
        seq[t_idx, 3] = float(np.clip(net_x_lat / 0.25, -4.0, 4.0))
        seq[t_idx, 4] = float(np.clip(dh_rate, -1.5, 2.5))
        seq[t_idx, 5] = float(np.clip(dv_norm, -3.0, 3.0))
        seq[t_idx, 6] = float(np.clip(bank_norm, -2.5, 2.5))
        seq[t_idx, 7] = float(np.clip(yaw_norm, -2.5, 2.5))
        seq[t_idx, 8] = float(np.clip(dwh_norm, -2.5, 2.5))
        seq[t_idx, 9] = float(np.clip(vray_norm, -1.2, 1.2))

    return seq


def load_temporal_maneuver_net(weights_path: str = DEFAULT_SEQ_WEIGHTS, device: str = "cuda:0"):
    """Memuat model TCN + BiGRU + Self-Attention dalam mode eval FP32 beserta 1x warmup."""
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"Bobot model sekuens TCN+BiGRU tidak ditemukan di '{weights_path}'. "
            f"Jalankan: python main_jalur_b_temporal_dl.py --retrain"
        )
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    net = SpatioTemporalManeuverNet(
        in_features=ckpt.get("feat_dim", FEAT_DIM),
        hidden_dim=ckpt.get("hidden_dim", 48),
        num_classes=3,
    ).to(device)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    with torch.no_grad():
        net(torch.zeros((2, SEQ_LEN, FEAT_DIM), dtype=torch.float32, device=device))
    return net, float(ckpt.get("macro_f1", 0.0))


class DeepTemporalMotorTracker:
    """
    Pelacak sekuens spasio-temporal tiap motor untuk dievaluasi secara batch
    di GPU menggunakan `SpatioTemporalManeuverNet` (TCN + BiGRU + Self-Attention).
    """
    def __init__(self, history_len: int = 35):
        self.bev_history = deque(maxlen=history_len)
        self.kin_history = deque(maxlen=history_len)
        self.seq_steps = deque(maxlen=SEQ_LEN)

        self.smooth_bev_x = None
        self.smooth_bev_y = None
        self.su = None
        self.sv = None
        self.smh = None
        self.swh = None
        self.sbank = 0.0
        self.syaw = 0.0

        self.raw_corr_du_norm = 0.0
        self.step_du_corr_norm = 0.0
        self.last_border_clipped = False
        self.last_side_clipped = False
        self.last_bottom_clipped = False
        self.last_anchor_mode = "tire"
        self.last_frame_h = 1080.0

        self.prob_ema = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        self.left_confirm = 0
        self.right_confirm = 0

        self.maneuver_state = "LURUS (DI LAJUR)"
        self.verdict_text = "LURUS NORMAL (SEIN OFF)"
        self.verdict_color = (160, 160, 160)

    def _apply_signal_cross_validation(self, is_left_on: bool, is_right_on: bool):
        if is_left_on and is_right_on:
            self.verdict_text = "HAZARD AKTIF (SEIN ON)"
            self.verdict_color = (0, 165, 255)
        elif is_right_on:
            if "KANAN" in self.maneuver_state:
                self.verdict_text = "SEIN KANAN + BELOK KANAN [VALID]"
                self.verdict_color = (0, 255, 0)
            elif "KIRI" in self.maneuver_state:
                self.verdict_text = "SEIN KANAN TAPI BELOK KIRI [BAHAYA]"
                self.verdict_color = (0, 0, 255)
            elif "KALIBRASI" in self.maneuver_state:
                self.verdict_text = "SEIN KANAN AKTIF (SEIN ON)"
                self.verdict_color = (0, 215, 255)
            else:
                self.verdict_text = "SEIN KANAN AKTIF [LURUS / ANOMALI]"
                self.verdict_color = (0, 165, 255)
        elif is_left_on:
            if "KIRI" in self.maneuver_state:
                self.verdict_text = "SEIN KIRI + BELOK KIRI [VALID]"
                self.verdict_color = (0, 255, 0)
            elif "KANAN" in self.maneuver_state:
                self.verdict_text = "SEIN KIRI TAPI BELOK KANAN [BAHAYA]"
                self.verdict_color = (0, 0, 255)
            elif "KALIBRASI" in self.maneuver_state:
                self.verdict_text = "SEIN KIRI AKTIF (SEIN ON)"
                self.verdict_color = (0, 215, 255)
            else:
                self.verdict_text = "SEIN KIRI AKTIF [LURUS / ANOMALI]"
                self.verdict_color = (0, 165, 255)
        else:
            if "KANAN" in self.maneuver_state:
                self.verdict_text = "BELOK KANAN (TANPA SEIN)"
                self.verdict_color = (0, 215, 255)
            elif "KIRI" in self.maneuver_state:
                self.verdict_text = "BELOK KIRI (TANPA SEIN)"
                self.verdict_color = (0, 215, 255)
            else:
                self.verdict_text = "LURUS NORMAL (SEIN OFF)"
                self.verdict_color = (160, 160, 160)

    def step_kinematics(self, bev_x: float, bev_y: float, cues: dict, vp_cal: AutoHorizonCalibrator):
        alpha_bev = 0.25
        if self.smooth_bev_x is None:
            self.smooth_bev_x, self.smooth_bev_y = bev_x, bev_y
        else:
            self.smooth_bev_x = (1.0 - alpha_bev) * self.smooth_bev_x + alpha_bev * bev_x
            self.smooth_bev_y = (1.0 - alpha_bev) * self.smooth_bev_y + alpha_bev * bev_y
        self.bev_history.append((self.smooth_bev_x, self.smooth_bev_y))

        self.last_side_clipped = bool(cues.get("is_side_clipped", False))
        self.last_bottom_clipped = bool(cues.get("is_bottom_clipped", False))
        self.last_border_clipped = bool(cues.get("is_border_clipped", self.last_side_clipped or self.last_bottom_clipped))
        self.last_frame_h = float(vp_cal.h)
        if self.last_side_clipped and len(self.kin_history) >= 4:
            self.raw_corr_du_norm = 0.0
            self.step_du_corr_norm = 0.0
            return

        a_pos, a_ang = 0.28, 0.25
        u, v, mh, wh = float(cues["tire_x"]), float(cues["tire_y"]), float(cues["mh"]), float(cues["aspect_wh"])
        anchor_mode = str(cues.get("anchor_mode", "tire"))
        anchor_switched = (self.su is not None and anchor_mode != self.last_anchor_mode)

        if self.su is None:
            self.su, self.sv, self.smh, self.swh = u, v, mh, wh
            self.sbank = float(cues["bank_deg"])
            self.syaw = float(cues["yaw_ecc_score"])
        elif anchor_switched:
            self.su = u
            if abs(v - self.sv) > 0.05 * vp_cal.h:
                self.sv = v
            else:
                self.sv = (1.0 - a_pos) * self.sv + a_pos * v
            self.smh = (1.0 - a_pos) * self.smh + a_pos * mh
            self.swh = (1.0 - a_pos) * self.swh + a_pos * wh
            self.sbank = (1.0 - a_ang) * self.sbank + a_ang * float(cues["bank_deg"])
            if cues.get("has_yaw_ecc", False):
                self.syaw = (1.0 - a_ang) * self.syaw + a_ang * float(cues["yaw_ecc_score"])
            else:
                self.syaw *= 0.92
        else:
            self.su = (1.0 - a_pos) * self.su + a_pos * u
            self.sv = (1.0 - a_pos) * self.sv + a_pos * v
            self.smh = (1.0 - a_pos) * self.smh + a_pos * mh
            self.swh = (1.0 - a_pos) * self.swh + a_pos * wh
            self.sbank = (1.0 - a_ang) * self.sbank + a_ang * float(cues["bank_deg"])
            if cues.get("has_yaw_ecc", False):
                self.syaw = (1.0 - a_ang) * self.syaw + a_ang * float(cues["yaw_ecc_score"])
            else:
                self.syaw *= 0.92
        self.last_anchor_mode = anchor_mode

        denom_now = max(0.13 * vp_cal.h, self.sv - vp_cal.y_vp)
        x_lat_now = (self.su - vp_cal.cx) / denom_now

        if len(self.kin_history) >= 1 and not anchor_switched:
            prev = self.kin_history[-1]
            du_s = self.su - prev["u"]
            dv_s = self.sv - prev["v"]
            mx_lat_s = 0.5 * (x_lat_now + prev["x_lat"])
            self.step_du_corr_norm = (du_s - mx_lat_s * dv_s) / max(1.0, vp_cal.w)
        else:
            self.step_du_corr_norm = 0.0

        self.kin_history.append({
            "u": self.su,
            "v": self.sv,
            "mh": self.smh,
            "wh": self.swh,
            "x_lat": x_lat_now,
            "bank": self.sbank,
            "yaw": self.syaw,
            "vray": float(cues["view_ray"]),
        })

        self.raw_corr_du_norm = 0.0
        if len(self.kin_history) >= 11:
            k = min(19, len(self.kin_history) - 1)
            old = self.kin_history[-1 - k]
            now = self.kin_history[-1]
            du = now["u"] - old["u"]
            dv = now["v"] - old["v"]
            if not self.last_bottom_clipped:
                vp_cal.observe_ray(old["u"], old["v"], now["u"], now["v"], now["bank"])
            mean_x_lat = 0.5 * (now["x_lat"] + old["x_lat"])
            self.raw_corr_du_norm = (du - mean_x_lat * dv) / max(1.0, vp_cal.w)

    def push_ego_and_get_sequence(self, step_ego_du_norm: float, vp_cal: AutoHorizonCalibrator):
        """Menambahkan step terbaru ke buffer T=20 dan mengembalikan tensor (20, 10) bila siap."""
        if self.last_side_clipped or len(self.kin_history) == 0:
            return None
        now = self.kin_history[-1]
        self.seq_steps.append({
            "u": now["u"],
            "v": now["v"],
            "mh": now["mh"],
            "wh": now["wh"],
            "x_lat": now["x_lat"],
            "bank": now["bank"],
            "yaw": now["yaw"],
            "vray": now["vray"],
            "step_du_corr_norm": self.step_du_corr_norm,
            "ego_du_norm": step_ego_du_norm,
        })
        if len(self.seq_steps) < 12:
            return None
        steps_list = list(self.seq_steps)
        if len(steps_list) < SEQ_LEN:
            pad_n = SEQ_LEN - len(steps_list)
            steps_list = [steps_list[0]] * pad_n + steps_list
        return build_sequence_tensor_from_window(steps_list, vp_cal.w, vp_cal.h, vp_cal.y_vp)

    def apply_network_probs(self, probs_3: np.ndarray, is_left_on: bool, is_right_on: bool):
        """Memperbarui state manuver dari probabilitas Softmax model TCN-BiGRU-Attention."""
        if len(self.seq_steps) < 12:
            self.maneuver_state = "KALIBRASI BEV..."
            self._apply_signal_cross_validation(is_left_on, is_right_on)
            return

        if self.last_side_clipped:
            if "KALIBRASI" in self.maneuver_state:
                self.maneuver_state = "LURUS (DI LAJUR)"
            self._apply_signal_cross_validation(is_left_on, is_right_on)
            return

        if probs_3 is not None:
            now_mh = self.kin_history[-1]["mh"]
            if now_mh < (42.0 * (self.last_frame_h / 1080.0)) and not (is_left_on or is_right_on):
                adj = np.array([probs_3[0] + 0.25, probs_3[1] * 0.75, probs_3[2] * 0.75], dtype=np.float32)
                probs_3 = adj / max(1e-6, float(adj.sum()))
            self.prob_ema = 0.60 * self.prob_ema + 0.40 * probs_3

        p_straight, p_left, p_right = float(self.prob_ema[0]), float(self.prob_ema[1]), float(self.prob_ema[2])

        if p_right >= 0.56 and p_right > p_left:
            self.right_confirm = min(8, self.right_confirm + 1)
            self.left_confirm = 0
        elif p_left >= 0.56 and p_left > p_right:
            self.left_confirm = min(8, self.left_confirm + 1)
            self.right_confirm = 0
        elif p_straight >= 0.52:
            self.right_confirm = max(0, self.right_confirm - 1)
            self.left_confirm = max(0, self.left_confirm - 1)

        if self.right_confirm >= 3:
            self.maneuver_state = "BELOK KANAN >>"
        elif self.left_confirm >= 3:
            self.maneuver_state = "<< BELOK KIRI"
        elif self.right_confirm == 0 and self.left_confirm == 0:
            self.maneuver_state = "LURUS (DI LAJUR)"

        self._apply_signal_cross_validation(is_left_on, is_right_on)


class RealTimeSpatialVehicleTracker:
    def __init__(self, hold_frames: int = 25):
        self.hold_frames = hold_frames
        self.miss_count = 0
        self.left_hold = 0
        self.right_hold = 0
        self.brake_hold = 0

        self.smooth_center_x = None
        self.smooth_center_y = None
        self.smooth_bw = None
        self.smooth_bh = None
        self.smooth_lean_deg = 0.0

        self.last_rel_left_box = None
        self.last_rel_right_box = None
        self.last_rel_brake_box = None
        self.last_rel_left_hotspot = None
        self.last_rel_right_hotspot = None

        self.left_flash_fresh = False
        self.right_flash_fresh = False

        self.bev_tracker = DeepTemporalMotorTracker()

    def update(self, motor_bbox, yolo_left_boxes, yolo_right_boxes, brake_boxes,
               raw_center_x, raw_center_y, raw_bw, raw_bh, raw_lean_deg,
               left_hotspots=None, right_hotspots=None,
               is_far_vehicle=False, far_cluster_amber_left=False, far_cluster_amber_right=False):

        self.miss_count = 0
        mx1, my1, mx2, my2 = motor_bbox
        mw = max(1, mx2 - mx1)
        mh = max(1, my2 - my1)

        alpha = 0.35
        if self.smooth_center_x is None:
            self.smooth_center_x = raw_center_x
            self.smooth_center_y = raw_center_y
            self.smooth_bw = raw_bw
            self.smooth_bh = raw_bh
            self.smooth_lean_deg = raw_lean_deg
        else:
            self.smooth_center_x = (1.0 - alpha) * self.smooth_center_x + alpha * raw_center_x
            self.smooth_center_y = (1.0 - alpha) * self.smooth_center_y + alpha * raw_center_y
            self.smooth_bw = (1.0 - alpha) * self.smooth_bw + alpha * raw_bw
            self.smooth_bh = (1.0 - alpha) * self.smooth_bh + alpha * raw_bh
            self.smooth_lean_deg = (1.0 - alpha) * self.smooth_lean_deg + alpha * raw_lean_deg

        if yolo_left_boxes:
            bx1, by1, bx2, by2 = yolo_left_boxes[0]
            self.last_rel_left_box = ((bx1 - mx1) / mw, (by1 - my1) / mh, (bx2 - mx1) / mw, (by2 - my1) / mh)
            self.left_flash_fresh = True
        else:
            self.left_flash_fresh = False

        if left_hotspots:
            hx, hy, vp, is_val = left_hotspots[0]
            self.last_rel_left_hotspot = ((hx - mx1) / mw, (hy - my1) / mh, vp, is_val)

        if yolo_right_boxes:
            bx1, by1, bx2, by2 = yolo_right_boxes[0]
            self.last_rel_right_box = ((bx1 - mx1) / mw, (by1 - my1) / mh, (bx2 - mx1) / mw, (by2 - my1) / mh)
            self.right_flash_fresh = True
        else:
            self.right_flash_fresh = False

        if right_hotspots:
            hx, hy, vp, is_val = right_hotspots[0]
            self.last_rel_right_hotspot = ((hx - mx1) / mw, (hy - my1) / mh, vp, is_val)

        if brake_boxes:
            bx1, by1, bx2, by2 = brake_boxes[0]
            self.last_rel_brake_box = ((bx1 - mx1) / mw, (by1 - my1) / mh, (bx2 - mx1) / mw, (by2 - my1) / mh)

        has_brake = len(brake_boxes) > 0
        if has_brake:
            self.brake_hold = max(10, int(0.40 * self.hold_frames))
        elif self.brake_hold > 0:
            self.brake_hold -= 1

        trigger_left = bool(yolo_left_boxes) or (is_far_vehicle and far_cluster_amber_left and self.is_left_on)
        trigger_right = bool(yolo_right_boxes) or (is_far_vehicle and far_cluster_amber_right and self.is_right_on)

        if trigger_left and not trigger_right:
            self.right_hold = 0
        elif trigger_right and not trigger_left:
            self.left_hold = 0

        if trigger_left:
            self.left_hold = self.hold_frames
        elif self.left_hold > 0:
            self.left_hold -= 1

        if trigger_right:
            self.right_hold = self.hold_frames
        elif self.right_hold > 0:
            self.right_hold -= 1

    def step_bev_kinematics(self, cues: dict, projector: BirdEyeViewProjector, vp_cal: AutoHorizonCalibrator):
        bx, by = projector.project_point(cues["tire_x"], cues["tire_y"])
        self.bev_tracker.step_kinematics(bx, by, cues, vp_cal)

    def get_display_boxes(self, motor_bbox):
        mx1, my1, mx2, my2 = motor_bbox
        mw = max(1, mx2 - mx1)
        mh = max(1, my2 - my1)
        disp_left = None
        disp_right = None
        disp_brake = None
        hs_disp_left = None
        hs_disp_right = None

        if self.is_left_on:
            if self.last_rel_left_box is not None:
                rx1, ry1, rx2, ry2 = self.last_rel_left_box
                disp_left = [int(mx1 + rx1 * mw), int(my1 + ry1 * mh), int(mx1 + rx2 * mw), int(my1 + ry2 * mh)]
            else:
                cx = int(self.smooth_center_x if self.smooth_center_x is not None else (mx1 + 0.35 * mw))
                cy = int(self.smooth_center_y if self.smooth_center_y is not None else (my1 + 0.65 * mh))
                disp_left = [cx - int(0.22 * mw), cy - int(0.08 * mh), cx - int(0.05 * mw), cy + int(0.08 * mh)]
            if self.last_rel_left_hotspot is not None:
                rhx, rhy, vp, is_val = self.last_rel_left_hotspot
                hs_disp_left = (int(mx1 + rhx * mw), int(my1 + rhy * mh), vp, is_val)

        if self.is_right_on:
            if self.last_rel_right_box is not None:
                rx1, ry1, rx2, ry2 = self.last_rel_right_box
                disp_right = [int(mx1 + rx1 * mw), int(my1 + ry1 * mh), int(mx1 + rx2 * mw), int(my1 + ry2 * mh)]
            else:
                cx = int(self.smooth_center_x if self.smooth_center_x is not None else (mx1 + 0.65 * mw))
                cy = int(self.smooth_center_y if self.smooth_center_y is not None else (my1 + 0.65 * mh))
                disp_right = [cx + int(0.05 * mw), cy - int(0.08 * mh), cx + int(0.22 * mw), cy + int(0.08 * mh)]
            if self.last_rel_right_hotspot is not None:
                rhx, rhy, vp, is_val = self.last_rel_right_hotspot
                hs_disp_right = (int(mx1 + rhx * mw), int(my1 + rhy * mh), vp, is_val)

        if self.is_brake_on:
            if self.last_rel_brake_box is not None:
                rx1, ry1, rx2, ry2 = self.last_rel_brake_box
                disp_brake = [int(mx1 + rx1 * mw), int(my1 + ry1 * mh), int(mx1 + rx2 * mw), int(my1 + ry2 * mh)]

        return disp_left, disp_right, disp_brake, hs_disp_left, hs_disp_right

    @property
    def is_left_on(self):
        return self.left_hold > 0

    @property
    def is_right_on(self):
        return self.right_hold > 0

    @property
    def is_brake_on(self):
        return self.brake_hold > 0

    @property
    def status_text(self):
        if self.is_left_on and self.is_right_on:
            return "HAZARD"
        elif self.is_left_on:
            return "< SEIN KIRI"
        elif self.is_right_on:
            return "SEIN KANAN >"
        else:
            return "SEIN OFF"

    @property
    def status_color(self):
        if self.is_left_on and self.is_right_on:
            return (0, 140, 255)
        elif self.is_left_on or self.is_right_on:
            return (0, 215, 255)
        else:
            return (140, 140, 140)


def extract_lamp_hotspot(crop_bgr, min_v_hotspot: int = 220, min_contrast: float = 1.15):
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 3 or crop_bgr.shape[1] < 3:
        return False, None, 0, 0.0, 1.0, 0, 0.0

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    v_chan = hsv[:, :, 2]
    v_blur = cv2.GaussianBlur(v_chan, (3, 3), 0)
    _, max_val, _, max_loc = cv2.minMaxLoc(v_blur)

    hx, hy = max_loc
    v_peak = int(max_val)
    v_mean = float(np.mean(v_chan))
    contrast_ratio = float(v_peak) / max(1.0, v_mean)

    hue_peak = int(hsv[hy, hx, 0])
    sat_peak = int(hsv[hy, hx, 1])
    high_v_ratio = float(np.sum(v_chan >= 215)) / max(1.0, float(v_chan.size))

    mask_amber = cv2.inRange(hsv, np.array([12, 45, 105], dtype=np.uint8), np.array([36, 255, 255], dtype=np.uint8))
    amber_density = float(cv2.countNonZero(mask_amber)) / max(1.0, float(v_chan.size))

    mask_red = cv2.inRange(hsv, np.array([0, 70, 70], dtype=np.uint8), np.array([10, 255, 255], dtype=np.uint8)) | \
               cv2.inRange(hsv, np.array([168, 70, 70], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
    red_density = float(cv2.countNonZero(mask_red)) / max(1.0, float(v_chan.size))
    is_pure_red = (red_density > 0.40 and amber_density < 0.15) or ((hue_peak < 10 or hue_peak > 165) and amber_density < 0.12)

    has_amber_spectrum = (12 <= hue_peak <= 36 and sat_peak >= 45) or (amber_density >= 0.18) or (v_peak >= 240 and amber_density >= 0.10)
    is_active_emitter = (v_peak >= min_v_hotspot) and (v_mean >= 145) and (high_v_ratio >= 0.14) and has_amber_spectrum and not is_pure_red

    if is_active_emitter:
        is_valid_hotspot = True
    elif (v_peak >= 235 and amber_density >= 0.25 and not is_pure_red and v_mean >= 135):
        is_valid_hotspot = True
    else:
        is_valid_hotspot = False

    return is_valid_hotspot, (hx, hy), v_peak, v_mean, contrast_ratio, hue_peak, amber_density


def draw_hotspot_marker(img, hx, hy, v_peak, is_valid=True, is_hold=False):
    if hx < 0 or hy < 0 or hx >= img.shape[1] or hy >= img.shape[0]:
        return
    col = (0, 215, 255) if not is_hold else (0, 165, 255)
    cv2.circle(img, (hx, hy), 6, col, 1, cv2.LINE_AA)
    cv2.circle(img, (hx, hy), 2, (255, 255, 255), -1, cv2.LINE_AA)


class AsyncVideoStream:
    """
    Asynchronous Threaded Frame Reader untuk File Video maupun Live Kamera USB / Webcam.
    - Untuk Kamera USB/Webcam: Selalu menyimpan 1 frame terbaru (Zero-Latency Buffer) agar tidak delay.
    - Untuk File Video: Pre-fetch hingga 3 frame di background thread agar GPU (CUDA:0) tidak pernah
      berhenti (stall/jumping 0%) menunggu proses decode CPU cap.read().
    """
    def __init__(self, source_spec, is_camera=False, cam_w=1280, cam_h=720, cam_fps=30, loop=True):
        self.source_spec = source_spec
        self.is_camera = is_camera
        self.cam_w = cam_w
        self.cam_h = cam_h
        self.cam_fps = cam_fps
        self.loop = loop
        self.eof = False
        self.lock = threading.Lock()
        self.cap = None
        self.active_cam_index = None
        self.source_label = ""

        self._open_capture()

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = self.fps if (self.fps and 5 < self.fps < 120) else (float(cam_fps) if is_camera else 30.0)
        self.total_frames = 0 if self.is_camera else int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.frame_idx = 0
        self.q = queue.Queue(maxsize=1 if self.is_camera else 3)
        self.stopped = False
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _open_capture(self):
        if self.is_camera:
            req_idx = int(self.source_spec) if str(self.source_spec).isdigit() else 0
            # Prioritaskan indeks yang diminta, lalu fallback otomatis ke kamera lain yang nyolok (1 -> 0 -> 2)
            candidates = []
            for c in [req_idx, 1, 0, 2]:
                if c not in candidates:
                    candidates.append(c)

            opened_cap = None
            for idx in candidates:
                # Di Windows, CAP_DSHOW sangat cepat untuk kamera USB eksternal maupun webcam internal
                for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
                    cap_try = cv2.VideoCapture(idx, backend)
                    if cap_try.isOpened():
                        cap_try.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                        cap_try.set(cv2.CAP_PROP_FRAME_WIDTH, self.cam_w)
                        cap_try.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cam_h)
                        cap_try.set(cv2.CAP_PROP_FPS, self.cam_fps)
                        cap_try.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        ret_test, frame_test = cap_try.read()
                        if ret_test and frame_test is not None:
                            opened_cap = cap_try
                            self.active_cam_index = idx
                            break
                        cap_try.release()
                if opened_cap is not None:
                    break

            if opened_cap is None:
                raise RuntimeError(
                    f"Tidak ditemukan kamera aktif pada indeks {candidates}. "
                    f"Pastikan kabel kamera USB sudah tercolok ke laptop dan tidak sedang dipakai aplikasi lain."
                )
            self.cap = opened_cap
            cam_type = "USB Camera Eksternal" if self.active_cam_index > 0 else "Kamera Utama / Webcam"
            self.source_label = f"LIVE CAMERA #{self.active_cam_index} ({cam_type})"
        else:
            self.cap = cv2.VideoCapture(self.source_spec)
            if not self.cap.isOpened():
                raise RuntimeError(f"Gagal membuka file video: {self.source_spec}")
            self.source_label = f"VIDEO ({os.path.basename(str(self.source_spec))})"

    def _worker(self):
        while not self.stopped:
            if not self.is_camera and self.q.full():
                time.sleep(0.002)
                continue

            with self.lock:
                if self.stopped or self.cap is None:
                    break
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    if self.is_camera:
                        time.sleep(0.005)
                        continue
                    elif self.loop:
                        # Loop kembali ke awal video secara mulus
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self.frame_idx = 0
                        ret, frame = self.cap.read()
                        if not ret or frame is None:
                            time.sleep(0.01)
                            continue
                    else:
                        # Mode export 1 video utuh: berhenti bersih saat akhir video (EOF)
                        self.eof = True
                        try:
                            self.q.put((None, None), timeout=1.0)
                        except queue.Full:
                            pass
                        break
                self.frame_idx += 1
                curr_idx = self.frame_idx

            if self.is_camera:
                # Untuk live kamera: buang frame lama di antrian agar selalu real-time 0 delay
                while not self.q.empty():
                    try:
                        self.q.get_nowait()
                    except queue.Empty:
                        break
                try:
                    self.q.put_nowait((curr_idx, frame))
                except queue.Full:
                    pass
            else:
                try:
                    self.q.put((curr_idx, frame), timeout=0.05)
                except queue.Full:
                    pass

    def read(self):
        try:
            idx, frame = self.q.get(timeout=1.5)
            if idx is None or frame is None:
                return False, self.frame_idx, None
            return True, idx, frame
        except queue.Empty:
            return False, self.frame_idx, None

    def seek(self, target_frame):
        if self.is_camera:
            return None
        with self.lock:
            target_frame = max(0, min(self.total_frames - 1, int(target_frame)))
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            self.frame_idx = target_frame
            while not self.q.empty():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    break
            ret, frame = self.cap.read()
            if ret and frame is not None:
                self.frame_idx += 1
                try:
                    self.q.put_nowait((self.frame_idx, frame))
                except queue.Full:
                    pass
                return frame.copy()
        return None

    def release(self):
        self.stopped = True
        if self.thread.is_alive():
            self.thread.join(timeout=0.5)
        with self.lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None


class DetectionVideoRecorder:
    """
    Perekam Video Hasil Deteksi ke 1 File .mp4 (H.264 / MP4V) yang langsung siap kirim
    ke WhatsApp, HP, Google Drive, PowerPoint, maupun Windows Media Player.
    - Otomatis memakai Windows Media Foundation H.264 (hardware-accelerated, ukuran kecil),
      dengan fallback ke mp4v.
    - Mendukung multi-clip (skip/pause tetap tersambung ke 1 file .mp4 yang sama).
    """
    def __init__(self, output_dir="recordings"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.writer = None
        self.active = False
        self.output_path = None
        self.fps = 30.0
        self.rec_w = 0
        self.rec_h = 0
        self.codec_used = ""
        self.frames_written = 0
        self.start_wall_time = 0.0

    def start(self, output_path=None, fps=30.0):
        if self.active:
            return self.output_path
        if not output_path or str(output_path).strip().lower() == "auto":
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(self.output_dir, f"hasil_deteksi_{stamp}.mp4")
        else:
            if not str(output_path).lower().endswith(".mp4"):
                output_path = f"{output_path}.mp4"
            parent = os.path.dirname(output_path)
            if parent:
                os.makedirs(parent, exist_ok=True)

        self.output_path = output_path
        self.fps = float(fps) if (fps and 5.0 <= fps <= 120.0) else 30.0
        self.writer = None
        self.rec_w = 0
        self.rec_h = 0
        self.codec_used = ""
        self.frames_written = 0
        self.start_wall_time = time.time()
        self.active = True
        print(f"[REC] Mulai merekam hasil deteksi -> {self.output_path} ({self.fps:.1f} FPS)")
        return self.output_path

    def _init_writer(self, frame):
        h, w = frame.shape[:2]
        # Encoder H.264 mewajibkan dimensi genap
        self.rec_w = w - (w % 2)
        self.rec_h = h - (h % 2)

        candidates = [
            ("MSMF H.264", cv2.CAP_MSMF, "H264"),
            ("MSMF AVC1", cv2.CAP_MSMF, "avc1"),
            ("FFMPEG MP4V", cv2.CAP_FFMPEG, "mp4v"),
        ]
        for label, api, cc in candidates:
            writer = cv2.VideoWriter(
                self.output_path,
                api,
                cv2.VideoWriter_fourcc(*cc),
                self.fps,
                (self.rec_w, self.rec_h),
            )
            if writer.isOpened():
                self.writer = writer
                self.codec_used = label
                print(f"[REC] Encoder aktif: {label} | Resolusi: {self.rec_w}x{self.rec_h} @ {self.fps:.1f} FPS")
                return True
            writer.release()

        self.active = False
        print(f"[ERROR] Gagal menginisialisasi VideoWriter untuk {self.output_path}")
        return False

    def write(self, frame):
        if not self.active or frame is None:
            return
        if self.writer is None:
            if not self._init_writer(frame):
                return
        h, w = frame.shape[:2]
        if w != self.rec_w or h != self.rec_h:
            frame_to_write = cv2.resize(frame, (self.rec_w, self.rec_h), interpolation=cv2.INTER_LINEAR)
        else:
            frame_to_write = frame
        self.writer.write(frame_to_write)
        self.frames_written += 1

    @property
    def recorded_seconds(self):
        return self.frames_written / max(1.0, self.fps)

    def duration_str(self):
        sec = int(self.recorded_seconds)
        return f"{sec // 60:02d}:{sec % 60:02d}"

    def stop(self):
        if not self.active and self.writer is None:
            return None
        saved_path = self.output_path
        frames = self.frames_written
        dur = self.recorded_seconds
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        self.active = False

        if saved_path and os.path.exists(saved_path):
            size_mb = os.path.getsize(saved_path) / (1024 ** 2)
            print(f"[REC] Selesai! Video tersimpan: {saved_path}")
            print(f"[REC] Detail: {frames} frame | Durasi: {dur:.1f} detik | Ukuran: {size_mb:.2f} MB | Codec: {self.codec_used}")
            return saved_path
        return None


def blend_all_gpu_masks_batch(img, masks_tensor_gpu, mask_jobs, y_horizon):
    """
    Single-Pass Batched GPU Mask Compositing di atas CUDA:0.
    Menggabungkan seluruh mask objek (motor, lampu rem, lampu sein) dalam 1 kali transfer
    CPU -> GPU -> CPU per frame, sehingga menghilangkan GPU stall (cudaStreamSynchronize berulang)
    dan membuat utilisasi GPU jauh lebih stabil.
    """
    if masks_tensor_gpu is None or not mask_jobs:
        return
    h_img, w_img = img.shape[:2]
    hm, wm = masks_tensor_gpu.shape[1], masks_tensor_gpu.shape[2]
    h_roi = h_img - y_horizon
    w_roi = w_img
    if h_roi <= 2 or w_roi <= 2:
        return

    gain = min(hm / float(h_roi), wm / float(w_roi))
    pad_w = (wm - w_roi * gain) * 0.5
    pad_h = (hm - h_roi * gain) * 0.5

    valid_jobs = []
    ux1, uy1, ux2, uy2 = w_img, h_img, 0, 0

    for mask_idx, box_full, fill_color, alpha in mask_jobs:
        if mask_idx is None or mask_idx < 0 or mask_idx >= masks_tensor_gpu.shape[0]:
            continue
        x1 = max(0, min(w_img - 1, int(box_full[0])))
        x2 = max(0, min(w_img, int(box_full[2])))
        y1 = max(y_horizon, min(h_img - 1, int(box_full[1])))
        y2 = max(y_horizon, min(h_img, int(box_full[3])))
        bw = x2 - x1
        bh = y2 - y1
        if bw < 2 or bh < 2:
            continue

        mx1 = int(max(0, math.floor((x1 * gain) + pad_w)))
        mx2 = int(min(wm, math.ceil((x2 * gain) + pad_w)))
        my1 = int(max(0, math.floor(((y1 - y_horizon) * gain) + pad_h)))
        my2 = int(min(hm, math.ceil(((y2 - y_horizon) * gain) + pad_h)))
        if mx2 <= mx1 or my2 <= my1:
            continue

        ux1 = min(ux1, x1)
        uy1 = min(uy1, y1)
        ux2 = max(ux2, x2)
        uy2 = max(uy2, y2)
        valid_jobs.append((mask_idx, x1, y1, x2, y2, bw, bh, mx1, my1, mx2, my2, fill_color, alpha))

    if not valid_jobs or ux2 <= ux1 or uy2 <= uy1:
        return

    with torch.no_grad():
        dev = masks_tensor_gpu.device
        # 1x Upload area gabungan dari CPU ke GPU
        union_cpu = img[uy1:uy2, ux1:ux2]
        canvas_gpu = torch.from_numpy(union_cpu).to(dev, non_blocking=True).float()

        # Komposisi seluruh mask murni di dalam GPU (CUDA:0) tanpa kembali ke CPU
        for mask_idx, x1, y1, x2, y2, bw, bh, mx1, my1, mx2, my2, fill_color, alpha in valid_jobs:
            sub_mask = masks_tensor_gpu[mask_idx:mask_idx + 1, None, my1:my2, mx1:mx2].float()
            up_mask = F.interpolate(sub_mask, size=(bh, bw), mode="bilinear", align_corners=False)[0, 0] > 0.45
            if not torch.any(up_mask):
                continue
            ly1, ly2 = y1 - uy1, y2 - uy1
            lx1, lx2 = x1 - ux1, x2 - ux1
            patch_gpu = canvas_gpu[ly1:ly2, lx1:lx2]
            color_gpu = torch.tensor(fill_color, dtype=torch.float32, device=dev)
            canvas_gpu[ly1:ly2, lx1:lx2] = torch.where(
                up_mask.unsqueeze(-1),
                patch_gpu * (1.0 - alpha) + color_gpu * alpha,
                patch_gpu
            )

        # 1x Download hasil akhir dari GPU ke CPU
        img[uy1:uy2, ux1:ux2] = canvas_gpu.byte().cpu().numpy()


def blend_gpu_mask_roi(img, masks_tensor_gpu, mask_idx, box_full, y_horizon, fill_color, alpha=0.36):
    """Wrapper kompatibilitas untuk 1 objek mask di GPU."""
    blend_all_gpu_masks_batch(img, masks_tensor_gpu, [(mask_idx, box_full, fill_color, alpha)], y_horizon)


def calculate_motor_lean_angle(motor_bbox, center_ref_x, center_ref_y):
    mx1, my1, mx2, my2 = motor_bbox
    mw = max(1, mx2 - mx1)
    mh = max(1, my2 - my1)
    motor_center_x = (mx1 + mx2) / 2.0
    delta_x = center_ref_x - motor_center_x
    raw_angle_rad = math.atan2(delta_x, 0.45 * mh)
    angle_deg = float(np.clip(math.degrees(raw_angle_rad), -25.0, 25.0))
    tilt_y_offset = int(math.tan(math.radians(angle_deg)) * (0.20 * mw))
    return angle_deg, tilt_y_offset


def render_bev_minimap(projector, trackers, motors, status_lines=None):
    """
    Menggambar Radar Mini-Map Bird's Eye View tampak atas.
    """
    bw, bh = projector.bev_w, projector.bev_h
    map_img = np.zeros((bh, bw, 3), dtype=np.uint8)
    map_img[:] = (20, 22, 26) # Background dark slate

    # Grid garis jalan tampak atas
    cv2.line(map_img, (int(bw * 0.22), 0), (int(bw * 0.22), bh), (50, 55, 65), 1)
    cv2.line(map_img, (int(bw * 0.78), 0), (int(bw * 0.78), bh), (50, 55, 65), 1)
    cv2.line(map_img, (int(bw * 0.50), 0), (int(bw * 0.50), bh), (70, 75, 85), 1, cv2.LINE_AA) # Garis marka tengah

    # Lingkaran radar range (jarak 10m, 20m, 30m)
    for r in [int(bh * 0.30), int(bh * 0.60), int(bh * 0.85)]:
        cv2.circle(map_img, (bw // 2, bh - 26), r, (40, 45, 55), 1, cv2.LINE_AA)

    # Ikon Kamera/Motor Perekam di bagian bawah
    ego_x, ego_y = bw // 2, bh - 26
    cv2.circle(map_img, (ego_x, ego_y), 6, (0, 255, 255), -1, cv2.LINE_AA)
    cv2.putText(map_img, "KITA", (ego_x - 14, ego_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)

    # Plot Setiap Kendaraan Motor yang Terlacak
    for m in motors:
        tid = m["id"]
        if tid in trackers:
            bt = trackers[tid].bev_tracker
            if bt.smooth_bev_x is not None:
                px = int(np.clip(bt.smooth_bev_x, 5, bw - 5))
                py = int(np.clip(bt.smooth_bev_y, 5, bh - 5))

                # Trail lintasan di BEV
                pts = list(bt.bev_history)
                if len(pts) >= 2:
                    for i in range(len(pts) - 1):
                        p1 = (int(np.clip(pts[i][0], 0, bw)), int(np.clip(pts[i][1], 0, bh)))
                        p2 = (int(np.clip(pts[i+1][0], 0, bw)), int(np.clip(pts[i+1][1], 0, bh)))
                        cv2.line(map_img, p1, p2, bt.verdict_color, 1, cv2.LINE_AA)

                # Titik target motor (tanpa label ID M1/M2 agar tampilan bersih)
                cv2.circle(map_img, (px, py), 5, bt.verdict_color, -1, cv2.LINE_AA)
                cv2.circle(map_img, (px, py), 8, (255, 255, 255), 1, cv2.LINE_AA)

    # Border frame radar
    cv2.rectangle(map_img, (0, 0), (bw - 1, bh - 1), (0, 215, 255), 1)
    cv2.putText(map_img, "RADAR BEV (TOP-DOWN)", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 215, 255), 1, cv2.LINE_AA)
    if status_lines:
        for i_st, (st_txt, st_col) in enumerate(status_lines[:2]):
            cv2.putText(map_img, str(st_txt), (8, 29 + i_st * 11), cv2.FONT_HERSHEY_SIMPLEX, 0.31, st_col, 1, cv2.LINE_AA)
    return map_img


def draw_compact_verdict_badge(img, mx1, my1, verdict_text, verdict_color):
    """
    Menggambar badge 1 baris simpel tepat di atas kotak motor:
    hanya menampilkan keputusan akhir (misal 'LURUS NORMAL (SEIN OFF)')
    tanpa ID M-1 dan tanpa teks Abs/Rel/Ego agar visual bersih dan mudah dibaca.
    """
    h_img, w_img = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = float(np.clip(w_img / 3400.0, 0.48, 0.72))
    thickness = 2 if w_img >= 1500 else 1
    (tw, th), _ = cv2.getTextSize(verdict_text, font, scale, thickness)
    pad_x = max(8, int(round(10 * scale / 0.55)))
    pad_y = max(6, int(round(7 * scale / 0.55)))
    box_w = tw + pad_x * 2
    box_h = th + pad_y * 2

    bx = max(4, min(w_img - box_w - 4, int(mx1)))
    by = max(4, int(my1) - box_h - 6)

    cv2.rectangle(img, (bx, by), (bx + box_w, by + box_h), (15, 18, 24), -1)
    cv2.rectangle(img, (bx, by), (bx + box_w, by + box_h), verdict_color, 2)
    cv2.putText(img, verdict_text, (bx + pad_x, by + pad_y + th - 1), font, scale, verdict_color, thickness, cv2.LINE_AA)


class FalseTurnSignalEngine:
    """
    Engine deteksi & verifikasi False Turn Signal terpadu untuk Web App Browser
    (mendukung Live Kamera, Upload Video, dan Upload Foto Tunggal) menggunakan
    YOLO26s-seg TensorRT GPU + HSV Hotspot + IPM BEV + SpatioTemporalManeuverNet (TCN + BiGRU).
    """
    def __init__(self, model_path=None, seq_weights_path=DEFAULT_SEQ_WEIGHTS, conf_motor=0.20, conf_near=0.42, conf_far=0.52,
                 hotspot_v=220, contrast_min=1.15, horizon_ratio=0.32, hold_frames=25):
        self.use_cuda = torch.cuda.is_available()
        self.device = "cuda:0" if self.use_cuda else "cpu"
        self.gpu_label = torch.cuda.get_device_name(0) if self.use_cuda else "CPU Only"

        self.model_path = model_path or resolve_default_model_path()
        self.is_engine = str(self.model_path).endswith(".engine")
        engine_hw = read_engine_imgsz(self.model_path) if self.is_engine else None
        self.engine_shape_str = f"{engine_hw[0]}x{engine_hw[1]}" if engine_hw else "auto"
        self.backend_label = f"TRT {self.engine_shape_str} + TCN-BiGRU" if self.is_engine else "PyTorch + TCN-BiGRU"

        self.model = YOLO(self.model_path, task="segment") if self.is_engine else YOLO(self.model_path)
        if self.use_cuda and not self.is_engine:
            self.model.to(self.device)

        self.seq_net, self.seq_val_f1 = load_temporal_maneuver_net(seq_weights_path, self.device)

        self.target_cls_ids = [
            cid for cid, cname in self.model.names.items()
            if any(k in cname.lower() for k in ["motor", "brake", "rem", "turn", "sein"])
            and "off" not in cname.lower() and "mati" not in cname.lower()
        ]

        self.conf_motor = conf_motor
        self.conf_near = conf_near
        self.conf_far = conf_far
        self.hotspot_v = hotspot_v
        self.contrast_min = contrast_min
        self.horizon_ratio = float(np.clip(horizon_ratio, 0.0, 0.70))
        self.hold_frames = hold_frames

        self.show_mask = True
        self.show_bev = True
        self.show_horizon = True
        self.show_wings = False

        self.infer_lock = threading.Lock()
        self.trackers = {}
        self.motor_tracker = MotorAssociationTracker()
        self.projector = None
        self.vp_calibrator = None
        self.bg_ego_flow = BackgroundEgoFlow()
        self.last_ego_source = "NONE"
        self.last_ego_du = 0.0
        self.gpu_ms_smooth = 0.0
        # Hasil per-motor frame terakhir (dipakai Eval Capture App untuk validasi end-to-end)
        self.last_motor_results = []

        # Warmup 1x saat startup agar TensorRT predictor siap sebelum request pertama masuk
        try:
            dummy_h, dummy_w = engine_hw if engine_hw else (384, 640)
            self.model.predict(
                np.zeros((dummy_h, dummy_w, 3), dtype=np.uint8),
                device=self.device,
                retina_masks=False,
                verbose=False,
            )
        except Exception:
            pass

    def reset_tracking(self, hold_frames=None):
        with self.infer_lock:
            self.trackers.clear()
            self.motor_tracker = MotorAssociationTracker()
            self.projector = None
            self.vp_calibrator = None
            self.bg_ego_flow.reset()
            self.last_ego_source = "NONE"
            self.last_ego_du = 0.0
            if hold_frames is not None and hold_frames > 0:
                self.hold_frames = int(hold_frames)

    def process_frame(self, frame, is_photo=False):
        """
        Memproses 1 frame (video/kamera/foto) dan mengembalikan:
          (annotated_bgr_frame, info_dict)
        """
        with self.infer_lock:
            self.last_motor_results = []
            h_orig, w_orig = frame.shape[:2]
            if not is_photo:
                if self.projector is None or self.projector.orig_w != w_orig or self.projector.orig_h != h_orig:
                    self.projector = BirdEyeViewProjector(orig_w=w_orig, orig_h=h_orig, bev_w=260, bev_h=300)
                    self.vp_calibrator = AutoHorizonCalibrator(orig_w=w_orig, orig_h=h_orig)
                    self.bg_ego_flow.reset()
                elif self.vp_calibrator is None:
                    self.vp_calibrator = AutoHorizonCalibrator(orig_w=w_orig, orig_h=h_orig)
                y_horizon = int(np.clip(self.horizon_ratio * h_orig, 0, int(0.70 * h_orig)))
            else:
                # Untuk foto tunggal, proses seluruh area gambar agar motor dekat bagian atas tidak terpotong
                y_horizon = 0

            roi_inference_frame = frame[y_horizon:, :]
            pred_kwargs = {
                "conf": min(self.conf_motor, self.conf_near, 0.25),
                "device": self.device,
                "retina_masks": False,
                "verbose": False,
            }
            if self.target_cls_ids:
                pred_kwargs["classes"] = self.target_cls_ids

            t_gpu0 = time.perf_counter()
            results = self.model.predict(roi_inference_frame, **pred_kwargs)[0]
            gpu_ms = (time.perf_counter() - t_gpu0) * 1000.0
            self.gpu_ms_smooth = 0.85 * self.gpu_ms_smooth + 0.15 * gpu_ms if self.gpu_ms_smooth > 0 else gpu_ms

            raw_masks_gpu = results.masks.data if results.masks is not None else None
            masks_tensor_gpu = raw_masks_gpu if self.show_mask else None

            raw_motor_boxes = []
            raw_motor_mask_indices = []
            raw_brakes = []
            raw_turn_ons = []

            if results.boxes is not None and len(results.boxes) > 0:
                boxes_xyxy = results.boxes.xyxy.detach().cpu().numpy()
                boxes_cls = results.boxes.cls.detach().cpu().numpy()
                boxes_conf = results.boxes.conf.detach().cpu().numpy()

                for i in range(len(boxes_xyxy)):
                    cls_id = int(boxes_cls[i])
                    cname = self.model.names[cls_id].lower()
                    conf_score = float(boxes_conf[i])
                    raw_b = boxes_xyxy[i]
                    box = [
                        int(raw_b[0]),
                        int(raw_b[1]) + y_horizon,
                        int(raw_b[2]),
                        int(raw_b[3]) + y_horizon,
                    ]
                    if "motor" in cname and not any(k in cname for k in ["brake", "rem", "turn", "sein", "light"]):
                        if conf_score >= self.conf_motor:
                            raw_motor_boxes.append(box)
                            raw_motor_mask_indices.append(i)
                    elif "brake" in cname or "rem" in cname:
                        raw_brakes.append({"bbox": box, "conf": conf_score, "mask_idx": i})
                    elif ("turn" in cname or "sein" in cname) and "off" not in cname and "mati" not in cname:
                        raw_turn_ons.append({"bbox": box, "conf": conf_score, "mask_idx": i})

            display = frame.copy() if is_photo else frame
            gpu_mask_jobs = []
            verdict_counts = {"valid": 0, "anomaly": 0, "danger": 0, "normal": 0, "turn_on": 0}
            detected_verdicts = []

            if is_photo:
                # Mode Foto Tunggal: Deteksi + Mask + Sumbu Simetri + Verifikasi HSV Hotspot + Badge 1 baris
                draw_items = []
                for idx, bbox in enumerate(raw_motor_boxes):
                    mx1, my1, mx2, my2 = bbox
                    mw, mh = max(1, mx2 - mx1), max(1, my2 - my1)
                    pad_x, pad_y = int(0.20 * mw), int(0.15 * mh)

                    m_brakes = [
                        b for b in raw_brakes
                        if (mx1 - pad_x <= (b["bbox"][0] + b["bbox"][2]) / 2.0 <= mx2 + pad_x and
                            my1 + int(0.30 * mh) <= b["bbox"][3] <= my2 + pad_y and
                            b["conf"] >= 0.20)
                    ]
                    has_brake = len(m_brakes) > 0
                    if has_brake:
                        bx1, by1, bx2, by2 = m_brakes[0]["bbox"]
                        center_ref_x, center_ref_y = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                        bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
                    else:
                        center_ref_x, center_ref_y = (mx1 + mx2) / 2.0, my1 + int(0.70 * mh)
                        bw, bh = int(0.25 * mw), int(0.14 * mh)

                    lean_deg, _ = calculate_motor_lean_angle(bbox, center_ref_x, center_ref_y)
                    left_t, right_t = [], []
                    for t in raw_turn_ons:
                        tx1, ty1, tx2, ty2 = t["bbox"]
                        tcx, tcy = (tx1 + tx2) / 2.0, (ty1 + ty2) / 2.0
                        if not (mx1 - pad_x <= tcx <= mx2 + pad_x and my1 + int(0.25 * mh) <= tcy <= my2 + pad_y):
                            continue
                        crop_t = frame[max(0, ty1):min(h_orig, ty2), max(0, tx1):min(w_orig, tx2)]
                        is_hs, hs_loc, v_peak, _, _, _, _ = extract_lamp_hotspot(
                            crop_t, min_v_hotspot=self.hotspot_v, min_contrast=self.contrast_min
                        )
                        if t["conf"] >= 0.35 and (is_hs or v_peak >= 215):
                            ghx = tx1 + hs_loc[0] if hs_loc is not None else int(tcx)
                            ghy = ty1 + hs_loc[1] if hs_loc is not None else int(tcy)
                            entry = (t["bbox"], t["mask_idx"], (ghx, ghy, v_peak, is_hs))
                            if tcx < center_ref_x:
                                left_t.append(entry)
                            else:
                                right_t.append(entry)

                    if left_t and right_t:
                        v_txt, v_col = "HAZARD AKTIF (SEIN ON)", (0, 165, 255)
                        verdict_counts["turn_on"] += 1
                    elif left_t:
                        v_txt, v_col = "SEIN KIRI AKTIF (SEIN ON)", (0, 215, 255)
                        verdict_counts["turn_on"] += 1
                    elif right_t:
                        v_txt, v_col = "SEIN KANAN AKTIF (SEIN ON)", (0, 215, 255)
                        verdict_counts["turn_on"] += 1
                    else:
                        v_txt, v_col = "NORMAL (SEIN OFF)", (180, 180, 180)
                        verdict_counts["normal"] += 1
                    detected_verdicts.append(v_txt)

                    if self.show_mask and masks_tensor_gpu is not None:
                        gpu_mask_jobs.append((raw_motor_mask_indices[idx], bbox, (0, 200, 50), 0.30))
                        if has_brake:
                            gpu_mask_jobs.append((m_brakes[0]["mask_idx"], m_brakes[0]["bbox"], (0, 20, 240), 0.45))
                        if left_t:
                            gpu_mask_jobs.append((left_t[0][1], left_t[0][0], (0, 215, 255), 0.52))
                        if right_t:
                            gpu_mask_jobs.append((right_t[0][1], right_t[0][0], (0, 215, 255), 0.52))

                    draw_items.append((bbox, has_brake, m_brakes, left_t, right_t, center_ref_x, center_ref_y, mh, lean_deg, v_txt, v_col))

                if self.show_mask and masks_tensor_gpu is not None and gpu_mask_jobs:
                    blend_all_gpu_masks_batch(display, masks_tensor_gpu, gpu_mask_jobs, y_horizon)

                badge_queue = []
                for bbox, has_brake, m_brakes, left_t, right_t, cx_r, cy_r, mh, lean_deg, v_txt, v_col in draw_items:
                    mx1, my1, mx2, my2 = bbox
                    cv2.rectangle(display, (mx1, my1), (mx2, my2), (0, 220, 0), 2)
                    axis_len = int(0.20 * mh)
                    rad = math.radians(lean_deg)
                    cv2.line(
                        display,
                        (int(cx_r + axis_len * math.sin(rad)), int(cy_r - axis_len * math.cos(rad))),
                        (int(cx_r - axis_len * math.sin(rad)), int(cy_r + axis_len * math.cos(rad))),
                        (255, 255, 255), 1, cv2.LINE_AA,
                    )
                    if has_brake:
                        b0 = m_brakes[0]["bbox"]
                        cv2.rectangle(display, (b0[0], b0[1]), (b0[2], b0[3]), (0, 0, 220), 2)
                    if left_t:
                        lb, _, lhs = left_t[0]
                        cv2.rectangle(display, (lb[0], lb[1]), (lb[2], lb[3]), (0, 215, 255), 2)
                        draw_hotspot_marker(display, lhs[0], lhs[1], lhs[2], is_valid=lhs[3], is_hold=False)
                    if right_t:
                        rb, _, rhs = right_t[0]
                        cv2.rectangle(display, (rb[0], rb[1]), (rb[2], rb[3]), (0, 215, 255), 2)
                        draw_hotspot_marker(display, rhs[0], rhs[1], rhs[2], is_valid=rhs[3], is_hold=False)
                    prio = 2 if "SEIN ON" in v_txt else 0
                    badge_queue.append((prio, mx1, my1, v_txt, v_col))

                for _, bx1_m, by1_m, v_txt, v_col in sorted(badge_queue, key=lambda x: x[0]):
                    draw_compact_verdict_badge(display, bx1_m, by1_m, v_txt, v_col)

                return display, {
                    "gpu_ms": round(gpu_ms, 1),
                    "motor_count": len(raw_motor_boxes),
                    "brake_count": len(raw_brakes),
                    "turn_count": verdict_counts["turn_on"],
                    "verdicts": detected_verdicts,
                    "counts": verdict_counts,
                }

            # Mode Video / Live Kamera: Full Temporal Tracking + IPM BEV
            assigned_ids = self.motor_tracker.update(raw_motor_boxes, frame_h=h_orig)
            motors = [
                {"id": assigned_ids[idx], "bbox": raw_motor_boxes[idx], "mask_idx": raw_motor_mask_indices[idx], "conf": 0.85}
                for idx in range(len(raw_motor_boxes))
            ]

            current_seen_tids = set()
            motor_draw_queue = []
            queue_tids = []

            for m in motors:
                tid = m["id"]
                current_seen_tids.add(tid)
                if tid not in self.trackers:
                    self.trackers[tid] = RealTimeSpatialVehicleTracker(hold_frames=self.hold_frames)
                tr = self.trackers[tid]

                mx1, my1, mx2, my2 = m["bbox"]
                mw = max(1, mx2 - mx1)
                mh = max(1, my2 - my1)
                pad_x = int(0.20 * mw)
                pad_y = int(0.15 * mh)

                m_brakes = [
                    b for b in raw_brakes
                    if (mx1 - pad_x <= (b["bbox"][0] + b["bbox"][2]) / 2.0 <= mx2 + pad_x and
                        my1 + int(0.30 * mh) <= b["bbox"][3] <= my2 + pad_y and
                        b["conf"] >= 0.20)
                ]
                has_brake = len(m_brakes) > 0

                if has_brake:
                    bx1, by1, bx2, by2 = m_brakes[0]["bbox"]
                    center_ref_x = (bx1 + bx2) / 2.0
                    center_ref_y = (by1 + by2) / 2.0
                    bw = max(1, bx2 - bx1)
                    bh = max(1, by2 - by1)
                else:
                    center_ref_x = (mx1 + mx2) / 2.0
                    center_ref_y = my1 + int(0.70 * mh)
                    bw = int(0.25 * mw)
                    bh = int(0.14 * mh)

                lean_angle_deg, _ = calculate_motor_lean_angle(m["bbox"], center_ref_x, center_ref_y)
                cues = extract_intrinsic_motor_cues(
                    raw_masks_gpu,
                    m.get("mask_idx"),
                    m["bbox"],
                    y_horizon,
                    h_orig,
                    w_orig,
                    brake_bbox=m_brakes[0]["bbox"] if has_brake else None,
                    fallback_lean_deg=lean_angle_deg,
                )
                lean_angle_deg = cues["visual_lean_deg"]

                roi_x1 = max(mx1 - pad_x, int(center_ref_x - 0.38 * mw))
                roi_x2 = min(mx2 + pad_x, int(center_ref_x + 0.38 * mw))
                roi_top_y = max(my1 + int(0.25 * mh), int(center_ref_y - max(24.0, 1.35 * bh)))
                roi_cluster_bot_y = min(my2, int(center_ref_y + max(24.0, 1.40 * bh)))
                cluster_roi = (roi_x1, roi_top_y, roi_x2, roi_cluster_bot_y)

                fender_roi_l, fender_roi_r = None, None
                if has_brake:
                    bx1, by1, bx2, by2 = m_brakes[0]["bbox"]
                    fy1 = roi_cluster_bot_y
                    fy2 = min(h_orig - 1, my1 + int(0.76 * mh), by2 + max(42, int(2.80 * bh)))
                    fl_x1 = max(0, mx1 + int(0.05 * mw), int(center_ref_x - max(1.90 * bw, 0.35 * mw)))
                    fl_x2 = max(fl_x1 + 4, int(center_ref_x))
                    fr_x1 = int(center_ref_x)
                    fr_x2 = max(fr_x1 + 4, min(w_orig - 1, mx2 - int(0.05 * mw), int(center_ref_x + max(1.90 * bw, 0.35 * mw))))
                    if fy2 > fy1:
                        fender_roi_l = (fl_x1, fy1, fl_x2, fy2)
                        fender_roi_r = (fr_x1, fy1, fr_x2, fy2)

                m_valid_turns = []
                for t in raw_turn_ons:
                    tx1, ty1, tx2, ty2 = t["bbox"]
                    tcx = (tx1 + tx2) / 2.0
                    tcy = (ty1 + ty2) / 2.0
                    if not (mx1 - pad_x <= tcx <= mx2 + pad_x and my1 + int(0.25 * mh) <= tcy <= my2 + pad_y):
                        continue
                    in_cluster_roi = (cluster_roi[0] <= tcx <= cluster_roi[2] and cluster_roi[1] <= tcy <= cluster_roi[3])
                    in_fender_l = (fender_roi_l is not None and fender_roi_l[0] <= tcx <= fender_roi_l[2] and fender_roi_l[1] <= tcy <= fender_roi_l[3])
                    in_fender_r = (fender_roi_r is not None and fender_roi_r[0] <= tcx <= fender_roi_r[2] and fender_roi_r[1] <= tcy <= fender_roi_r[3])
                    if has_brake:
                        if not (in_cluster_roi or in_fender_l or in_fender_r):
                            continue
                    else:
                        if not (my1 + int(0.40 * mh) <= tcy <= my1 + int(0.78 * mh)):
                            continue

                    dist_from_axis = abs(tcx - center_ref_x)
                    required_conf = self.conf_near if dist_from_axis <= 0.38 * mw else self.conf_far
                    crop_t = frame[max(0, ty1):min(h_orig, ty2), max(0, tx1):min(w_orig, tx2)]
                    is_hs, hs_local, v_peak, _, cr, _, amb_d = extract_lamp_hotspot(
                        crop_t, min_v_hotspot=self.hotspot_v, min_contrast=self.contrast_min
                    )
                    ghx = tx1 + hs_local[0] if hs_local is not None else int(tcx)
                    ghy = ty1 + hs_local[1] if hs_local is not None else int(tcy)
                    t["hotspot"] = {"coord": (ghx, ghy), "is_valid": is_hs, "v_peak": v_peak, "contrast": cr}

                    if t["conf"] >= required_conf:
                        if is_hs or (t["conf"] >= 0.65 and v_peak >= 215):
                            m_valid_turns.append(t)
                    elif (in_fender_l or in_fender_r) and t["conf"] >= 0.28 and is_hs and v_peak >= 225 and amb_d >= 0.20:
                        m_valid_turns.append(t)

                active_left_boxes, active_right_boxes = [], []
                active_left_hotspots, active_right_hotspots = [], []
                active_left_mask_indices, active_right_mask_indices = [], []
                for t in m_valid_turns:
                    tcx = (t["bbox"][0] + t["bbox"][2]) / 2.0
                    hs_info = t["hotspot"]
                    if tcx < center_ref_x:
                        active_left_boxes.append(t["bbox"])
                        active_left_hotspots.append((hs_info["coord"][0], hs_info["coord"][1], hs_info["v_peak"], hs_info["is_valid"]))
                        active_left_mask_indices.append((t.get("mask_idx"), t["bbox"]))
                    else:
                        active_right_boxes.append(t["bbox"])
                        active_right_hotspots.append((hs_info["coord"][0], hs_info["coord"][1], hs_info["v_peak"], hs_info["is_valid"]))
                        active_right_mask_indices.append((t.get("mask_idx"), t["bbox"]))

                scale_h = float(h_orig) / 1080.0
                is_far_vehicle = (mw < 220.0 * scale_h or bw < 45.0 * scale_h)
                far_cluster_amber_left, far_cluster_amber_right = False, False
                if is_far_vehicle and has_brake and not active_left_boxes and not active_right_boxes:
                    bx1, by1, bx2, by2 = m_brakes[0]["bbox"]
                    flank_w_box = max(4, int(0.42 * (bx2 - bx1)))
                    if tr.is_left_on:
                        crop_bl = frame[max(0, by1):min(h_orig, by2), max(0, bx1):min(w_orig, bx1 + flank_w_box)]
                        if crop_bl.size > 0 and crop_bl.shape[1] >= 3:
                            hsv_bl = cv2.cvtColor(crop_bl, cv2.COLOR_BGR2HSV)
                            mask_l = cv2.inRange(hsv_bl, np.array([12, 45, 105]), np.array([36, 255, 255]))
                            r_l = cv2.countNonZero(mask_l) / float(crop_bl.shape[0] * crop_bl.shape[1])
                            v_peak_l = int(np.max(hsv_bl[:, :, 2]))
                            if r_l >= 0.15 and v_peak_l >= 210:
                                far_cluster_amber_left = True
                                active_left_boxes.append([bx1 - int(0.10 * flank_w_box), by1, bx1 + flank_w_box, by2])
                                active_left_hotspots.append((bx1 + flank_w_box // 2, (by1 + by2) // 2, v_peak_l, True))
                    elif tr.is_right_on:
                        crop_br = frame[max(0, by1):min(h_orig, by2), max(0, bx2 - flank_w_box):min(w_orig, bx2)]
                        if crop_br.size > 0 and crop_br.shape[1] >= 3:
                            hsv_br = cv2.cvtColor(crop_br, cv2.COLOR_BGR2HSV)
                            mask_r = cv2.inRange(hsv_br, np.array([12, 45, 105]), np.array([36, 255, 255]))
                            r_r = cv2.countNonZero(mask_r) / float(crop_br.shape[0] * crop_br.shape[1])
                            v_peak_r = int(np.max(hsv_br[:, :, 2]))
                            if r_r >= 0.15 and v_peak_r >= 210:
                                far_cluster_amber_right = True
                                active_right_boxes.append([bx2 - flank_w_box, by1, bx2 + int(0.10 * flank_w_box), by2])
                                active_right_hotspots.append((bx2 - flank_w_box // 2, (by1 + by2) // 2, v_peak_r, True))

                tr.update(
                    motor_bbox=m["bbox"],
                    yolo_left_boxes=active_left_boxes,
                    yolo_right_boxes=active_right_boxes,
                    brake_boxes=[b["bbox"] for b in m_brakes],
                    raw_center_x=center_ref_x,
                    raw_center_y=center_ref_y,
                    raw_bw=bw,
                    raw_bh=bh,
                    raw_lean_deg=lean_angle_deg,
                    left_hotspots=active_left_hotspots,
                    right_hotspots=active_right_hotspots,
                    is_far_vehicle=is_far_vehicle,
                    far_cluster_amber_left=far_cluster_amber_left,
                    far_cluster_amber_right=far_cluster_amber_right,
                )

                tire_px = cues["tire_x"]
                tire_py = cues["tire_y"]
                tr.step_bev_kinematics(cues, self.projector, self.vp_calibrator)

                disp_left, disp_right, disp_brake, hs_disp_l, hs_disp_r = tr.get_display_boxes(m["bbox"])

                if self.show_mask and masks_tensor_gpu is not None:
                    if m.get("mask_idx") is not None:
                        gpu_mask_jobs.append((m["mask_idx"], m["bbox"], (0, 200, 50), 0.30))
                    if has_brake and m_brakes[0].get("mask_idx") is not None:
                        gpu_mask_jobs.append((m_brakes[0]["mask_idx"], m_brakes[0]["bbox"], (0, 20, 240), 0.45))
                    if disp_left is not None and active_left_mask_indices and active_left_mask_indices[0][0] is not None:
                        gpu_mask_jobs.append((active_left_mask_indices[0][0], active_left_mask_indices[0][1], (0, 215, 255), 0.52))
                    if disp_right is not None and active_right_mask_indices and active_right_mask_indices[0][0] is not None:
                        gpu_mask_jobs.append((active_right_mask_indices[0][0], active_right_mask_indices[0][1], (0, 215, 255), 0.52))

                queue_tids.append(tid)
                motor_draw_queue.append((
                    tr, m["bbox"], mh, cluster_roi, fender_roi_l, fender_roi_r,
                    center_ref_x, center_ref_y, has_brake, m_brakes,
                    disp_left, disp_right, disp_brake, hs_disp_l, hs_disp_r, tire_px, tire_py
                ))

            # Tahap 2: Konsensus Multi-Motor + Fallback Background Flow + Batched Inference TCN+BiGRU+Attention
            crowd_ego, crowd_n = compute_step_crowd_ego_du_with_count([item[0].bev_tracker for item in motor_draw_queue])
            use_flow = (crowd_n < 2)
            flow_ego = self.bg_ego_flow.update(frame, raw_motor_boxes, y_horizon, compute_flow=use_flow)
            if not use_flow:
                step_ego = crowd_ego
                ego_source = f"CROWD({crowd_n})"
            else:
                step_ego = flow_ego
                ego_source = "FLOW"
            self.last_ego_source = ego_source
            self.last_ego_du = float(step_ego)
            self.projector.update_vanishing_point(self.vp_calibrator.cx, self.vp_calibrator.y_vp)

            batch_seqs, batch_indices = [], []
            for q_idx, item in enumerate(motor_draw_queue):
                seq_np = item[0].bev_tracker.push_ego_and_get_sequence(step_ego, self.vp_calibrator)
                if seq_np is not None:
                    batch_seqs.append(seq_np)
                    batch_indices.append(q_idx)

            probs_map = {}
            if batch_seqs:
                with torch.no_grad():
                    x_b = torch.from_numpy(np.stack(batch_seqs, axis=0)).to(self.device)
                    logits_b, _ = self.seq_net(x_b)
                    probs_b = torch.softmax(logits_b, dim=-1).cpu().numpy()
                for b_i, q_idx in enumerate(batch_indices):
                    probs_map[q_idx] = probs_b[b_i]

            for q_idx, item in enumerate(motor_draw_queue):
                tr_item = item[0]
                tr_item.bev_tracker.apply_network_probs(probs_map.get(q_idx), tr_item.is_left_on, tr_item.is_right_on)
                vt = tr_item.bev_tracker.verdict_text
                detected_verdicts.append(vt)
                if "VALID" in vt:
                    verdict_counts["valid"] += 1
                elif "BAHAYA" in vt:
                    verdict_counts["danger"] += 1
                elif "ANOMALI" in vt:
                    verdict_counts["anomaly"] += 1
                else:
                    verdict_counts["normal"] += 1
                if tr_item.is_left_on or tr_item.is_right_on:
                    verdict_counts["turn_on"] += 1

            if self.show_mask and masks_tensor_gpu is not None and gpu_mask_jobs:
                blend_all_gpu_masks_batch(display, masks_tensor_gpu, gpu_mask_jobs, y_horizon)

            # Ekspor hasil per-motor (ID, bbox, verdict) untuk Eval Capture App
            self.last_motor_results = []
            for q_i, item_q in enumerate(motor_draw_queue):
                tr_q = item_q[0]
                bt_q = tr_q.bev_tracker
                self.last_motor_results.append({
                    "id": int(queue_tids[q_i]),
                    "bbox": [int(v) for v in item_q[1]],
                    "verdict": str(bt_q.verdict_text),
                    "maneuver": str(bt_q.maneuver_state),
                    "left_on": bool(tr_q.is_left_on),
                    "right_on": bool(tr_q.is_right_on),
                    "warm_frames": int(len(bt_q.seq_steps)),
                    "bottom_clipped": bool(bt_q.last_bottom_clipped),
                    "side_clipped": bool(bt_q.last_side_clipped),
                    "ego_source": ego_source,
                    "ego_du": round(float(step_ego), 5),
                    "p_lurus": round(float(bt_q.prob_ema[0]), 4),
                    "p_kiri": round(float(bt_q.prob_ema[1]), 4),
                    "p_kanan": round(float(bt_q.prob_ema[2]), 4),
                })

            badge_queue = []
            for (tr, bbox, mh, c_roi, f_l, f_r, cx_r, cy_r, has_brake, m_brakes,
                 dl, dr, db, hsl, hsr, tpx, tpy) in motor_draw_queue:
                mx1, my1, mx2, my2 = bbox
                cv2.rectangle(display, (mx1, my1), (mx2, my2), (0, 220, 0), 2)
                if self.show_wings:
                    cv2.rectangle(display, (c_roi[0], c_roi[1]), (c_roi[2], c_roi[3]), (255, 220, 0), 1)
                    if f_l and f_r:
                        cv2.rectangle(display, (f_l[0], f_l[1]), (f_l[2], f_l[3]), (200, 255, 0), 1)
                        cv2.rectangle(display, (f_r[0], f_r[1]), (f_r[2], f_r[3]), (200, 255, 0), 1)

                scx = tr.smooth_center_x if tr.smooth_center_x is not None else cx_r
                scy = tr.smooth_center_y if tr.smooth_center_y is not None else cy_r
                axis_len = int(0.20 * mh)
                rad = math.radians(tr.smooth_lean_deg)
                cv2.line(
                    display,
                    (int(scx + axis_len * math.sin(rad)), int(scy - axis_len * math.cos(rad))),
                    (int(scx - axis_len * math.sin(rad)), int(scy + axis_len * math.cos(rad))),
                    (255, 255, 255), 1, cv2.LINE_AA,
                )

                if db is not None:
                    cv2.rectangle(display, (db[0], db[1]), (db[2], db[3]), (0, 0, 220), 2)
                elif has_brake:
                    b0 = m_brakes[0]["bbox"]
                    cv2.rectangle(display, (b0[0], b0[1]), (b0[2], b0[3]), (0, 0, 220), 2)

                if dl is not None:
                    cv2.rectangle(display, (dl[0], dl[1]), (dl[2], dl[3]), (0, 215, 255), 2)
                    if hsl is not None:
                        draw_hotspot_marker(display, hsl[0], hsl[1], hsl[2], is_valid=hsl[3], is_hold=not tr.left_flash_fresh)

                if dr is not None:
                    cv2.rectangle(display, (dr[0], dr[1]), (dr[2], dr[3]), (0, 215, 255), 2)
                    if hsr is not None:
                        draw_hotspot_marker(display, hsr[0], hsr[1], hsr[2], is_valid=hsr[3], is_hold=not tr.right_flash_fresh)

                cv2.circle(display, (int(tpx), int(tpy)), 4, (0, 255, 255), -1)
                bt = tr.bev_tracker
                vt = bt.verdict_text
                prio = 3 if "BAHAYA" in vt else (2 if ("ANOMALI" in vt or "VALID" in vt or "SEIN ON" in vt) else (1 if "TANPA SEIN" in vt else 0))
                badge_queue.append((prio, mx1, my1, vt, bt.verdict_color))

            for _, bx1_m, by1_m, vt, vc in sorted(badge_queue, key=lambda x: x[0]):
                draw_compact_verdict_badge(display, bx1_m, by1_m, vt, vc)

            if self.show_horizon and y_horizon > 0:
                for xd in range(0, w_orig, 24):
                    cv2.line(display, (xd, y_horizon), (min(w_orig - 1, xd + 14), y_horizon), (0, 215, 255), 1, cv2.LINE_AA)

            if self.show_bev and self.projector is not None:
                status_lines = [(
                    f"EGO: {ego_source}",
                    (0, 255, 255) if ego_source == "FLOW" else (180, 190, 200),
                )]
                if any(
                    item[0].bev_tracker.last_bottom_clipped and not item[0].bev_tracker.last_side_clipped
                    for item in motor_draw_queue
                ):
                    status_lines.append(("CLIP: BAWAH", (0, 190, 255)))
                map_bev = render_bev_minimap(self.projector, self.trackers, motors, status_lines=status_lines)
                mw_b, mh_b = self.projector.bev_w, self.projector.bev_h
                if mh_b + 20 < h_orig and mw_b + 20 < w_orig:
                    display[15:15 + mh_b, w_orig - mw_b - 15:w_orig - 15] = map_bev

            for tid in list(self.trackers.keys()):
                if tid not in current_seen_tids:
                    self.trackers[tid].miss_count += 1
                    if self.trackers[tid].miss_count > 25:
                        del self.trackers[tid]

            return display, {
                "gpu_ms": round(self.gpu_ms_smooth, 1),
                "motor_count": len(motors),
                "brake_count": len(raw_brakes),
                "turn_count": verdict_counts["turn_on"],
                "verdicts": detected_verdicts,
                "counts": verdict_counts,
                "ego_source": ego_source,
                "ego_du": round(float(step_ego), 5),
            }


def main():
    args = parse_args()

    # Secara default buka Web App di Browser (langsung ke Kamera + tombol Upload Video & Foto).
    # Gunakan --desktop atau --save-video / --no-display jika ingin mode jendela OpenCV / CLI export.
    if (not args.desktop) and (not args.save_video) and (not args.no_display):
        from web_app import launch_web_app
        launch_web_app(
            model_path=args.model,
            camera_index=args.camera,
            port=args.port,
            open_browser=not args.no_browser,
            cam_w=args.cam_width,
            cam_h=args.cam_height,
            cam_fps=args.cam_fps,
            horizon_ratio=args.horizon,
        )
        return

    # Deteksi apakah user meminta mode Live Kamera (lewat --camera atau --source 0/1/cam/usb)
    src_str = str(args.source).strip()
    if args.camera is not None:
        is_camera_mode = True
        active_source = args.camera
    elif src_str.isdigit() or src_str.lower() in ["cam", "camera", "usb", "webcam"]:
        is_camera_mode = True
        active_source = int(src_str) if src_str.isdigit() else 0
    else:
        is_camera_mode = False
        active_source = args.source

    default_video_source = args.source if not is_camera_mode else "videodataset/ringroad_maghrib.mp4"

    print("=" * 78)
    print("  METODE 3: BIRD'S EYE VIEW / INVERSE PERSPECTIVE MAPPING (IPM)  ")
    print("=" * 78)
    print(f"[INFO] Model            : {args.model}")
    print(f"[INFO] Ego-Motion Mode  : Proyeksi Homografi Bidang Tanah Ortografis")

    use_cuda = torch.cuda.is_available()
    device = "cuda:0" if use_cuda else "cpu"
    gpu_label = torch.cuda.get_device_name(0) if use_cuda else "CPU Only"
    print(f"[INFO] Compute Device   : {device.upper()} ({gpu_label})")

    model_path = args.model
    is_engine = str(model_path).endswith(".engine")
    engine_hw = read_engine_imgsz(model_path) if is_engine else None
    engine_shape_str = f"{engine_hw[0]}x{engine_hw[1]}" if engine_hw else "auto"
    model_type_str = f"TensorRT Engine {engine_shape_str} (Compiled CUDA)" if is_engine else "PyTorch Weights (.pt)"
    print(f"[INFO] Model Aktif      : {model_path}")
    print(f"[INFO] Backend Model    : {model_type_str}")
    if is_engine and args.imgsz is not None and args.imgsz > 0:
        print(f"[INFO] TensorRT Notice  : --imgsz {args.imgsz} diabaikan otomatis karena .engine memakai resolusi tetap hasil kompilasi ({engine_shape_str}).")

    try:
        model = YOLO(model_path, task="segment") if is_engine else YOLO(model_path)
        if use_cuda and not is_engine:
            model.to(device)
        seq_net, seq_val_f1 = load_temporal_maneuver_net(DEFAULT_SEQ_WEIGHTS, device)
    except Exception as e:
        print(f"[ERROR] Gagal memuat model: {e}")
        sys.exit(1)

    # Filter kelas target langsung di NMS GPU (motor, brake_light_motor, turn_signal_on)
    target_cls_ids = [
        cid for cid, cname in model.names.items()
        if any(k in cname.lower() for k in ["motor", "brake", "rem", "turn", "sein"])
        and "off" not in cname.lower() and "mati" not in cname.lower()
    ]

    auto_export_mode = bool(args.save_video)
    no_display = bool(args.no_display)

    try:
        stream = AsyncVideoStream(
            active_source,
            is_camera=is_camera_mode,
            cam_w=args.cam_width,
            cam_h=args.cam_height,
            cam_fps=args.cam_fps,
            loop=not auto_export_mode,
        )
    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    fps_video = stream.fps
    target_frame_delay_ms = 1000.0 / fps_video
    total_frames = stream.total_frames
    effective_hold = args.hold if args.hold > 0 else max(15, int(0.85 * fps_video))

    if (not stream.is_camera) and args.start_sec > 0.0:
        start_frame = int(args.start_sec * fps_video)
        stream.seek(start_frame)
        print(f"[INFO] Mulai dari detik : {args.start_sec:.1f}s (Frame {start_frame}/{total_frames})")

    max_record_frames = int(args.duration * fps_video) if (args.duration and args.duration > 0.0) else 0

    snapshot_dir = os.path.join(os.path.dirname(__file__), "snapshots")
    os.makedirs(snapshot_dir, exist_ok=True)
    recordings_dir = os.path.join(os.path.dirname(__file__), "recordings")
    recorder = DetectionVideoRecorder(output_dir=recordings_dir)
    if auto_export_mode:
        recorder.start(output_path=args.save_video, fps=fps_video)

    win_name = "Metode 3: Bird's Eye View / Inverse Perspective Mapping (IPM)"
    if not no_display:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    trackers = {}
    motor_tracker = MotorAssociationTracker()
    paused = False
    frame_idx = 0
    prev_frame_idx = -1
    fps_smooth = 0.0
    gpu_ms_smooth = 0.0
    last_out_img = None
    seek_feedback = None
    show_bev = args.show_bev
    show_mask = args.show_mask
    sync_fps = args.sync_fps
    horizon_ratio = float(np.clip(args.horizon, 0.0, 0.75))
    show_horizon = args.show_horizon
    projector = None
    vp_calibrator = None
    bg_ego_flow = BackgroundEgoFlow()

    w_raw, h_raw = stream.w, stream.h
    disp_res_str = f"Native {w_raw}x{h_raw}" if (args.width == 0 or args.width == w_raw) else f"Downscaled to {args.width}px"
    if is_engine:
        imgsz_str = f"{engine_shape_str} (TensorRT Compiled Static)"
    else:
        imgsz_str = f"{args.imgsz}px (High Detail)" if args.imgsz else "Auto (640px)"

    print(f"[INFO] Input Source       : {stream.source_label}")
    print(f"[INFO] Resolusi Input     : {w_raw}x{h_raw} @ {fps_video:.1f} FPS")
    print(f"[INFO] Mode Tampilan Layar: {disp_res_str}")
    print(f"[INFO] Inferensi YOLO     : {imgsz_str}")
    print(f"[INFO] Overlay Mask Segmen: {'ON (Single-Pass Batched GPU CUDA:0)' if show_mask else 'OFF'}")
    print(f"[INFO] Horizon Sky Skip   : {int(horizon_ratio * 100)}% bagian atas (langit) tidak diproses YOLO")
    print("\n[KONTROL KEYBOARD INTERAKTIF]")
    print(" - Spasi             : Pause / Play freeze")
    print(" - 'c'               : Ganti Source Langsung (Video <-> Kamera USB / Webcam Laptop)")
    print(" - 'f'               : Toggle Uncapped GPU Speed <-> Normal Video FPS Sync")
    print(" - Panah Kanan / 'd' : Skip Maju 5 Detik (+5s, khusus Mode Video)")
    print(" - Panah Kiri / 'a'  : Rewind Mundur 5 Detik (-5s, khusus Mode Video)")
    print(" - 'm'               : Toggle Overlay Mask Segmentasi (Single-Pass GPU Tensor)")
    print(" - 'b'               : Toggle Radar Mini-Map BEV")
    print(" - 'h'               : Toggle Garis Batas Horizon ROI (Langit)")
    print(" - '[' / ']'         : Naikkan / Turunkan Batas Horizon ROI (-/+ 2%)")
    print(" - 'w'               : Toggle Kotak Sayap ROI")
    print(" - 'r'               : Mulai / Berhenti Rekam Hasil Deteksi ke 1 File .mp4 (recordings/)")
    print(" - 's'               : Simpan Snapshot ke folder snapshots/")
    print(" - 'q'               : Keluar\n")

    try:
      while True:
        if paused:
            if last_out_img is not None:
                frozen = last_out_img.copy()
                if seek_feedback is not None and time.time() < seek_feedback[1]:
                    fb_text = seek_feedback[0]
                    (fw, fh), _ = cv2.getTextSize(fb_text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
                    fb_x = (frozen.shape[1] - fw) // 2
                    fb_y = int(0.20 * frozen.shape[0])
                    cv2.rectangle(frozen, (fb_x - 12, fb_y - fh - 8), (fb_x + fw + 12, fb_y + 8), (15, 15, 18), -1)
                    cv2.rectangle(frozen, (fb_x - 12, fb_y - fh - 8), (fb_x + fw + 12, fb_y + 8), (0, 215, 255), 2)
                    cv2.putText(frozen, fb_text, (fb_x, fb_y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)

                cv2.putText(frozen, "[DI-PAUSE - TEKAN SPASI UNTUK LANJUT]", (20, frozen.shape[0] - 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 2, cv2.LINE_AA)
                cv2.imshow(win_name, frozen)

            key = cv2.waitKeyEx(30)
            if key == 32 or (key & 0xFF == 32):
                paused = False
            elif is_key_right(key) and not stream.is_camera:
                seek_frames = int(5.0 * fps_video)
                frame_idx = min(total_frames - 1, frame_idx + seek_frames)
                preview = stream.seek(frame_idx)
                trackers.clear()
                motor_tracker.tracks.clear()
                bg_ego_flow.reset()
                seek_feedback = (f">> SKIP +5s (Frame: {frame_idx}/{total_frames})", time.time() + 1.2)
                if preview is not None:
                    last_out_img = preview
            elif is_key_left(key) and not stream.is_camera:
                seek_frames = int(5.0 * fps_video)
                frame_idx = max(0, frame_idx - seek_frames)
                preview = stream.seek(frame_idx)
                trackers.clear()
                motor_tracker.tracks.clear()
                bg_ego_flow.reset()
                seek_feedback = (f"<< REWIND -5s (Frame: {frame_idx}/{total_frames})", time.time() + 1.2)
                if preview is not None:
                    last_out_img = preview
            elif (key & 0xFF) in [ord('r'), ord('R')]:
                if recorder.active:
                    saved = recorder.stop()
                    seek_feedback = (f"REKAMAN TERSIMPAN: {os.path.basename(saved) if saved else 'OK'}", time.time() + 1.8)
                else:
                    path_rec = recorder.start(fps=fps_video)
                    seek_feedback = (f"MULAI REKAM: {os.path.basename(path_rec)}", time.time() + 1.5)
            elif (key & 0xFF == ord('s')) and last_out_img is not None:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = os.path.join(snapshot_dir, f"bev_paused_{stamp}.png")
                cv2.imwrite(path, last_out_img)
                print(f"[SNAPSHOT] Tersimpan: {path}")
            elif (key & 0xFF == ord('q')) or (key & 0xFF == 27):
                break
            continue

        t0 = time.time()
        ret, frame_idx, frame = stream.read()
        if not ret or frame is None:
            if stream.eof:
                print("\n[INFO] Mencapai akhir video (EOF). Menyelesaikan rekaman...")
                break
            continue

        # Jika video mengulang ke awal (loop), reset history tracker agar tidak loncat
        if (not stream.is_camera) and prev_frame_idx > 0 and frame_idx < prev_frame_idx:
            trackers.clear()
            motor_tracker.tracks.clear()
            bg_ego_flow.reset()
        prev_frame_idx = frame_idx

        h_orig, w_orig = frame.shape[:2]
        if projector is None or projector.orig_w != w_orig or projector.orig_h != h_orig:
            projector = BirdEyeViewProjector(orig_w=w_orig, orig_h=h_orig, bev_w=280, bev_h=340)
            vp_calibrator = AutoHorizonCalibrator(orig_w=w_orig, orig_h=h_orig)
            bg_ego_flow.reset()
        elif vp_calibrator is None:
            vp_calibrator = AutoHorizonCalibrator(orig_w=w_orig, orig_h=h_orig)

        # -----------------------------------------------------------------
        # PRE-CROP HORIZON ROI: Potong bagian langit agar tidak ikut diproses YOLO
        # Video tampilan (display) tetap utuh 100% full frame.
        # -----------------------------------------------------------------
        y_horizon = int(np.clip(horizon_ratio * h_orig, 0, int(0.75 * h_orig)))
        roi_inference_frame = frame[y_horizon:, :]

        pred_kwargs = {
            "conf": min(args.conf_motor, args.conf_near, 0.25),
            "device": device,
            "retina_masks": False,
            "verbose": False
        }
        if target_cls_ids:
            pred_kwargs["classes"] = target_cls_ids
        if (not is_engine) and args.imgsz is not None and args.imgsz > 0:
            pred_kwargs["imgsz"] = args.imgsz

        t_gpu0 = time.time()
        results = model.predict(roi_inference_frame, **pred_kwargs)[0]
        gpu_ms = (time.time() - t_gpu0) * 1000.0
        gpu_ms_smooth = 0.85 * gpu_ms_smooth + 0.15 * gpu_ms if gpu_ms_smooth > 0 else gpu_ms

        # Ambil tensor mask langsung di GPU (CUDA:0) untuk ekstraksi geometri intrinsik Jalur A & overlay
        raw_masks_gpu = results.masks.data if results.masks is not None else None
        masks_tensor_gpu = raw_masks_gpu if show_mask else None

        current_seen_tids = set()

        raw_motor_boxes = []
        raw_motor_mask_indices = []
        raw_brakes = []
        raw_turn_ons = []

        if results.boxes is not None and len(results.boxes) > 0:
            boxes_xyxy = results.boxes.xyxy.detach().cpu().numpy()
            boxes_cls = results.boxes.cls.detach().cpu().numpy()
            boxes_conf = results.boxes.conf.detach().cpu().numpy()

            for i in range(len(boxes_xyxy)):
                cls_id = int(boxes_cls[i])
                cname = model.names[cls_id].lower()
                conf_score = float(boxes_conf[i])
                raw_b = boxes_xyxy[i]
                # Kembalikan koordinat Y ke posisi asli pada Full Frame (+ y_horizon)
                box = [
                    int(raw_b[0]),
                    int(raw_b[1]) + y_horizon,
                    int(raw_b[2]),
                    int(raw_b[3]) + y_horizon
                ]

                if "motor" in cname and not any(k in cname for k in ["brake", "rem", "turn", "sein", "light"]):
                    if conf_score >= args.conf_motor:
                        raw_motor_boxes.append(box)
                        raw_motor_mask_indices.append(i)
                elif "brake" in cname or "rem" in cname:
                    raw_brakes.append({"bbox": box, "conf": conf_score, "mask_idx": i})
                elif ("turn" in cname or "sein" in cname) and "off" not in cname and "mati" not in cname:
                    raw_turn_ons.append({"bbox": box, "conf": conf_score, "mask_idx": i})

        assigned_ids = motor_tracker.update(raw_motor_boxes, frame_h=h_orig)
        motors = [
            {"id": assigned_ids[idx], "bbox": raw_motor_boxes[idx], "mask_idx": raw_motor_mask_indices[idx], "conf": 0.85}
            for idx in range(len(raw_motor_boxes))
        ]

        display = frame
        gpu_mask_jobs = []
        motor_draw_queue = []

        for m in motors:
            tid = m["id"]
            current_seen_tids.add(tid)
            if tid not in trackers:
                trackers[tid] = RealTimeSpatialVehicleTracker(hold_frames=effective_hold)
            tr = trackers[tid]

            mx1, my1, mx2, my2 = m["bbox"]
            mw = max(1, mx2 - mx1)
            mh = max(1, my2 - my1)

            pad_x = int(0.20 * mw)
            pad_y = int(0.15 * mh)
            m_brakes = [
                b for b in raw_brakes
                if (mx1 - pad_x <= (b["bbox"][0] + b["bbox"][2]) / 2.0 <= mx2 + pad_x and
                    my1 + int(0.30 * mh) <= b["bbox"][3] <= my2 + pad_y and
                    b["conf"] >= 0.20)
            ]
            has_brake = len(m_brakes) > 0

            if has_brake:
                bx1, by1, bx2, by2 = m_brakes[0]["bbox"]
                center_ref_x = (bx1 + bx2) / 2.0
                center_ref_y = (by1 + by2) / 2.0
                bw = max(1, bx2 - bx1)
                bh = max(1, by2 - by1)
            else:
                center_ref_x = (mx1 + mx2) / 2.0
                center_ref_y = my1 + int(0.70 * mh)
                bw = int(0.25 * mw)
                bh = int(0.14 * mh)

            lean_angle_deg, tilt_y = calculate_motor_lean_angle(m["bbox"], center_ref_x, center_ref_y)
            cues = extract_intrinsic_motor_cues(
                raw_masks_gpu,
                m.get("mask_idx"),
                m["bbox"],
                y_horizon,
                h_orig,
                w_orig,
                brake_bbox=m_brakes[0]["bbox"] if has_brake else None,
                fallback_lean_deg=lean_angle_deg,
            )
            lean_angle_deg = cues["visual_lean_deg"]

            roi_x1 = max(mx1 - pad_x, int(center_ref_x - 0.38 * mw))
            roi_x2 = min(mx2 + pad_x, int(center_ref_x + 0.38 * mw))
            roi_top_y = max(my1 + int(0.25 * mh), int(center_ref_y - max(24.0, 1.35 * bh)))
            roi_cluster_bot_y = min(my2, int(center_ref_y + max(24.0, 1.40 * bh)))
            cluster_roi = (roi_x1, roi_top_y, roi_x2, roi_cluster_bot_y)

            fender_roi_l = None
            fender_roi_r = None
            if has_brake:
                bx1, by1, bx2, by2 = m_brakes[0]["bbox"]
                fy1 = roi_cluster_bot_y
                fy2 = min(h_orig - 1, my1 + int(0.76 * mh), by2 + max(42, int(2.80 * bh)))
                fl_x1 = max(0, mx1 + int(0.05 * mw), int(center_ref_x - max(1.90 * bw, 0.35 * mw)))
                fl_x2 = max(fl_x1 + 4, int(center_ref_x))
                fr_x1 = int(center_ref_x)
                fr_x2 = max(fr_x1 + 4, min(w_orig - 1, mx2 - int(0.05 * mw), int(center_ref_x + max(1.90 * bw, 0.35 * mw))))
                if fy2 > fy1:
                    fender_roi_l = (fl_x1, fy1, fl_x2, fy2)
                    fender_roi_r = (fr_x1, fy1, fr_x2, fy2)

            m_valid_turns = []
            for t in raw_turn_ons:
                tx1, ty1, tx2, ty2 = t["bbox"]
                tcx = (tx1 + tx2) / 2.0
                tcy = (ty1 + ty2) / 2.0

                if not (mx1 - pad_x <= tcx <= mx2 + pad_x and my1 + int(0.25 * mh) <= tcy <= my2 + pad_y):
                    continue

                in_cluster_roi = (cluster_roi[0] <= tcx <= cluster_roi[2] and cluster_roi[1] <= tcy <= cluster_roi[3])
                in_fender_l = (fender_roi_l is not None and fender_roi_l[0] <= tcx <= fender_roi_l[2] and fender_roi_l[1] <= tcy <= fender_roi_l[3])
                in_fender_r = (fender_roi_r is not None and fender_roi_r[0] <= tcx <= fender_roi_r[2] and fender_roi_r[1] <= tcy <= fender_roi_r[3])

                if has_brake:
                    if not (in_cluster_roi or in_fender_l or in_fender_r):
                        continue
                else:
                    if not (my1 + int(0.40 * mh) <= tcy <= my1 + int(0.78 * mh)):
                        continue

                dist_from_axis = abs(tcx - center_ref_x)
                required_conf = args.conf_near if dist_from_axis <= 0.38 * mw else args.conf_far

                crop_t = frame[ty1:ty2, tx1:tx2]
                is_hs, hs_local, v_peak, v_mean, cr, hue_p, amb_d = extract_lamp_hotspot(
                    crop_t, min_v_hotspot=args.hotspot_v, min_contrast=args.contrast_min
                )

                ghx = tx1 + hs_local[0] if hs_local is not None else int(tcx)
                ghy = ty1 + hs_local[1] if hs_local is not None else int(tcy)

                t["hotspot"] = {"coord": (ghx, ghy), "is_valid": is_hs, "v_peak": v_peak, "contrast": cr}

                if t["conf"] >= required_conf:
                    if is_hs or (t["conf"] >= 0.65 and v_peak >= 215):
                        m_valid_turns.append(t)
                elif (in_fender_l or in_fender_r) and t["conf"] >= 0.28 and is_hs and v_peak >= 225 and amb_d >= 0.20:
                    m_valid_turns.append(t)

            active_left_boxes = []
            active_right_boxes = []
            active_left_hotspots = []
            active_right_hotspots = []
            active_left_mask_indices = []
            active_right_mask_indices = []

            for t in m_valid_turns:
                tx1, ty1, tx2, ty2 = t["bbox"]
                tcx = (tx1 + tx2) / 2.0
                hs_info = t["hotspot"]
                if tcx < center_ref_x:
                    active_left_boxes.append(t["bbox"])
                    active_left_hotspots.append((hs_info["coord"][0], hs_info["coord"][1], hs_info["v_peak"], hs_info["is_valid"]))
                    active_left_mask_indices.append((t.get("mask_idx"), t["bbox"]))
                else:
                    active_right_boxes.append(t["bbox"])
                    active_right_hotspots.append((hs_info["coord"][0], hs_info["coord"][1], hs_info["v_peak"], hs_info["is_valid"]))
                    active_right_mask_indices.append((t.get("mask_idx"), t["bbox"]))

            scale_h = float(h_orig) / 1080.0
            is_far_vehicle = (mw < 220.0 * scale_h or bw < 45.0 * scale_h)
            far_cluster_amber_left = False
            far_cluster_amber_right = False

            if is_far_vehicle and has_brake and not active_left_boxes and not active_right_boxes:
                bx1, by1, bx2, by2 = m_brakes[0]["bbox"]
                flank_w_box = max(4, int(0.42 * (bx2 - bx1)))
                if tr.is_left_on:
                    crop_bl = frame[by1:by2, bx1:bx1 + flank_w_box]
                    if crop_bl.size > 0 and crop_bl.shape[1] >= 3:
                        hsv_bl = cv2.cvtColor(crop_bl, cv2.COLOR_BGR2HSV)
                        mask_l = cv2.inRange(hsv_bl, np.array([12, 45, 105]), np.array([36, 255, 255]))
                        r_l = cv2.countNonZero(mask_l) / float(crop_bl.shape[0] * crop_bl.shape[1])
                        v_peak_l = int(np.max(hsv_bl[:, :, 2]))
                        if r_l >= 0.15 and v_peak_l >= 210:
                            far_cluster_amber_left = True
                            active_left_boxes.append([bx1 - int(0.10 * flank_w_box), by1, bx1 + flank_w_box, by2])
                            active_left_hotspots.append((bx1 + flank_w_box // 2, (by1 + by2) // 2, v_peak_l, True))
                elif tr.is_right_on:
                    crop_br = frame[by1:by2, bx2 - flank_w_box:bx2]
                    if crop_br.size > 0 and crop_br.shape[1] >= 3:
                        hsv_br = cv2.cvtColor(crop_br, cv2.COLOR_BGR2HSV)
                        mask_r = cv2.inRange(hsv_br, np.array([12, 45, 105]), np.array([36, 255, 255]))
                        r_r = cv2.countNonZero(mask_r) / float(crop_br.shape[0] * crop_br.shape[1])
                        v_peak_r = int(np.max(hsv_br[:, :, 2]))
                        if r_r >= 0.15 and v_peak_r >= 210:
                            far_cluster_amber_right = True
                            active_right_boxes.append([bx2 - flank_w_box, by1, bx2 + int(0.10 * flank_w_box), by2])
                            active_right_hotspots.append((bx2 - flank_w_box // 2, (by1 + by2) // 2, v_peak_r, True))

            brake_boxes_list = [b["bbox"] for b in m_brakes]
            tr.update(
                motor_bbox=m["bbox"],
                yolo_left_boxes=active_left_boxes,
                yolo_right_boxes=active_right_boxes,
                brake_boxes=brake_boxes_list,
                raw_center_x=center_ref_x,
                raw_center_y=center_ref_y,
                raw_bw=bw,
                raw_bh=bh,
                raw_lean_deg=lean_angle_deg,
                left_hotspots=active_left_hotspots,
                right_hotspots=active_right_hotspots,
                is_far_vehicle=is_far_vehicle,
                far_cluster_amber_left=far_cluster_amber_left,
                far_cluster_amber_right=far_cluster_amber_right
            )

            # Proyeksikan ke BEV Bidang Tanah & Ekstraksi Kinematika Jalur A
            tire_px = cues["tire_x"]
            tire_py = cues["tire_y"]
            tr.step_bev_kinematics(cues, projector, vp_calibrator)

            disp_left, disp_right, disp_brake, hs_disp_l, hs_disp_r = tr.get_display_boxes(m["bbox"])

            # Kumpulkan seluruh job mask ke antrian batch GPU (1x komposisi serentak di CUDA:0)
            if show_mask and masks_tensor_gpu is not None:
                if m.get("mask_idx") is not None:
                    gpu_mask_jobs.append((m["mask_idx"], m["bbox"], (0, 200, 50), 0.30))
                if has_brake and m_brakes[0].get("mask_idx") is not None:
                    gpu_mask_jobs.append((m_brakes[0]["mask_idx"], m_brakes[0]["bbox"], (0, 20, 240), 0.45))
                if disp_left is not None and active_left_mask_indices:
                    m_idx, m_box = active_left_mask_indices[0]
                    if m_idx is not None:
                        gpu_mask_jobs.append((m_idx, m_box, (0, 215, 255), 0.52))
                if disp_right is not None and active_right_mask_indices:
                    m_idx, m_box = active_right_mask_indices[0]
                    if m_idx is not None:
                        gpu_mask_jobs.append((m_idx, m_box, (0, 215, 255), 0.52))

            motor_draw_queue.append({
                "tid": tid,
                "tr": tr,
                "bbox": (mx1, my1, mx2, my2),
                "mw": mw,
                "mh": mh,
                "roi_cluster": (roi_x1, roi_top_y, roi_x2, roi_cluster_bot_y),
                "fender_l": fender_roi_l,
                "fender_r": fender_roi_r,
                "center_ref_x": center_ref_x,
                "center_ref_y": center_ref_y,
                "has_brake": has_brake,
                "m_brakes": m_brakes,
                "disp_left": disp_left,
                "disp_right": disp_right,
                "disp_brake": disp_brake,
                "hs_disp_l": hs_disp_l,
                "hs_disp_r": hs_disp_r,
                "tire_px": tire_px,
                "tire_py": tire_py
            })

        # Tahap 2: Konsensus Multi-Motor + Fallback Background Flow + Batched Inference TCN+BiGRU+Attention
        crowd_ego, crowd_n = compute_step_crowd_ego_du_with_count([item["tr"].bev_tracker for item in motor_draw_queue])
        use_flow = (crowd_n < 2)
        flow_ego = bg_ego_flow.update(frame, raw_motor_boxes, y_horizon, compute_flow=use_flow)
        if not use_flow:
            step_ego = crowd_ego
            ego_source = f"CROWD({crowd_n})"
        else:
            step_ego = flow_ego
            ego_source = "FLOW"
        projector.update_vanishing_point(vp_calibrator.cx, vp_calibrator.y_vp)
        batch_seqs, batch_indices = [], []
        for q_idx, item in enumerate(motor_draw_queue):
            seq_np = item["tr"].bev_tracker.push_ego_and_get_sequence(step_ego, vp_calibrator)
            if seq_np is not None:
                batch_seqs.append(seq_np)
                batch_indices.append(q_idx)
        probs_map = {}
        if batch_seqs:
            with torch.no_grad():
                x_b = torch.from_numpy(np.stack(batch_seqs, axis=0)).to(device)
                logits_b, _ = seq_net(x_b)
                probs_b = torch.softmax(logits_b, dim=-1).cpu().numpy()
            for b_i, q_idx in enumerate(batch_indices):
                probs_map[q_idx] = probs_b[b_i]
        for q_idx, item in enumerate(motor_draw_queue):
            tr_i = item["tr"]
            tr_i.bev_tracker.apply_network_probs(probs_map.get(q_idx), tr_i.is_left_on, tr_i.is_right_on)

        # Eksekusi Single-Pass Batched GPU Mask Blending (Hanya 1x sinkronisasi GPU -> CPU per frame)
        if show_mask and masks_tensor_gpu is not None and gpu_mask_jobs:
            blend_all_gpu_masks_batch(display, masks_tensor_gpu, gpu_mask_jobs, y_horizon)

        # Gambar Bounding Box, Sumbu Simetri, Hotspot & Badge di atas Mask
        desktop_badge_queue = []
        for item in motor_draw_queue:
            tid = item["tid"]
            tr = item["tr"]
            mx1, my1, mx2, my2 = item["bbox"]
            mw, mh = item["mw"], item["mh"]
            roi_x1, roi_top_y, roi_x2, roi_cluster_bot_y = item["roi_cluster"]
            fender_roi_l, fender_roi_r = item["fender_l"], item["fender_r"]
            center_ref_x, center_ref_y = item["center_ref_x"], item["center_ref_y"]
            has_brake, m_brakes = item["has_brake"], item["m_brakes"]
            disp_left, disp_right, disp_brake = item["disp_left"], item["disp_right"], item["disp_brake"]
            hs_disp_l, hs_disp_r = item["hs_disp_l"], item["hs_disp_r"]
            tire_px, tire_py = item["tire_px"], item["tire_py"]

            cv2.rectangle(display, (mx1, my1), (mx2, my2), (0, 220, 0), 2)

            if args.show_wings:
                cv2.rectangle(display, (roi_x1, roi_top_y), (roi_x2, roi_cluster_bot_y), (255, 220, 0), 1)
                if fender_roi_l and fender_roi_r:
                    cv2.rectangle(display, (fender_roi_l[0], fender_roi_l[1]), (fender_roi_l[2], fender_roi_l[3]), (200, 255, 0), 1)
                    cv2.rectangle(display, (fender_roi_r[0], fender_roi_r[1]), (fender_roi_r[2], fender_roi_r[3]), (200, 255, 0), 1)

            # Sumbu Simetri Ekor
            scx = tr.smooth_center_x if tr.smooth_center_x is not None else center_ref_x
            scy = tr.smooth_center_y if tr.smooth_center_y is not None else center_ref_y
            slean = tr.smooth_lean_deg
            axis_len = int(0.20 * mh)
            cx_int = int(scx)
            cy_int = int(scy)
            rad = math.radians(slean)
            ax_top = int(cx_int + axis_len * math.sin(rad))
            ay_top = int(cy_int - axis_len * math.cos(rad))
            ax_bot = int(cx_int - axis_len * math.sin(rad))
            ay_bot = int(cy_int + axis_len * math.cos(rad))
            cv2.line(display, (ax_top, ay_top), (ax_bot, ay_bot), (255, 255, 255), 1, cv2.LINE_AA)

            if disp_brake is not None:
                cv2.rectangle(display, (disp_brake[0], disp_brake[1]), (disp_brake[2], disp_brake[3]), (0, 0, 220), 2)
            elif has_brake:
                bx1, by1, bx2, by2 = m_brakes[0]["bbox"]
                cv2.rectangle(display, (bx1, by1), (bx2, by2), (0, 0, 220), 2)

            if disp_left is not None:
                cv2.rectangle(display, (disp_left[0], disp_left[1]), (disp_left[2], disp_left[3]), (0, 215, 255), 2)
                if hs_disp_l is not None:
                    draw_hotspot_marker(display, hs_disp_l[0], hs_disp_l[1], hs_disp_l[2], is_valid=hs_disp_l[3], is_hold=not tr.left_flash_fresh)

            if disp_right is not None:
                cv2.rectangle(display, (disp_right[0], disp_right[1]), (disp_right[2], disp_right[3]), (0, 215, 255), 2)
                if hs_disp_r is not None:
                    draw_hotspot_marker(display, hs_disp_r[0], hs_disp_r[1], hs_disp_r[2], is_valid=hs_disp_r[3], is_hold=not tr.right_flash_fresh)

            # Titik Kontak Ban
            cv2.circle(display, (int(tire_px), int(tire_py)), 5, (0, 255, 255), -1)

            # Antrekan badge agar digambar di layer paling atas (tanpa ID M-1 / Abs-Rel-Ego)
            bt = tr.bev_tracker
            vt = bt.verdict_text
            prio = 3 if "BAHAYA" in vt else (2 if ("ANOMALI" in vt or "VALID" in vt or "SEIN ON" in vt) else (1 if "TANPA SEIN" in vt else 0))
            desktop_badge_queue.append((prio, mx1, my1, vt, bt.verdict_color))

        for _, bx1_m, by1_m, vt, vc in sorted(desktop_badge_queue, key=lambda x: x[0]):
            draw_compact_verdict_badge(display, bx1_m, by1_m, vt, vc)

        # Visualisasi Garis Batas Horizon ROI pada tampilan full video
        if show_horizon and y_horizon > 0:
            for xd in range(0, w_orig, 24):
                cv2.line(display, (xd, y_horizon), (min(w_orig - 1, xd + 14), y_horizon), (0, 215, 255), 1, cv2.LINE_AA)
            hz_label = f"BATAS HORIZON ROI ({int(horizon_ratio * 100)}% ATAS / LANGIT DI-SKIP YOLO)"
            cv2.putText(display, hz_label, (20, max(112, y_horizon - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 215, 255), 1, cv2.LINE_AA)

        # Tempelkan Radar Mini-Map BEV di Pojok Kanan Atas
        if show_bev and projector is not None:
            status_lines = [(
                f"EGO: {ego_source}",
                (0, 255, 255) if ego_source == "FLOW" else (180, 190, 200),
            )]
            if any(
                item["tr"].bev_tracker.last_bottom_clipped and not item["tr"].bev_tracker.last_side_clipped
                for item in motor_draw_queue
            ):
                status_lines.append(("CLIP: BAWAH", (0, 190, 255)))
            map_bev = render_bev_minimap(projector, trackers, motors, status_lines=status_lines)
            mw, mh = projector.bev_w, projector.bev_h
            display[15:15 + mh, w_orig - mw - 15:w_orig - 15] = map_bev

        for tid in list(trackers.keys()):
            if tid not in current_seen_tids:
                trackers[tid].miss_count += 1
                if trackers[tid].miss_count > 25:
                    del trackers[tid]

        if seek_feedback is not None and time.time() < seek_feedback[1]:
            fb_text = seek_feedback[0]
            (fw, fh), _ = cv2.getTextSize(fb_text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
            fb_x = (display.shape[1] - fw) // 2
            fb_y = int(0.20 * display.shape[0])
            cv2.rectangle(display, (fb_x - 12, fb_y - fh - 8), (fb_x + fw + 12, fb_y + 8), (15, 15, 18), -1)
            cv2.rectangle(display, (fb_x - 12, fb_y - fh - 8), (fb_x + fw + 12, fb_y + 8), (0, 215, 255), 2)
            cv2.putText(display, fb_text, (fb_x, fb_y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)

        t1 = time.time()
        fps_curr = 1.0 / max(1e-4, (t1 - t0))
        fps_smooth = 0.85 * fps_smooth + 0.15 * fps_curr if fps_smooth > 0 else fps_curr

        # HUD Atas
        frame_str = f"LIVE CAM #{stream.active_cam_index}" if stream.is_camera else f"Frame: {frame_idx}/{total_frames}"
        cv2.rectangle(display, (10, 10), (880, 94), (15, 15, 18), -1)
        cv2.rectangle(display, (10, 10), (880, 94), (0, 215, 255), 1)
        cv2.putText(display, "METODE 3: BIRD'S EYE VIEW / INVERSE PERSPECTIVE MAPPING (IPM)", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(display, f"FPS: {fps_smooth:.1f} | GPU: {device.upper()} ({gpu_ms_smooth:.1f}ms) | {frame_str} | Motor: {len(motors)}",
                    (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (220, 220, 220), 1, cv2.LINE_AA)
        backend_hud = f"TRT {engine_shape_str}" if is_engine else "PyTorch"
        cv2.putText(display, f"Source: {stream.source_label} | Model: {backend_hud} | Mask: {'ON' if show_mask else 'OFF'} | Horizon: {int(horizon_ratio*100)}%", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 200), 1, cv2.LINE_AA)
        cv2.putText(display, "R: Rekam MP4 | C: Kamera/Video | M: Mask | F: Sync FPS | B: Radar | H: Horizon | Spasi: Pause", (20, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 215, 255), 1, cv2.LINE_AA)

        if args.width and args.width > 0 and args.width != w_orig:
            scale = args.width / float(w_orig)
            new_h = int(h_orig * scale)
            out_img = cv2.resize(display, (args.width, new_h))
        else:
            out_img = display

        # Rekam frame hasil deteksi ke 1 file .mp4 (bersih tanpa ikon REC berkedip)
        if recorder.active:
            recorder.write(out_img)
            if auto_export_mode and (recorder.frames_written == 1 or recorder.frames_written % 30 == 0):
                target_tot = max_record_frames if max_record_frames > 0 else max(1, total_frames - int(args.start_sec * fps_video))
                pct = min(100.0, 100.0 * recorder.frames_written / max(1, target_tot))
                rem_frames = max(0, target_tot - recorder.frames_written)
                eta_s = rem_frames / max(1.0, fps_smooth)
                print(f"[REC] {recorder.frames_written}/{target_tot} frame ({pct:5.1f}%) | Durasi: {recorder.duration_str()} | Speed: {fps_smooth:.1f} FPS | ETA: {eta_s:.0f}s")
            if max_record_frames > 0 and recorder.frames_written >= max_record_frames:
                print(f"\n[INFO] Durasi target ({args.duration:.1f} detik / {max_record_frames} frame) tercapai. Menyimpan video...")
                break

        if no_display:
            continue

        # Tampilkan indikator merah REC hanya pada layar preview (tidak ikut terbakar ke video hasil)
        if recorder.active:
            preview_img = out_img.copy()
            ph, pw = preview_img.shape[:2]
            rec_txt = f"REC {recorder.duration_str()}  [R: STOP]"
            cv2.rectangle(preview_img, (12, ph - 44), (240, ph - 12), (15, 15, 20), -1)
            cv2.rectangle(preview_img, (12, ph - 44), (240, ph - 12), (0, 0, 255), 2)
            if int(time.time() * 2) % 2 == 0:
                cv2.circle(preview_img, (30, ph - 28), 7, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(preview_img, rec_txt, (46, ph - 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(win_name, preview_img)
        else:
            cv2.imshow(win_name, out_img)

        if sync_fps and not stream.is_camera:
            elapsed_ms = (time.time() - t0) * 1000.0
            wait_ms = max(1, int(target_frame_delay_ms - elapsed_ms))
        else:
            # Zero-Wait GPU Loop (1ms) agar GPU terus bekerja mulus tanpa jeda istirahat (tidak jumping)
            wait_ms = 1

        key = cv2.waitKeyEx(wait_ms)
        if (key & 0xFF == ord('q')) or (key & 0xFF == 27):
            break
        elif key == 32 or (key & 0xFF == 32):
            paused = True
            last_out_img = out_img.copy()
        elif (key & 0xFF) in [ord('c'), ord('C')]:
            # Toggle langsung antara Video <-> Live Kamera USB / Laptop
            old_is_cam = stream.is_camera
            old_cam_idx = stream.active_cam_index
            stream.release()
            trackers.clear()
            motor_tracker.tracks.clear()
            bg_ego_flow.reset()
            projector = None
            vp_calibrator = None
            try:
                if not old_is_cam:
                    # Pindah dari Video ke Kamera (prioritas kamera USB indeks 1, fallback ke 0)
                    stream = AsyncVideoStream(1, is_camera=True, cam_w=args.cam_width, cam_h=args.cam_height, cam_fps=args.cam_fps)
                elif old_cam_idx == 1:
                    # Coba pindah ke kamera 0, atau kembali ke Video
                    try:
                        stream = AsyncVideoStream(0, is_camera=True, cam_w=args.cam_width, cam_h=args.cam_height, cam_fps=args.cam_fps)
                        if stream.active_cam_index == 1:
                            stream.release()
                            raise RuntimeError("Hanya 1 kamera terdeteksi")
                    except Exception:
                        stream = AsyncVideoStream(default_video_source, is_camera=False)
                else:
                    # Kembali ke Video
                    stream = AsyncVideoStream(default_video_source, is_camera=False)
            except Exception as e_cam:
                print(f"[WARN] Gagal pindah kamera ({e_cam}), kembali ke source sebelumnya.")
                stream = AsyncVideoStream(default_video_source, is_camera=False)

            fps_video = stream.fps
            target_frame_delay_ms = 1000.0 / fps_video
            total_frames = stream.total_frames
            seek_feedback = (f"SOURCE: {stream.source_label}", time.time() + 1.8)
            print(f"[INFO] Berpindah ke source: {stream.source_label} ({stream.w}x{stream.h})")
        elif (key & 0xFF) in [ord('f'), ord('F')]:
            sync_fps = not sync_fps
            mode_str = "SYNC FPS VIDEO" if sync_fps else "UNCAPPED FULL GPU SPEED"
            seek_feedback = (f"MODE KECEPATAN: {mode_str}", time.time() + 1.2)
        elif (key & 0xFF) in [ord('m'), ord('M')]:
            show_mask = not show_mask
            state_str = "ON" if show_mask else "OFF"
            seek_feedback = (f"OVERLAY MASK SEGMENTASI: {state_str}", time.time() + 1.2)
        elif (key & 0xFF) in [ord('b'), ord('B')]:
            show_bev = not show_bev
            state_str = "ON" if show_bev else "OFF"
            seek_feedback = (f"RADAR MINIMAP BEV: {state_str}", time.time() + 1.2)
        elif (key & 0xFF) in [ord('h'), ord('H')]:
            show_horizon = not show_horizon
            state_str = "ON" if show_horizon else "OFF"
            seek_feedback = (f"GARIS BATAS HORIZON LANGIT: {state_str}", time.time() + 1.2)
        elif (key & 0xFF) in [ord('['), ord('-')]:
            horizon_ratio = float(np.clip(horizon_ratio - 0.02, 0.0, 0.75))
            seek_feedback = (f"BATAS LANGIT NAIK: {int(horizon_ratio * 100)}% ATAS DI-SKIP", time.time() + 1.2)
        elif (key & 0xFF) in [ord(']'), ord('=')]:
            horizon_ratio = float(np.clip(horizon_ratio + 0.02, 0.0, 0.75))
            seek_feedback = (f"BATAS LANGIT TURUN: {int(horizon_ratio * 100)}% ATAS DI-SKIP", time.time() + 1.2)
        elif (key & 0xFF) in [ord('w'), ord('W')]:
            args.show_wings = not args.show_wings
            state_str = "ON" if args.show_wings else "OFF"
            seek_feedback = (f"VISUALISASI KOTAK ROI: {state_str}", time.time() + 1.2)
        elif is_key_right(key):
            if stream.is_camera:
                seek_feedback = ("[MODE LIVE KAMERA - SKIP +5s NONAKTIF]", time.time() + 1.2)
            else:
                seek_frames = int(5.0 * fps_video)
                frame_idx = min(total_frames - 1, frame_idx + seek_frames)
                stream.seek(frame_idx)
                trackers.clear()
                motor_tracker.tracks.clear()
                bg_ego_flow.reset()
                seek_feedback = (f">> SKIP +5s (Frame: {frame_idx}/{total_frames})", time.time() + 1.2)
        elif is_key_left(key):
            if stream.is_camera:
                seek_feedback = ("[MODE LIVE KAMERA - REWIND -5s NONAKTIF]", time.time() + 1.2)
            else:
                seek_frames = int(5.0 * fps_video)
                frame_idx = max(0, frame_idx - seek_frames)
                stream.seek(frame_idx)
                trackers.clear()
                motor_tracker.tracks.clear()
                bg_ego_flow.reset()
                seek_feedback = (f"<< REWIND -5s (Frame: {frame_idx}/{total_frames})", time.time() + 1.2)
        elif (key & 0xFF) in [ord('r'), ord('R')]:
            if recorder.active:
                saved = recorder.stop()
                seek_feedback = (f"VIDEO TERSIMPAN: {os.path.basename(saved) if saved else 'OK'}", time.time() + 2.0)
            else:
                path_rec = recorder.start(fps=fps_video)
                seek_feedback = (f"MULAI REKAM: {os.path.basename(path_rec)}", time.time() + 1.5)
        elif (key & 0xFF == ord('s')):
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(snapshot_dir, f"bev_{stamp}.png")
            cv2.imwrite(path, out_img)
            print(f"[SNAPSHOT] Tersimpan: {path}")
    except KeyboardInterrupt:
        print("\n[INFO] Dihentikan oleh pengguna (Ctrl+C). Menyimpan rekaman jika aktif...")
    finally:
        recorder.stop()
        stream.release()
        if not no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

