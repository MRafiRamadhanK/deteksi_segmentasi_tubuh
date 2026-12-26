"""
=============================================================================
WEB APP BROWSER — DETEKSI FALSE TURN SIGNAL SEPEDA MOTOR
File: web_app.py
=============================================================================
Antarmuka web lokal (Flask) yang otomatis terbuka di browser saat menjalankan
`python main_track_c_bev_ipm.py` (atau `python web_app.py`).

Fitur Utama:
  1. Langsung mengarah ke Live Kamera secara default saat dibuka.
  2. Tombol Upload Video (.mp4/.avi/.mov/.mkv/.webm) untuk deteksi real-time
     beserta kontrol Play/Pause, Skip +/-5s, Restart, dan Rekam/Download MP4.
  3. Tombol Upload Foto (.jpg/.jpeg/.png/.webp) untuk deteksi instan beserta
     tombol Download Hasil Foto (.png).
  4. Pilihan cepat Video Dataset lokal dari folder `videodataset/`.
  5. Tampilan deteksi ringkas 1 baris per motor (hanya status akhir, tanpa
     ID M-1 dan tanpa teks Abs/Rel/Ego).
=============================================================================
"""

import io
import os
import time
import queue
import socket
import logging
import threading
import webbrowser
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_file, abort
from werkzeug.serving import WSGIRequestHandler
from werkzeug.utils import secure_filename

from main_track_c_bev_ipm import (
    AsyncVideoStream,
    DetectionVideoRecorder,
    FalseTurnSignalEngine,
    resolve_default_model_path,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
RECORDINGS_DIR = os.path.join(BASE_DIR, "recordings")
SNAPSHOTS_DIR = os.path.join(BASE_DIR, "snapshots")
DATASET_DIR = os.path.join(BASE_DIR, "videodataset")

ALLOWED_VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
ALLOWED_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class LowLatencyWSGIHandler(WSGIRequestHandler):
    """Nonaktifkan algoritma Nagle TCP agar frame MJPEG di Windows localhost terkirim instan tanpa jeda."""
    disable_nagle_algorithm = True


def _encode_jpeg(frame_bgr, max_width=1024, quality=75):
    if frame_bgr is None:
        return None
    h, w = frame_bgr.shape[:2]
    if max_width and w > max_width:
        scale = max_width / float(w)
        frame_bgr = cv2.resize(frame_bgr, (max_width, max(2, int(h * scale))), interpolation=cv2.INTER_LINEAR)
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else None


def _render_status_placeholder(title, subtitle, hint="Upload Video / Foto di panel kanan atau sambungkan kamera USB."):
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    canvas[:] = (22, 16, 11)  # Deep navy-slate BGR

    # Subtle technical grid
    for x in range(0, 1280, 64):
        cv2.line(canvas, (x, 0), (x, 720), (32, 24, 17), 1)
    for y in range(0, 720, 64):
        cv2.line(canvas, (0, y), (1280, y), (32, 24, 17), 1)

    # Center card
    cx1, cy1, cx2, cy2 = 210, 210, 1070, 510
    cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), (34, 26, 19), -1)
    cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), (238, 211, 34), 2)

    # Camera icon circle
    cv2.circle(canvas, (640, 285), 34, (48, 38, 28), -1, cv2.LINE_AA)
    cv2.circle(canvas, (640, 285), 34, (238, 211, 34), 2, cv2.LINE_AA)
    cv2.rectangle(canvas, (620, 273), (654, 297), (238, 211, 34), 2)
    pts = np.array([[655, 281], [666, 274], [666, 296], [655, 289]], dtype=np.int32)
    cv2.polylines(canvas, [pts], True, (238, 211, 34), 2, cv2.LINE_AA)

    def _put_center(txt, y, scale, col, thick=1):
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.putText(canvas, txt, ((1280 - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)

    _put_center(title, 365, 0.85, (245, 245, 248), 2)
    _put_center(subtitle, 412, 0.56, (180, 195, 215), 1)
    _put_center(hint, 456, 0.50, (238, 211, 34), 1)
    return _encode_jpeg(canvas, max_width=1280, quality=85)


def _list_dataset_videos():
    if not os.path.isdir(DATASET_DIR):
        return []
    files = []
    for root_dir, dirs, filenames in os.walk(DATASET_DIR):
        dirs.sort()
        for fn in sorted(filenames):
            ext = os.path.splitext(fn)[1].lower()
            if ext in ALLOWED_VIDEO_EXT:
                full = os.path.join(root_dir, fn)
                rel = os.path.relpath(full, DATASET_DIR).replace("\\", "/")
                size_mb = round(os.path.getsize(full) / (1024 * 1024), 1)
                files.append({"name": rel, "size_mb": size_mb})
    files.sort(key=lambda item: ("/" in item["name"], item["name"].lower()))
    return files


class WebAppController:
    """
    Pengelola terpusat untuk mode Live Kamera, Video Upload/Dataset, dan Foto Upload.
    Seluruh inferensi GPU dilakukan melalui satu worker thread + engine lock agar
    TensorRT context di GTX 1650 tetap aman (thread-safe) meski banyak tab terbuka.
    """

    def __init__(self, engine: FalseTurnSignalEngine, cam_w=1280, cam_h=720, cam_fps=30):
        os.makedirs(UPLOADS_DIR, exist_ok=True)
        os.makedirs(RECORDINGS_DIR, exist_ok=True)
        os.makedirs(SNAPSHOTS_DIR, exist_ok=True)

        self.engine = engine
        self.cam_w = cam_w
        self.cam_h = cam_h
        self.cam_fps = cam_fps

        self._mode_lock = threading.RLock()
        self._frame_cond = threading.Condition()

        self.mode = "camera"  # "camera" | "video" | "photo"
        self.stream = None
        self.recorder = DetectionVideoRecorder(output_dir=RECORDINGS_DIR)

        self.paused = False
        self.sync_fps = False
        self.source_label = "Menginisialisasi Kamera..."
        self.camera_error = None
        self.active_cam_index = None
        self.video_path = None
        self.last_recording_file = None
        self.last_snapshot_file = None

        self._latest_jpeg = _render_status_placeholder(
            "Menghubungkan ke Kamera...",
            "Memuat YOLO26s-seg TensorRT GPU & membuka stream kamera.",
            "Mohon tunggu sebentar...",
        )
        self._latest_bgr = None
        self._photo_jpeg = None
        self._photo_png_bytes = None
        self._last_photo_raw_bgr = None
        self._photo_version = 0
        self._frame_seq = 0
        self._stream_epoch = 0

        self.fps_smooth = 0.0
        self.frame_idx = 0
        self.total_frames = 0
        self.source_fps = 30.0
        self.telemetry = {
            "gpu_ms": 0.0,
            "motor_count": 0,
            "brake_count": 0,
            "turn_count": 0,
            "verdicts": [],
            "counts": {"valid": 0, "anomaly": 0, "danger": 0, "normal": 0, "turn_on": 0},
        }

        self._stop_event = threading.Event()
        self._encode_q = queue.Queue(maxsize=1)
        self._encode_thread = threading.Thread(target=self._encode_loop, daemon=True)
        self._encode_thread.start()
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()

    def _enqueue_for_stream(self, bgr_frame, epoch):
        """Kirim frame hasil deteksi ke thread JPEG encoder terpisah tanpa memblokir GPU."""
        while not self._encode_q.empty():
            try:
                self._encode_q.get_nowait()
            except queue.Empty:
                break
        try:
            self._encode_q.put_nowait((epoch, bgr_frame))
        except queue.Full:
            pass

    def _encode_loop(self):
        while not self._stop_event.is_set():
            try:
                epoch, bgr_frame = self._encode_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if epoch != self._stream_epoch:
                continue
            jpeg_bytes = _encode_jpeg(bgr_frame, max_width=1024, quality=75)
            if jpeg_bytes is not None and epoch == self._stream_epoch:
                self._publish_frame(jpeg_bytes, bgr_frame)

    def _publish_frame(self, jpeg_bytes, bgr_frame=None):
        with self._frame_cond:
            self._latest_jpeg = jpeg_bytes
            if bgr_frame is not None:
                self._latest_bgr = bgr_frame
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def _stop_recording_locked(self):
        if self.recorder.active:
            saved = self.recorder.stop()
            if saved and os.path.exists(saved):
                self.last_recording_file = os.path.basename(saved)
            return saved
        return None

    def _release_stream_locked(self):
        if self.stream is not None:
            try:
                self.stream.release()
            except Exception:
                pass
            self.stream = None

    def start_camera(self, cam_index=None):
        with self._mode_lock:
            self._stop_recording_locked()
            self._release_stream_locked()
            self._stream_epoch += 1
            self.mode = "camera"
            self.paused = False
            self.video_path = None
            self.frame_idx = 0
            self.total_frames = 0
            self.fps_smooth = 0.0
            self.camera_error = None
            self.engine.reset_tracking(hold_frames=max(15, int(0.85 * self.cam_fps)))

            req_idx = 0 if cam_index is None else int(cam_index)
            try:
                self.stream = AsyncVideoStream(
                    req_idx,
                    is_camera=True,
                    cam_w=self.cam_w,
                    cam_h=self.cam_h,
                    cam_fps=self.cam_fps,
                    loop=True,
                )
                self.active_cam_index = self.stream.active_cam_index
                self.source_fps = self.stream.fps
                self.source_label = self.stream.source_label
                self.camera_error = None
                return True, self.source_label
            except Exception as exc:
                self.stream = None
                self.active_cam_index = None
                self.source_label = "Kamera Belum Terdeteksi"
                self.camera_error = str(exc)
                placeholder = _render_status_placeholder(
                    "Kamera Belum Terdeteksi",
                    "Pastikan webcam / kamera USB terhubung dan tidak sedang dipakai aplikasi lain.",
                    "Klik 'Aktifkan Kamera' untuk coba lagi, atau Upload Video / Foto di panel kanan.",
                )
                self._publish_frame(placeholder, None)
                return False, self.camera_error

    def start_video(self, video_path, display_name=None):
        if not os.path.isfile(video_path):
            return False, f"File video tidak ditemukan: {video_path}"

        with self._mode_lock:
            self._stop_recording_locked()
            self._release_stream_locked()
            self._stream_epoch += 1
            self.camera_error = None
            self.paused = False
            self.fps_smooth = 0.0

            try:
                stream = AsyncVideoStream(video_path, is_camera=False, loop=True)
            except Exception as exc:
                return False, f"Gagal membuka video: {exc}"

            self.stream = stream
            self.mode = "video"
            self.video_path = video_path
            self.source_fps = stream.fps
            self.total_frames = stream.total_frames
            self.frame_idx = 0
            label_name = display_name or os.path.basename(video_path)
            self.source_label = f"VIDEO: {label_name}"
            self.engine.reset_tracking(hold_frames=max(15, int(0.85 * stream.fps)))
            return True, self.source_label

    def process_photo_bytes(self, raw_bytes, filename="foto.jpg"):
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return False, "File gambar tidak valid atau gagal didekode."

        with self._mode_lock:
            self._stop_recording_locked()
            self._release_stream_locked()
            self._stream_epoch += 1
            self.mode = "photo"
            self.paused = False
            self.camera_error = None
            self.video_path = None
            self.frame_idx = 1
            self.total_frames = 1
            self.fps_smooth = 0.0
            self.source_label = f"FOTO: {filename}"

        annotated, info = self.engine.process_frame(img_bgr, is_photo=True)
        ok_png, png_buf = cv2.imencode(".png", annotated)
        png_bytes = png_buf.tobytes() if ok_png else None
        jpeg_bytes = _encode_jpeg(annotated, max_width=1600, quality=92)

        with self._mode_lock:
            self._last_photo_raw_bgr = img_bgr.copy()
            self._photo_jpeg = jpeg_bytes
            self._photo_png_bytes = png_bytes
            self._photo_version += 1
            self._latest_bgr = annotated
            self.telemetry = info

        self._publish_frame(jpeg_bytes, annotated)
        return True, {
            "source_label": self.source_label,
            "photo_version": self._photo_version,
            "telemetry": info,
        }

    def toggle_pause(self):
        with self._mode_lock:
            if self.mode == "photo":
                return False
            self.paused = not self.paused
            return self.paused

    def seek_relative(self, delta_seconds: float):
        with self._mode_lock:
            if self.mode != "video" or self.stream is None or self.stream.is_camera:
                return False, "Skip hanya tersedia pada mode Video."
            delta_frames = int(round(delta_seconds * self.source_fps))
            target = max(0, min(max(0, self.total_frames - 1), self.frame_idx + delta_frames))
            self.stream.seek(target)
            self.frame_idx = target
            self.engine.reset_tracking()
            return True, target

    def restart_video(self):
        with self._mode_lock:
            if self.mode != "video" or self.stream is None:
                return False, "Restart hanya tersedia pada mode Video."
            self.stream.seek(0)
            self.frame_idx = 0
            self.paused = False
            self.engine.reset_tracking()
            return True, 0

    def toggle_record(self):
        with self._mode_lock:
            if self.mode == "photo":
                return False, {"error": "Rekam video hanya untuk mode Kamera atau Video."}
            if self.recorder.active:
                saved = self._stop_recording_locked()
                return True, {
                    "recording": False,
                    "filename": os.path.basename(saved) if saved else None,
                }
            fps_rec = self.source_fps if (5.0 <= self.source_fps <= 60.0) else 30.0
            path = self.recorder.start(fps=fps_rec)
            return True, {
                "recording": True,
                "filename": os.path.basename(path) if path else None,
            }

    def save_snapshot(self):
        with self._mode_lock:
            frame = None if self._latest_bgr is None else self._latest_bgr.copy()
        if frame is None:
            return False, None
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"snapshot_{stamp}.png"
        fpath = os.path.join(SNAPSHOTS_DIR, fname)
        cv2.imwrite(fpath, frame)
        with self._mode_lock:
            self.last_snapshot_file = fname
        return True, fname

    def update_settings(self, payload: dict):
        reprocess_photo = None
        with self._mode_lock:
            if "show_mask" in payload:
                self.engine.show_mask = bool(payload["show_mask"])
            if "show_bev" in payload:
                self.engine.show_bev = bool(payload["show_bev"])
            if "show_horizon" in payload:
                self.engine.show_horizon = bool(payload["show_horizon"])
            if "horizon_ratio" in payload:
                val = float(payload["horizon_ratio"])
                self.engine.horizon_ratio = float(np.clip(val, 0.0, 0.65))
            if "sync_fps" in payload:
                self.sync_fps = bool(payload["sync_fps"])
            if self.mode == "photo" and "show_mask" in payload and self._last_photo_raw_bgr is not None:
                reprocess_photo = self._last_photo_raw_bgr.copy()

        if reprocess_photo is not None:
            annotated, info = self.engine.process_frame(reprocess_photo, is_photo=True)
            ok_png, png_buf = cv2.imencode(".png", annotated)
            png_bytes = png_buf.tobytes() if ok_png else None
            jpeg_bytes = _encode_jpeg(annotated, max_width=1600, quality=92)
            with self._mode_lock:
                self._photo_jpeg = jpeg_bytes
                self._photo_png_bytes = png_bytes
                self._photo_version += 1
                self._latest_bgr = annotated
                self.telemetry = info
            self._publish_frame(jpeg_bytes, annotated)

    def get_status(self):
        with self._mode_lock:
            return {
                "mode": self.mode,
                "source_label": self.source_label,
                "active_cam_index": self.active_cam_index,
                "camera_error": self.camera_error,
                "paused": self.paused,
                "fps": round(self.fps_smooth, 1),
                "source_fps": round(self.source_fps, 1),
                "frame_idx": self.frame_idx,
                "total_frames": self.total_frames,
                "backend": self.engine.backend_label,
                "gpu": self.engine.gpu_label,
                "device": self.engine.device.upper(),
                "recording": self.recorder.active,
                "rec_duration": self.recorder.duration_str() if self.recorder.active else "00:00",
                "last_recording_file": self.last_recording_file,
                "last_snapshot_file": self.last_snapshot_file,
                "photo_version": self._photo_version,
                "telemetry": self.telemetry,
                "settings": {
                    "show_mask": self.engine.show_mask,
                    "show_bev": self.engine.show_bev,
                    "show_horizon": self.engine.show_horizon,
                    "horizon_ratio": round(self.engine.horizon_ratio, 2),
                    "sync_fps": self.sync_fps,
                },
            }

    def get_latest_photo_jpeg(self):
        with self._mode_lock:
            return self._photo_jpeg

    def get_latest_photo_png(self):
        with self._mode_lock:
            return self._photo_png_bytes

    def mjpeg_generator(self):
        last_seq = -1
        while not self._stop_event.is_set():
            with self._frame_cond:
                if self._frame_seq == last_seq:
                    self._frame_cond.wait(timeout=0.5)
                jpeg = self._latest_jpeg
                last_seq = self._frame_seq
            if jpeg:
                header = (
                    f"--frame\r\n"
                    f"Content-Type: image/jpeg\r\n"
                    f"Content-Length: {len(jpeg)}\r\n\r\n"
                ).encode("ascii")
                yield header + jpeg + b"\r\n"

    def _worker_loop(self):
        while not self._stop_event.is_set():
            with self._mode_lock:
                mode = self.mode
                paused = self.paused
                stream = self.stream
                sync_fps = self.sync_fps
                src_fps = self.source_fps
                epoch = self._stream_epoch

            if mode == "photo" or paused or stream is None:
                time.sleep(0.03)
                continue

            t0 = time.perf_counter()
            ok, f_idx, frame = stream.read()
            if not ok or frame is None:
                time.sleep(0.015)
                continue

            # Untuk video 50/60 FPS, lompati 1 frame per siklus agar kecepatan putar tetap real-time (~1.0x)
            if mode == "video" and src_fps >= 45.0:
                ok2, f_idx2, frame2 = stream.read()
                if ok2 and frame2 is not None:
                    f_idx, frame = f_idx2, frame2

            annotated, info = self.engine.process_frame(frame, is_photo=False)

            with self._mode_lock:
                # Pastikan mode tidak berubah di tengah inferensi
                if self.stream is not stream or self.mode == "photo":
                    continue
                self.frame_idx = f_idx
                self.telemetry = info
                if self.recorder.active:
                    self.recorder.write(annotated)

            # Encode JPEG dilakukan secara paralel di _encode_thread agar GPU langsung lanjut ke frame berikutnya!
            self._enqueue_for_stream(annotated, epoch)

            elapsed = time.perf_counter() - t0
            if mode == "video" and sync_fps and src_fps > 1.0:
                eff_fps = src_fps / 2.0 if src_fps >= 45.0 else src_fps
                target_dt = 1.0 / eff_fps
                sleep_dt = target_dt - elapsed
                if sleep_dt > 0.001:
                    time.sleep(sleep_dt)

            total_dt = time.perf_counter() - t0
            curr_fps = 1.0 / max(1e-4, total_dt)
            with self._mode_lock:
                self.fps_smooth = 0.85 * self.fps_smooth + 0.15 * curr_fps if self.fps_smooth > 0 else curr_fps

    def shutdown(self):
        self._stop_event.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        with self._mode_lock:
            self._stop_recording_locked()
            self._release_stream_locked()


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Deteksi False Turn Signal — Live Kamera, Video &amp; Foto</title>
<style>
  :root {
    --bg: #080d18;
    --surface: #101828;
    --surface-2: #162238;
    --border: rgba(148, 163, 184, 0.16);
    --text: #f1f5f9;
    --muted: #94a3b8;
    --cyan: #22d3ee;
    --cyan-dim: rgba(34, 211, 238, 0.14);
    --green: #10b981;
    --amber: #f59e0b;
    --red: #ef4444;
    --radius: 14px;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: radial-gradient(circle at 12% 0%, #101d35 0%, var(--bg) 52%);
    color: var(--text);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    padding: 14px 22px;
    background: rgba(16, 24, 40, 0.96);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 20;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .brand-icon {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: linear-gradient(135deg, #06b6d4, #2563eb);
    display: grid;
    place-items: center;
    font-weight: 800;
    font-size: 16px;
    color: #fff;
    box-shadow: 0 0 20px rgba(34, 211, 238, 0.25);
  }
  .brand h1 {
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.2px;
  }
  .brand p {
    font-size: 12px;
    color: var(--muted);
    margin-top: 2px;
  }
  .header-pills {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: var(--surface-2);
    border: 1px solid var(--border);
    font-variant-numeric: tabular-nums;
  }
  .pill.live { border-color: rgba(16, 185, 129, 0.45); color: #6ee7b7; }
  .pill.video { border-color: rgba(34, 211, 238, 0.45); color: #67e8f9; }
  .pill.photo { border-color: rgba(245, 158, 11, 0.45); color: #fcd34d; }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--green);
    box-shadow: 0 0 8px var(--green);
  }
  .dot.video { background: var(--cyan); box-shadow: 0 0 8px var(--cyan); }
  .dot.photo { background: var(--amber); box-shadow: 0 0 8px var(--amber); }

  main {
    flex: 1;
    display: grid;
    grid-template-columns: minmax(0, 1fr) 360px;
    gap: 18px;
    padding: 18px 22px 24px;
    max-width: 1720px;
    width: 100%;
    margin: 0 auto;
  }
  @media (max-width: 1080px) {
    main { grid-template-columns: 1fr; }
  }

  .stage-wrap {
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .viewport-card {
    position: relative;
    background: #04070f;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
    aspect-ratio: 16 / 9;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.45);
  }
  .viewport-card img {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
    background: #04070f;
  }
  .hidden { display: none !important; }

  .rec-badge {
    position: absolute;
    top: 14px;
    left: 14px;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.88);
    border: 1.5px solid var(--red);
    color: #fff;
    font-size: 12px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }
  .rec-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: var(--red);
    animation: pulse 1s infinite;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.3; transform: scale(0.85); }
  }

  .busy-overlay {
    position: absolute;
    inset: 0;
    background: rgba(8, 13, 24, 0.78);
    backdrop-filter: blur(4px);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 12px;
    z-index: 10;
  }
  .spinner {
    width: 38px;
    height: 38px;
    border: 3px solid rgba(34, 211, 238, 0.2);
    border-top-color: var(--cyan);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  .playback-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    padding: 12px 16px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
  }
  .btn-row {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
  }
  .source-caption {
    font-size: 13px;
    color: var(--muted);
    font-weight: 500;
    font-variant-numeric: tabular-nums;
  }
  .source-caption strong { color: var(--text); }

  .alert-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 11px 14px;
    border-radius: 11px;
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.4);
    color: #fde68a;
    font-size: 13px;
  }

  .sidebar {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 15px;
  }
  .card-title {
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    color: var(--cyan);
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }

  .btn {
    appearance: none;
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text);
    padding: 9px 13px;
    border-radius: 10px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 7px;
    transition: all 0.16s ease;
    text-decoration: none;
  }
  .btn:hover { background: #1e2d4a; border-color: rgba(34, 211, 238, 0.45); }
  .btn:active { transform: translateY(1px); }
  .btn-primary {
    background: linear-gradient(135deg, #0891b2, #2563eb);
    border-color: rgba(34, 211, 238, 0.5);
    color: #fff;
  }
  .btn-primary:hover { filter: brightness(1.1); }
  .btn-danger {
    background: rgba(239, 68, 68, 0.18);
    border-color: rgba(239, 68, 68, 0.55);
    color: #fca5a5;
  }
  .btn-danger:hover { background: rgba(239, 68, 68, 0.28); }
  .btn-success {
    background: rgba(16, 185, 129, 0.18);
    border-color: rgba(16, 185, 129, 0.55);
    color: #6ee7b7;
  }
  .btn-success:hover { background: rgba(16, 185, 129, 0.28); }
  .btn-full { width: 100%; }

  .cam-row {
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 8px;
    margin-bottom: 10px;
  }
  select {
    background: var(--surface-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 8px 10px;
    font-size: 13px;
    outline: none;
  }
  select:focus { border-color: var(--cyan); }

  .upload-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-bottom: 12px;
  }
  .drop-tile {
    border: 1.5px dashed rgba(34, 211, 238, 0.35);
    background: rgba(34, 211, 238, 0.05);
    border-radius: 12px;
    padding: 14px 10px;
    text-align: center;
    cursor: pointer;
    transition: all 0.16s ease;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 6px;
  }
  .drop-tile:hover, .drop-tile.dragover {
    background: rgba(34, 211, 238, 0.14);
    border-color: var(--cyan);
  }
  .drop-tile .icon { font-size: 22px; line-height: 1; }
  .drop-tile .lbl { font-size: 13px; font-weight: 700; color: var(--text); }
  .drop-tile .sub { font-size: 11px; color: var(--muted); }

  .dataset-row {
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 8px;
    padding-top: 10px;
    border-top: 1px solid var(--border);
  }

  .stats-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin-bottom: 12px;
  }
  .stat-box {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 10px;
    text-align: center;
  }
  .stat-val {
    font-size: 18px;
    font-weight: 800;
    color: var(--text);
    font-variant-numeric: tabular-nums;
  }
  .stat-lbl {
    font-size: 11px;
    color: var(--muted);
    margin-top: 2px;
  }

  .verdict-list {
    display: flex;
    flex-direction: column;
    gap: 6px;
    max-height: 155px;
    overflow-y: auto;
  }
  .verdict-item {
    font-size: 12px;
    font-weight: 600;
    padding: 7px 10px;
    border-radius: 8px;
    background: var(--surface-2);
    border-left: 3px solid #64748b;
  }
  .verdict-item.valid { border-left-color: var(--green); color: #86efac; }
  .verdict-item.anomaly { border-left-color: var(--amber); color: #fcd34d; }
  .verdict-item.danger { border-left-color: var(--red); color: #fca5a5; }
  .verdict-item.turn { border-left-color: var(--cyan); color: #67e8f9; }
  .verdict-empty { font-size: 12px; color: var(--muted); text-align: center; padding: 8px 0; }

  .toggle-list {
    display: flex;
    flex-direction: column;
    gap: 9px;
  }
  .toggle-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 13px;
    color: #cbd5e1;
  }
  .switch {
    position: relative;
    width: 40px;
    height: 22px;
  }
  .switch input { opacity: 0; width: 0; height: 0; }
  .slider {
    position: absolute;
    inset: 0;
    background: #334155;
    border-radius: 999px;
    cursor: pointer;
    transition: 0.2s;
  }
  .slider:before {
    content: "";
    position: absolute;
    width: 16px;
    height: 16px;
    left: 3px;
    bottom: 3px;
    background: #fff;
    border-radius: 50%;
    transition: 0.2s;
  }
  .switch input:checked + .slider { background: #0891b2; }
  .switch input:checked + .slider:before { transform: translateX(18px); }

  .range-row {
    display: flex;
    flex-direction: column;
    gap: 5px;
    margin-top: 4px;
    font-size: 12px;
    color: var(--muted);
  }
  .range-head {
    display: flex;
    justify-content: space-between;
    color: #cbd5e1;
  }
  input[type="range"] { width: 100%; accent-color: var(--cyan); }

  .toast {
    position: fixed;
    bottom: 20px;
    right: 22px;
    background: #0f172a;
    border: 1px solid var(--cyan);
    color: var(--text);
    padding: 10px 16px;
    border-radius: 10px;
    font-size: 13px;
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.5);
    opacity: 0;
    transform: translateY(10px);
    pointer-events: none;
    transition: all 0.2s ease;
    z-index: 50;
  }
  .toast.show { opacity: 1; transform: translateY(0); }
</style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-icon">FS</div>
      <div>
        <h1>Deteksi False Turn Signal Sepeda Motor</h1>
        <p>YOLO26s-seg TensorRT GPU &bull; HSV Hotspot &bull; IPM + TCN-BiGRU Attention</p>
      </div>
    </div>
    <div class="header-pills">
      <span id="modePill" class="pill live"><span id="modeDot" class="dot"></span><span id="modeText">LIVE KAMERA</span></span>
      <span id="fpsPill" class="pill">0.0 FPS</span>
      <span id="gpuPill" class="pill">GPU: 0.0 ms</span>
      <span id="backendPill" class="pill">TensorRT</span>
    </div>
  </header>

  <main>
    <section class="stage-wrap">
      <div id="cameraAlert" class="alert-banner hidden">
        <span id="cameraAlertText">Kamera belum terdeteksi.</span>
        <button class="btn btn-primary" onclick="activateCamera()">Coba Lagi</button>
      </div>

      <div class="viewport-card">
        <img id="liveStream" src="/video_feed" alt="Live Detection Stream" />
        <img id="photoView" class="hidden" alt="Hasil Deteksi Foto" />

        <div id="recBadge" class="rec-badge hidden">
          <span class="rec-dot"></span>
          <span>REC <span id="recDur">00:00</span></span>
        </div>

        <div id="busyOverlay" class="busy-overlay hidden">
          <div class="spinner"></div>
          <div id="busyText" style="font-size:14px;font-weight:600;">Memproses file...</div>
        </div>
      </div>

      <div class="playback-bar">
        <div class="source-caption">
          Sumber: <strong id="sourceLabel">Memuat...</strong>
          <span id="frameProgress" style="margin-left:10px;"></span>
        </div>

        <div id="videoControls" class="btn-row hidden">
          <button class="btn" onclick="sendControl('seek', -5)">&#9194; -5s</button>
          <button id="pauseBtn" class="btn btn-primary" onclick="sendControl('pause')">&#9208; Pause</button>
          <button class="btn" onclick="sendControl('seek', 5)">+5s &#9193;</button>
          <button class="btn" onclick="sendControl('restart')">&#8634; Ulang</button>
        </div>

        <div id="photoControls" class="btn-row hidden">
          <a id="downloadPhotoBtn" class="btn btn-success" href="/download/photo" download>&#11015; Download Hasil Foto (.png)</a>
          <button class="btn btn-primary" onclick="activateCamera()">&#128249; Kembali ke Kamera</button>
        </div>
      </div>
    </section>

    <aside class="sidebar">
      <div class="card">
        <div class="card-title"><span>Sumber Deteksi</span></div>
        <div class="cam-row">
          <button class="btn btn-primary" onclick="activateCamera()">&#128249; Kamera Langsung</button>
          <select id="camSelect" title="Pilih Indeks Kamera">
            <option value="auto">Auto</option>
            <option value="0">Cam #0</option>
            <option value="1">Cam #1 USB</option>
            <option value="2">Cam #2</option>
          </select>
        </div>

        <div class="upload-grid">
          <label id="videoDrop" class="drop-tile">
            <span class="icon">&#127916;</span>
            <span class="lbl">Upload Video</span>
            <span class="sub">MP4, AVI, MOV, MKV</span>
            <input id="videoInput" type="file" accept="video/*,.mp4,.avi,.mov,.mkv,.webm" hidden />
          </label>

          <label id="photoDrop" class="drop-tile">
            <span class="icon">&#128247;</span>
            <span class="lbl">Upload Foto</span>
            <span class="sub">JPG, PNG, WEBP</span>
            <input id="photoInput" type="file" accept="image/*,.jpg,.jpeg,.png,.webp,.bmp" hidden />
          </label>
        </div>

        <div id="datasetRow" class="dataset-row hidden">
          <select id="datasetSelect"></select>
          <button class="btn" onclick="playDatasetVideo()">Putar</button>
        </div>
      </div>

      <div class="card">
        <div class="card-title">
          <span>Hasil Deteksi Saat Ini</span>
        </div>
        <div class="stats-grid">
          <div class="stat-box">
            <div id="statMotor" class="stat-val">0</div>
            <div class="stat-lbl">Motor</div>
          </div>
          <div class="stat-box">
            <div id="statTurn" class="stat-val" style="color:var(--amber);">0</div>
            <div class="stat-lbl">Sein Aktif</div>
          </div>
          <div class="stat-box">
            <div id="statAnomaly" class="stat-val" style="color:var(--red);">0</div>
            <div class="stat-lbl">Anomali/Bahaya</div>
          </div>
        </div>
        <div id="verdictList" class="verdict-list">
          <div class="verdict-empty">Belum ada motor terdeteksi di frame.</div>
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span>Rekam &amp; Simpan</span></div>
        <div class="btn-row" style="flex-direction:column;align-items:stretch;">
          <button id="recordBtn" class="btn btn-danger btn-full" onclick="toggleRecord()">&#9210; Mulai Rekam Video (.mp4)</button>
          <a id="downloadRecBtn" class="btn btn-success btn-full hidden" href="#" download>&#11015; Download Rekaman Terakhir</a>
          <button class="btn btn-full" onclick="saveSnapshot()">&#128248; Simpan Snapshot Layar (.png)</button>
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span>Pengaturan Tampilan</span></div>
        <div class="toggle-list">
          <label class="toggle-row">
            <span>Mask Segmentasi GPU</span>
            <span class="switch"><input id="togMask" type="checkbox" checked onchange="pushSettings()" /><span class="slider"></span></span>
          </label>
          <label class="toggle-row">
            <span>Radar Minimap BEV</span>
            <span class="switch"><input id="togBev" type="checkbox" checked onchange="pushSettings()" /><span class="slider"></span></span>
          </label>
          <label class="toggle-row">
            <span>Garis Batas Horizon</span>
            <span class="switch"><input id="togHorizon" type="checkbox" checked onchange="pushSettings()" /><span class="slider"></span></span>
          </label>
          <label class="toggle-row">
            <span>Sinkron FPS Normal (Video)</span>
            <span class="switch"><input id="togSync" type="checkbox" onchange="pushSettings()" /><span class="slider"></span></span>
          </label>
          <div class="range-row">
            <div class="range-head">
              <span>Batas Langit (Horizon ROI)</span>
              <strong id="horizonVal">32%</strong>
            </div>
            <input id="horizonSlider" type="range" min="0" max="60" step="2" value="32" oninput="onHorizonInput(this.value)" onchange="pushSettings()" />
          </div>
        </div>
      </div>
    </aside>
  </main>

  <div id="toast" class="toast"></div>

<script>
  let currentMode = "camera";
  let lastPhotoVer = 0;
  let settingsSyncedOnce = false;

  function showToast(msg) {
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(el._t);
    el._t = setTimeout(() => el.classList.remove("show"), 2600);
  }

  function setBusy(active, text = "Memproses...") {
    const ov = document.getElementById("busyOverlay");
    document.getElementById("busyText").textContent = text;
    ov.classList.toggle("hidden", !active);
  }

  function onHorizonInput(val) {
    document.getElementById("horizonVal").textContent = val + "%";
  }

  async function activateCamera() {
    const sel = document.getElementById("camSelect").value;
    setBusy(true, "Membuka kamera langsung...");
    try {
      const res = await fetch("/api/camera", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ cam_index: sel === "auto" ? null : parseInt(sel, 10) }),
      });
      const data = await res.json();
      if (data.ok) {
        switchViewport("camera");
        showToast("Kamera aktif: " + data.message);
      } else {
        switchViewport("camera");
        showToast("Kamera belum terdeteksi.");
      }
      await pollStatus();
    } catch (e) {
      showToast("Gagal menghubungi server kamera.");
    } finally {
      setBusy(false);
    }
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function switchViewport(mode, photoVersion) {
    const live = document.getElementById("liveStream");
    const photo = document.getElementById("photoView");
    const vidCtrl = document.getElementById("videoControls");
    const phoCtrl = document.getElementById("photoControls");
    const recBtn = document.getElementById("recordBtn");

    if (mode === "photo") {
      if (!live.classList.contains("hidden")) {
        live.classList.add("hidden");
        live.removeAttribute("src");
      }
      photo.classList.remove("hidden");
      if (photoVersion && photoVersion !== lastPhotoVer) {
        lastPhotoVer = photoVersion;
        photo.src = "/photo_result?v=" + photoVersion + "&t=" + Date.now();
      }
      vidCtrl.classList.add("hidden");
      phoCtrl.classList.remove("hidden");
      recBtn.classList.add("hidden");
    } else {
      photo.classList.add("hidden");
      if (live.classList.contains("hidden") || !live.getAttribute("src")) {
        live.src = "/video_feed?t=" + Date.now();
        live.classList.remove("hidden");
      }
      vidCtrl.classList.toggle("hidden", mode !== "video");
      phoCtrl.classList.add("hidden");
      recBtn.classList.remove("hidden");
    }
    currentMode = mode;
  }

  async function uploadVideoFile(file) {
    if (!file) return;
    setBusy(true, "Mengunggah & membuka video: " + file.name);
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await fetch("/api/upload/video", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok || !data.ok) {
        showToast(data.error || "Gagal memproses video.");
        return;
      }
      switchViewport("video");
      showToast("Video diputar: " + file.name);
      await pollStatus();
    } catch (e) {
      showToast("Error saat upload video.");
    } finally {
      setBusy(false);
    }
  }

  async function uploadPhotoFile(file) {
    if (!file) return;
    setBusy(true, "Mendeteksi foto dengan YOLO26s-seg GPU...");
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await fetch("/api/upload/photo", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok || !data.ok) {
        showToast(data.error || "Gagal memproses foto.");
        return;
      }
      switchViewport("photo", data.photo_version);
      showToast("Deteksi foto selesai (" + data.telemetry.motor_count + " motor)");
      await pollStatus();
    } catch (e) {
      showToast("Error saat upload foto.");
    } finally {
      setBusy(false);
    }
  }

  async function playDatasetVideo() {
    const name = document.getElementById("datasetSelect").value;
    if (!name) return;
    setBusy(true, "Membuka video dataset: " + name);
    try {
      const res = await fetch("/api/dataset_video", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: name }),
      });
      const data = await res.json();
      if (data.ok) {
        switchViewport("video");
        showToast("Memutar dataset: " + name);
        await pollStatus();
      } else {
        showToast(data.error || "Gagal membuka video.");
      }
    } finally {
      setBusy(false);
    }
  }

  async function sendControl(action, value = 0) {
    const res = await fetch("/api/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, value }),
    });
    const data = await res.json();
    if (data.ok) await pollStatus();
  }

  async function toggleRecord() {
    const res = await fetch("/api/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "record" }),
    });
    const data = await res.json();
    if (data.ok) {
      if (data.recording) {
        showToast("Mulai merekam video (.mp4)...");
      } else if (data.filename) {
        showToast("Rekaman tersimpan: " + data.filename);
      }
      await pollStatus();
    }
  }

  async function saveSnapshot() {
    const res = await fetch("/api/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "snapshot" }),
    });
    const data = await res.json();
    if (data.ok && data.filename) {
      showToast("Snapshot tersimpan di snapshots/" + data.filename);
    } else {
      showToast("Belum ada frame untuk disimpan.");
    }
  }

  async function pushSettings() {
    const payload = {
      show_mask: document.getElementById("togMask").checked,
      show_bev: document.getElementById("togBev").checked,
      show_horizon: document.getElementById("togHorizon").checked,
      sync_fps: document.getElementById("togSync").checked,
      horizon_ratio: parseInt(document.getElementById("horizonSlider").value, 10) / 100.0,
    };
    await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  }

  let lastVerdictsKey = "";
  function renderVerdicts(verdicts) {
    const key = (verdicts || []).join("|");
    if (key === lastVerdictsKey) return;
    lastVerdictsKey = key;
    const box = document.getElementById("verdictList");
    if (!verdicts || verdicts.length === 0) {
      box.innerHTML = '<div class="verdict-empty">Belum ada motor terdeteksi di frame.</div>';
      return;
    }
    box.innerHTML = verdicts.map((v) => {
      let cls = "";
      if (v.includes("VALID")) cls = "valid";
      else if (v.includes("BAHAYA")) cls = "danger";
      else if (v.includes("ANOMALI")) cls = "anomaly";
      else if (v.includes("SEIN") && !v.includes("SEIN OFF")) cls = "turn";
      return `<div class="verdict-item ${cls}">${escapeHtml(v)}</div>`;
    }).join("");
  }

  async function pollStatus() {
    try {
      const res = await fetch("/api/status");
      if (!res.ok) return;
      const st = await res.json();

      switchViewport(st.mode, st.photo_version);

      // Header pills
      const pill = document.getElementById("modePill");
      const dot = document.getElementById("modeDot");
      const mTxt = document.getElementById("modeText");
      pill.className = "pill " + (st.mode === "camera" ? "live" : st.mode);
      dot.className = "dot " + (st.mode === "camera" ? "" : st.mode);
      mTxt.textContent = st.mode === "camera" ? "LIVE KAMERA" : (st.mode === "video" ? "MODE VIDEO" : "MODE FOTO");

      document.getElementById("fpsPill").textContent = st.mode === "photo" ? "FOTO" : `${st.fps.toFixed(1)} FPS`;
      document.getElementById("gpuPill").textContent = `GPU: ${st.telemetry.gpu_ms} ms`;
      document.getElementById("backendPill").textContent = st.backend;
      document.getElementById("sourceLabel").textContent = st.source_label;

      const fp = document.getElementById("frameProgress");
      if (st.mode === "video" && st.total_frames > 0) {
        fp.textContent = `Frame ${st.frame_idx} / ${st.total_frames}`;
      } else {
        fp.textContent = "";
      }

      // Camera error banner
      const camAlert = document.getElementById("cameraAlert");
      if (st.mode === "camera" && st.camera_error) {
        document.getElementById("cameraAlertText").textContent = st.camera_error;
        camAlert.classList.remove("hidden");
      } else {
        camAlert.classList.add("hidden");
      }

      // Pause button
      const pauseBtn = document.getElementById("pauseBtn");
      pauseBtn.innerHTML = st.paused ? "&#9654; Lanjut" : "&#9208; Pause";

      // Recording state
      const recBadge = document.getElementById("recBadge");
      const recBtn = document.getElementById("recordBtn");
      const dlRecBtn = document.getElementById("downloadRecBtn");
      recBadge.classList.toggle("hidden", !st.recording);
      document.getElementById("recDur").textContent = st.rec_duration;
      if (st.recording) {
        recBtn.innerHTML = `&#9209; Stop &amp; Simpan Rekaman (${st.rec_duration})`;
        recBtn.className = "btn btn-primary btn-full";
      } else {
        recBtn.innerHTML = "&#9210; Mulai Rekam Video (.mp4)";
        recBtn.className = "btn btn-danger btn-full";
      }
      if (st.last_recording_file && !st.recording) {
        dlRecBtn.href = "/download/recording/" + encodeURIComponent(st.last_recording_file);
        dlRecBtn.innerHTML = "&#11015; Download " + st.last_recording_file;
        dlRecBtn.classList.remove("hidden");
      } else {
        dlRecBtn.classList.add("hidden");
      }

      // Telemetry stats
      const t = st.telemetry || {};
      const counts = t.counts || {};
      document.getElementById("statMotor").textContent = t.motor_count ?? 0;
      document.getElementById("statTurn").textContent = t.turn_count ?? 0;
      document.getElementById("statAnomaly").textContent = (counts.anomaly || 0) + (counts.danger || 0);
      renderVerdicts(t.verdicts || []);

      if (!settingsSyncedOnce && st.settings) {
        settingsSyncedOnce = true;
        document.getElementById("togMask").checked = st.settings.show_mask;
        document.getElementById("togBev").checked = st.settings.show_bev;
        document.getElementById("togHorizon").checked = st.settings.show_horizon;
        document.getElementById("togSync").checked = st.settings.sync_fps;
        const pct = Math.round(st.settings.horizon_ratio * 100);
        document.getElementById("horizonSlider").value = pct;
        document.getElementById("horizonVal").textContent = pct + "%";
      }
    } catch (e) {}
  }

  async function loadDatasetList() {
    try {
      const res = await fetch("/api/datasets");
      const data = await res.json();
      if (data.files && data.files.length > 0) {
        const sel = document.getElementById("datasetSelect");
        sel.innerHTML = data.files.map((f) => `<option value="${escapeHtml(f.name)}">${escapeHtml(f.name)} (${f.size_mb} MB)</option>`).join("");
        document.getElementById("datasetRow").classList.remove("hidden");
      }
    } catch (e) {}
  }

  function setupDropZone(tileId, inputId, handler) {
    const tile = document.getElementById(tileId);
    const input = document.getElementById(inputId);
    input.addEventListener("change", () => {
      if (input.files && input.files[0]) {
        handler(input.files[0]);
        input.value = "";
      }
    });
    ["dragenter", "dragover"].forEach((ev) => tile.addEventListener(ev, (e) => {
      e.preventDefault();
      tile.classList.add("dragover");
    }));
    ["dragleave", "drop"].forEach((ev) => tile.addEventListener(ev, (e) => {
      e.preventDefault();
      tile.classList.remove("dragover");
    }));
    tile.addEventListener("drop", (e) => {
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        handler(e.dataTransfer.files[0]);
      }
    });
  }

  setupDropZone("videoDrop", "videoInput", uploadVideoFile);
  setupDropZone("photoDrop", "photoInput", uploadPhotoFile);
  loadDatasetList();
  pollStatus();
  setInterval(pollStatus, 750);
</script>
</body>
</html>
"""


def create_app(controller: WebAppController) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024  # Hingga 1 GB untuk upload video 1080p/4K

    @app.route("/")
    def index():
        return Response(HTML_PAGE, mimetype="text/html")

    @app.route("/video_feed")
    def video_feed():
        return Response(
            controller.mjpeg_generator(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    @app.route("/photo_result")
    def photo_result():
        jpeg = controller.get_latest_photo_jpeg()
        if not jpeg:
            abort(404)
        return Response(
            jpeg,
            mimetype="image/jpeg",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    @app.route("/download/photo")
    def download_photo():
        png_bytes = controller.get_latest_photo_png()
        if not png_bytes:
            abort(404)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return send_file(
            io.BytesIO(png_bytes),
            as_attachment=True,
            download_name=f"hasil_deteksi_foto_{stamp}.png",
            mimetype="image/png",
        )

    @app.route("/download/recording/<path:filename>")
    def download_recording(filename):
        safe = secure_filename(os.path.basename(filename))
        target = os.path.join(RECORDINGS_DIR, safe)
        if not safe or not os.path.isfile(target):
            abort(404)
        return send_file(target, as_attachment=True, download_name=safe, mimetype="video/mp4")

    @app.route("/api/status")
    def api_status():
        return jsonify(controller.get_status())

    @app.route("/api/datasets")
    def api_datasets():
        return jsonify({"files": _list_dataset_videos()})

    @app.route("/api/camera", methods=["POST"])
    def api_camera():
        data = request.get_json(silent=True) or {}
        cam_idx = data.get("cam_index", None)
        ok, msg = controller.start_camera(cam_index=cam_idx)
        return jsonify({"ok": ok, "message": msg})

    @app.route("/api/upload/video", methods=["POST"])
    def api_upload_video():
        f = request.files.get("file")
        if f is None or not f.filename:
            return jsonify({"ok": False, "error": "Tidak ada file video yang dipilih."}), 400
        ext = os.path.splitext(f.filename)[1].lower()
        if ext not in ALLOWED_VIDEO_EXT:
            return jsonify({"ok": False, "error": f"Format video '{ext}' tidak didukung."}), 400
        safe_name = secure_filename(f.filename) or f"video{ext}"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(UPLOADS_DIR, f"{stamp}_{safe_name}")
        f.save(save_path)
        ok, msg = controller.start_video(save_path, display_name=f.filename)
        if not ok:
            return jsonify({"ok": False, "error": msg}), 500
        return jsonify({"ok": True, "source_label": msg})

    @app.route("/api/upload/photo", methods=["POST"])
    def api_upload_photo():
        f = request.files.get("file")
        if f is None or not f.filename:
            return jsonify({"ok": False, "error": "Tidak ada file foto yang dipilih."}), 400
        ext = os.path.splitext(f.filename)[1].lower()
        if ext not in ALLOWED_IMAGE_EXT:
            return jsonify({"ok": False, "error": f"Format foto '{ext}' tidak didukung."}), 400
        raw_bytes = f.read()
        ok, result = controller.process_photo_bytes(raw_bytes, filename=f.filename)
        if not ok:
            return jsonify({"ok": False, "error": result}), 400
        return jsonify({"ok": True, **result})

    @app.route("/api/dataset_video", methods=["POST"])
    def api_dataset_video():
        data = request.get_json(silent=True) or {}
        raw_rel = str(data.get("filename", "")).strip().replace("\\", "/").lstrip("/")
        base_abs = os.path.abspath(DATASET_DIR)
        target = os.path.abspath(os.path.join(base_abs, raw_rel))
        if not raw_rel or os.path.commonpath([base_abs, target]) != base_abs or not os.path.isfile(target):
            return jsonify({"ok": False, "error": "Video dataset tidak ditemukan."}), 404
        ok, msg = controller.start_video(target, display_name=raw_rel)
        return jsonify({"ok": ok, "source_label": msg, "error": None if ok else msg})

    @app.route("/api/control", methods=["POST"])
    def api_control():
        data = request.get_json(silent=True) or {}
        action = str(data.get("action", "")).lower()
        if action == "pause":
            paused = controller.toggle_pause()
            return jsonify({"ok": True, "paused": paused})
        if action == "seek":
            sec = float(data.get("value", 0))
            ok, pos = controller.seek_relative(sec)
            return jsonify({"ok": ok, "frame_idx": pos})
        if action == "restart":
            ok, pos = controller.restart_video()
            return jsonify({"ok": ok, "frame_idx": pos})
        if action == "record":
            ok, res = controller.toggle_record()
            return jsonify({"ok": ok, **res})
        if action == "snapshot":
            ok, fname = controller.save_snapshot()
            return jsonify({"ok": ok, "filename": fname})
        return jsonify({"ok": False, "error": f"Aksi tidak dikenal: {action}"}), 400

    @app.route("/api/settings", methods=["POST"])
    def api_settings():
        data = request.get_json(silent=True) or {}
        controller.update_settings(data)
        return jsonify({"ok": True, "settings": controller.get_status()["settings"]})

    return app


def _find_free_port(preferred_port=5000):
    for port in range(int(preferred_port), int(preferred_port) + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return int(preferred_port)


def launch_web_app(
    model_path=None,
    camera_index=None,
    port=5000,
    open_browser=True,
    cam_w=1280,
    cam_h=720,
    cam_fps=30,
    horizon_ratio=0.32,
):
    model_path = model_path or resolve_default_model_path()
    print("=" * 78)
    print("  WEB APP DETEKSI FALSE TURN SIGNAL (BROWSER MODE)  ")
    print("=" * 78)
    print(f"[INFO] Memuat model GPU : {model_path}")

    engine = FalseTurnSignalEngine(
        model_path=model_path,
        horizon_ratio=horizon_ratio,
    )
    print(f"[INFO] Compute Device   : {engine.device.upper()} ({engine.gpu_label})")
    print(f"[INFO] Backend Model    : {engine.backend_label}")

    controller = WebAppController(engine=engine, cam_w=cam_w, cam_h=cam_h, cam_fps=cam_fps)

    # Langsung mengarah ke Live Kamera saat aplikasi dibuka
    cam_ok, cam_msg = controller.start_camera(cam_index=camera_index)
    if cam_ok:
        print(f"[INFO] Kamera Aktif     : {cam_msg}")
    else:
        print(f"[WARN] Kamera Startup   : {cam_msg}")
        print("[INFO] Web App tetap aktif — Anda bisa sambungkan kamera atau Upload Video / Foto di browser.")

    active_port = _find_free_port(port)
    url = f"http://127.0.0.1:{active_port}"
    print(f"[INFO] Alamat Web App   : {url}")
    print("[INFO] Tekan Ctrl+C di terminal ini untuk menghentikan server.\n")

    # Kurangi log HTTP spam di terminal
    logging.getLogger("werkzeug").setLevel(logging.WARNING)

    app = create_app(controller)

    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    try:
        app.run(
            host="127.0.0.1",
            port=active_port,
            debug=False,
            threaded=True,
            use_reloader=False,
            request_handler=LowLatencyWSGIHandler,
        )
    except KeyboardInterrupt:
        print("\n[INFO] Menutup Web App...")
    finally:
        controller.shutdown()
        print("[INFO] Server & kamera berhasil ditutup dengan bersih.")


if __name__ == "__main__":
    launch_web_app()
