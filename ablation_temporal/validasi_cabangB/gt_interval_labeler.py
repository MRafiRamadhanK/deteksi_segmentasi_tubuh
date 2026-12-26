# -*- coding: utf-8 -*-
"""
Web App Anotasi Ground Truth Berbasis Interval Adil (Validasi 2 — Poin 1b & 3):
  - Mengambil titik uji secara sistematis tiap N frame terproses (mis. --step 60 atau 30)
    di folder `videodataset/short/` (bukan memilih frame peak).
  - 100% BLIND: hanya menampilkan frame mentah + kotak bernomor M1, M2, ... dari YOLO motor
    tanpa menampilkan prediksi sein, manuver, atau verdict sistem.
  - Dilengkapi pemutar klip 2 detik sebelum frame target `t` (JPEG sequence) agar
    penilaian arah belok & kedipan sein 100% akurat.
  - Simpan otomatis & resumable ke `ablation_temporal/validasi_cabangB/gt_short_labels.csv`.
"""
import argparse
import base64
import csv
import glob
import os
import sys
import threading

import cv2
import numpy as np
from flask import Flask, jsonify, render_template_string, request

CABANG_B_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(os.path.dirname(CABANG_B_DIR))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from main_track_c_bev_ipm import resolve_default_model_path

CSV_FIELDS = [
    "point_id", "video", "is_ai", "lighting", "proc_stride", "proc_idx",
    "frame_t", "time_sec", "motor_idx", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
    "gt_signal", "gt_maneuver", "gt_verdict_7", "gt_binary_anomaly", "skipped", "note",
]

VALID_VERDICTS = {"NORMAL_LURUS", "VALID_KIRI", "VALID_KANAN"}


def map_gt_to_verdict7(gt_signal: str, gt_maneuver: str):
    sig = (gt_signal or "MATI").upper().strip()
    man = (gt_maneuver or "LURUS").upper().strip()

    if man == "LURUS":
        if sig == "MATI":
            v7 = "NORMAL_LURUS"
        else:
            v7 = "ANOMALI_LUPA_MATI"
    elif man == "BELOK_KIRI":
        if sig == "KIRI":
            v7 = "VALID_KIRI"
        elif sig == "KANAN":
            v7 = "BAHAYA_KANAN_KIRI"
        else:
            v7 = "BELOK_TANPA_SEIN"
    elif man == "BELOK_KANAN":
        if sig == "KANAN":
            v7 = "VALID_KANAN"
        elif sig == "KIRI":
            v7 = "BAHAYA_KIRI_KANAN"
        else:
            v7 = "BELOK_TANPA_SEIN"
    else:
        v7 = "NORMAL_LURUS"

    is_anom = 0 if v7 in VALID_VERDICTS else 1
    return v7, is_anom


def build_interval_points(video_dir: str, step: int = 60, start: int = 45):
    """Membangun daftar titik uji interval sistematis dari seluruh video di `video_dir`."""
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    all_files = sorted(glob.glob(os.path.join(video_dir, "**", "*"), recursive=True))
    video_files = [p for p in all_files if os.path.isfile(p) and os.path.splitext(p)[1].lower() in exts]

    points = []
    for vpath in video_files:
        rel_v = os.path.relpath(vpath, video_dir).replace("\\", "/")
        stem_low = os.path.splitext(os.path.basename(vpath))[0].lower()
        is_ai = 1 if "_ai" in stem_low else 0
        lighting = "malam" if any(k in stem_low for k in ("malam", "malem", "isya", "maghrib")) else "siang"

        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            continue
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if (fps and 5 < fps < 120) else 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        proc_stride = 2 if fps >= 45.0 else 1
        total_proc = total_frames // proc_stride
        cur_start = start if total_proc > start + 5 else max(15, total_proc // 3)

        p_idx = cur_start
        while p_idx < total_proc - 2:
            frame_t = min(max(0, total_frames - 1), p_idx * proc_stride)
            point_id = f"{rel_v}::f{frame_t:06d}"
            points.append({
                "point_id": point_id,
                "video": rel_v,
                "video_path": os.path.abspath(vpath),
                "is_ai": is_ai,
                "lighting": lighting,
                "fps": round(fps, 2),
                "proc_stride": proc_stride,
                "proc_idx": p_idx,
                "frame_t": frame_t,
                "time_sec": round(frame_t / fps, 2),
                "total_frames": total_frames,
            })
            p_idx += step

    return points


class BlindMotorDetector:
    """Lazy loader YOLO motor-only (tanpa sein/manuver) untuk kotak bernomor M1, M2, ..."""

    def __init__(self):
        self._lock = threading.Lock()
        self._model = None
        self._motor_cls_ids = None
        self._cache = {}

    def _ensure_model(self):
        if self._model is not None:
            return
        from ultralytics import YOLO

        mpath = resolve_default_model_path()
        is_engine = str(mpath).endswith(".engine")
        self._model = YOLO(mpath, task="segment") if is_engine else YOLO(mpath)
        self._motor_cls_ids = [
            cid for cid, cname in self._model.names.items()
            if "motor" in cname.lower() and not any(k in cname.lower() for k in ("brake", "rem", "turn", "sein", "light"))
        ]

    def detect_motors(self, video_path: str, frame_t: int):
        key = (video_path, int(frame_t))
        if key in self._cache:
            return self._cache[key]

        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_t))
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            return None, []

        with self._lock:
            self._ensure_model()
            h_orig, w_orig = frame.shape[:2]
            y_horizon = int(0.32 * h_orig)
            roi = frame[y_horizon:, :]
            res = self._model.predict(roi, conf=0.20, iou=0.50, verbose=False)[0]

            boxes = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                confs = res.boxes.conf.cpu().numpy()
                for b, c, cf in zip(xyxy, clss, confs):
                    if c in self._motor_cls_ids and cf >= 0.20:
                        x1 = int(max(0, b[0]))
                        y1 = int(max(0, b[1] + y_horizon))
                        x2 = int(min(w_orig - 1, b[2]))
                        y2 = int(min(h_orig - 1, b[3] + y_horizon))
                        if (x2 - x1) >= 18 and (y2 - y1) >= 18:
                            boxes.append([x1, y1, x2, y2])

            # Urutkan dari kiri ke kanan / terbesar agar penomoran M1, M2 stabil
            boxes.sort(key=lambda b: (b[0], -(b[2] - b[0]) * (b[3] - b[1])))

        self._cache[key] = (frame, boxes)
        return frame, boxes


HTML_PAGE = """<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Blind GT Labeler — Validasi 2 (Interval Adil)</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', system-ui, sans-serif; background: #0f172a; color: #f8fafc; height: 100vh; display: flex; flex-direction: column; }
  header { background: #0b2240; border-bottom: 2px solid #0ea5e9; padding: 10px 18px; display: flex; align-items: center; justify-content: space-between; gap: 12px; }
  .title { font-size: 16px; font-weight: 800; color: #fff; }
  .sub { font-size: 12px; color: #bae6fd; }
  .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  select, button { font-family: inherit; font-size: 12.5px; border-radius: 7px; border: 1px solid #334155; padding: 6px 11px; cursor: pointer; }
  select { background: #1e293b; color: #f8fafc; }
  button { background: #1e293b; color: #e2e8f0; font-weight: 600; }
  button:hover { background: #334155; }
  button.primary { background: #0284c7; border-color: #38bdf8; color: #fff; }
  button.primary:hover { background: #0369a1; }
  button.success { background: #059669; border-color: #34d399; color: #fff; }
  button.success:hover { background: #047857; }
  button.warn { background: #b45309; border-color: #fbbf24; color: #fff; }
  .progress-pill { background: #1e293b; border: 1px solid #38bdf8; color: #7dd3fc; padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 700; }

  main { flex: 1; display: grid; grid-template-columns: 1.45fr 1fr; gap: 14px; padding: 14px 18px; overflow: hidden; }
  .left-pane { background: #020617; border: 1px solid #1e293b; border-radius: 10px; display: flex; flex-direction: column; overflow: hidden; }
  .media-bar { padding: 8px 12px; background: #111827; border-bottom: 1px solid #1e293b; display: flex; align-items: center; justify-content: space-between; font-size: 12px; color: #cbd5e1; }
  .img-box { flex: 1; display: flex; align-items: center; justify-content: center; overflow: hidden; padding: 6px; position: relative; }
  .img-box img { max-width: 100%; max-height: 100%; object-fit: contain; border-radius: 6px; }
  .clip-bar { padding: 8px 12px; background: #111827; border-top: 1px solid #1e293b; display: flex; align-items: center; gap: 10px; font-size: 12px; }
  .clip-bar input[type=range] { flex: 1; }

  .right-pane { background: #1e293b; border: 1px solid #334155; border-radius: 10px; display: flex; flex-direction: column; overflow: hidden; }
  .right-hd { padding: 10px 14px; background: #0f172a; border-bottom: 1px solid #334155; display: flex; justify-content: space-between; align-items: center; }
  .motor-list { flex: 1; overflow-y: auto; padding: 12px; display: flex; flex-direction: column; gap: 10px; }
  .m-card { background: #0f172a; border: 1px solid #334155; border-radius: 9px; padding: 10px 12px; }
  .m-card.skipped { opacity: 0.5; }
  .m-hd { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
  .m-id { font-weight: 800; font-size: 14px; color: #38bdf8; }
  .verdict-badge { font-size: 11px; font-weight: 800; padding: 3px 8px; border-radius: 999px; }
  .vb-ok { background: #064e3b; color: #6ee7b7; border: 1px solid #10b981; }
  .vb-anom { background: #7f1d1d; color: #fca5a5; border: 1px solid #ef4444; }
  .row-lbl { font-size: 11.5px; color: #94a3b8; margin: 5px 0 4px; font-weight: 700; }
  .pill-grp { display: flex; gap: 6px; flex-wrap: wrap; }
  .pill { padding: 5px 10px; border-radius: 6px; border: 1px solid #475569; background: #1e293b; color: #cbd5e1; font-size: 12px; font-weight: 700; cursor: pointer; }
  .pill.active-sig { background: #d97706; border-color: #fbbf24; color: #fff; }
  .pill.active-man { background: #0284c7; border-color: #38bdf8; color: #fff; }
  .right-ftr { padding: 10px 14px; background: #0f172a; border-top: 1px solid #334155; display: flex; flex-direction: column; gap: 8px; }
  .note-in { width: 100%; padding: 6px 9px; border-radius: 6px; border: 1px solid #334155; background: #1e293b; color: #f8fafc; font-size: 12px; }
  .btn-row { display: flex; gap: 8px; }
  .btn-row button { flex: 1; padding: 9px; font-size: 13px; }
</style>
</head>
<body>
<header>
  <div>
    <div class="title">Blind Ground-Truth Labeler — Validasi 2 (Interval Adil)</div>
    <div class="sub" id="metaSub">Memuat daftar titik...</div>
  </div>
  <div class="controls">
    <span class="progress-pill" id="progPill">0 / 0</span>
    <select id="videoSel" onchange="jumpToVideo()"></select>
    <button onclick="nav(-1)">&larr; Sebelumnya</button>
    <button onclick="nav(1)">Berikutnya &rarr;</button>
    <button class="primary" onclick="jumpNextUnlabeled()">Ke Belum Dilabeli</button>
  </div>
</header>

<main>
  <div class="left-pane">
    <div class="media-bar">
      <span id="frameInfo">Frame -</span>
      <span id="modeBadge">Mode: Frame Target (Blind)</span>
    </div>
    <div class="img-box">
      <img id="previewImg" src="" alt="Preview Frame">
    </div>
    <div class="clip-bar">
      <button class="primary" id="playBtn" onclick="toggleClip()">&#9654; Putar Klip 2 dtk (Spasi)</button>
      <button onclick="showTargetFrame()">Lihat Frame Target (T)</button>
      <input type="range" id="clipSlider" min="0" max="14" value="14" oninput="scrubClip(this.value)">
      <span id="clipStatus">-</span>
    </div>
  </div>

  <div class="right-pane">
    <div class="right-hd">
      <b style="font-size:13.5px">Motor Terdeteksi di Frame Target</b>
      <span id="savedStatus" style="font-size:11.5px;color:#94a3b8">Belum disimpan</span>
    </div>
    <div class="motor-list" id="motorList"></div>
    <div class="right-ftr">
      <input type="text" id="noteInput" class="note-in" placeholder="Catatan opsional untuk titik ini (mis. motor jauh, buram, dll.)">
      <div class="btn-row">
        <button class="warn" onclick="skipWholePoint()">Lewati Titik Ini</button>
        <button class="success" onclick="saveAndNext()">Simpan &amp; Lanjut (Enter)</button>
      </div>
    </div>
  </div>
</main>

<script>
let points = [];
let curIdx = 0;
let curMotors = [];
let clipFrames = [];
let clipTimer = null;
let clipPos = 0;

function computeVerdict7(sig, man) {
  if (man === 'LURUS') return sig === 'MATI' ? ['NORMAL_LURUS', 0] : ['ANOMALI_LUPA_MATI', 1];
  if (man === 'BELOK_KIRI') {
    if (sig === 'KIRI') return ['VALID_KIRI', 0];
    if (sig === 'KANAN') return ['BAHAYA_KANAN_KIRI', 1];
    return ['BELOK_TANPA_SEIN', 1];
  }
  if (man === 'BELOK_KANAN') {
    if (sig === 'KANAN') return ['VALID_KANAN', 0];
    if (sig === 'KIRI') return ['BAHAYA_KIRI_KANAN', 1];
    return ['BELOK_TANPA_SEIN', 1];
  }
  return ['NORMAL_LURUS', 0];
}

async function init() {
  const res = await fetch('/api/points');
  const data = await res.json();
  points = data.points;
  updateProgress(data.labeled_count);

  const vids = [...new Set(points.map(p => p.video))];
  const sel = document.getElementById('videoSel');
  sel.innerHTML = vids.map(v => `<option value="${v}">${v}</option>`).join('');

  const firstUnlabeled = points.findIndex(p => !p.labeled);
  curIdx = firstUnlabeled >= 0 ? firstUnlabeled : 0;
  await loadPoint(curIdx);
}

function updateProgress(cnt) {
  document.getElementById('progPill').textContent = `Selesai ${cnt} / ${points.length} titik`;
}

function stopClip() {
  if (clipTimer) { clearInterval(clipTimer); clipTimer = null; }
  document.getElementById('playBtn').textContent = '▶ Putar Klip 2 dtk (Spasi)';
}

async function loadPoint(idx) {
  stopClip();
  clipFrames = [];
  if (idx < 0 || idx >= points.length) return;
  curIdx = idx;
  const p = points[idx];
  document.getElementById('videoSel').value = p.video;
  document.getElementById('metaSub').textContent =
    `Titik ${idx + 1}/${points.length} · ${p.video} (${p.lighting}${p.is_ai ? ', AI' : ', Nyata'})`;
  document.getElementById('frameInfo').textContent =
    `Frame ${p.frame_t} (${p.time_sec} dtk) · stride=${p.proc_stride}`;
  document.getElementById('modeBadge').textContent = 'Mode: Frame Target (Blind)';
  document.getElementById('clipStatus').textContent = 'Klip siap dimuat';
  document.getElementById('motorList').innerHTML = '<div style="color:#94a3b8;font-size:13px">Mendeteksi motor...</div>';

  const res = await fetch(`/api/point/${idx}`);
  const d = await res.json();
  document.getElementById('previewImg').src = d.image_b64;
  document.getElementById('noteInput').value = d.note || '';
  document.getElementById('savedStatus').textContent = d.labeled ? 'Sudah tersimpan ✓' : 'Belum disimpan';
  document.getElementById('savedStatus').style.color = d.labeled ? '#34d399' : '#fbbf24';

  curMotors = d.motors;
  renderMotors();
}

function renderMotors() {
  const box = document.getElementById('motorList');
  if (!curMotors.length) {
    box.innerHTML = '<div style="color:#fbbf24;font-size:13px">Tidak ada motor terdeteksi di frame ini. Klik "Lewati Titik Ini" atau "Simpan &amp; Lanjut".</div>';
    return;
  }
  box.innerHTML = curMotors.map((m, i) => {
    const [v7, anom] = computeVerdict7(m.gt_signal, m.gt_maneuver);
    const vbCls = anom ? 'vb-anom' : 'vb-ok';
    return `
      <div class="m-card ${m.skipped ? 'skipped' : ''}">
        <div class="m-hd">
          <span class="m-id">Motor M${i + 1}</span>
          <div style="display:flex;align-items:center;gap:8px">
            <span class="verdict-badge ${vbCls}">${v7}</span>
            <label style="font-size:11.5px;color:#cbd5e1;cursor:pointer">
              <input type="checkbox" ${m.skipped ? 'checked' : ''} onchange="setSkip(${i}, this.checked)"> Abaikan
            </label>
          </div>
        </div>
        <div class="row-lbl">Sein Nyata:</div>
        <div class="pill-grp">
          ${['MATI','KIRI','KANAN'].map(s => `<button type="button" class="pill ${m.gt_signal===s?'active-sig':''}" onclick="setSig(${i},'${s}')">${s}</button>`).join('')}
        </div>
        <div class="row-lbl">Manuver Nyata:</div>
        <div class="pill-grp">
          ${['LURUS','BELOK_KIRI','BELOK_KANAN'].map(mn => `<button type="button" class="pill ${m.gt_maneuver===mn?'active-man':''}" onclick="setMan(${i},'${mn}')">${mn}</button>`).join('')}
        </div>
      </div>
    `;
  }).join('');
}

function setSig(i, s) { curMotors[i].gt_signal = s; renderMotors(); }
function setMan(i, mn) { curMotors[i].gt_maneuver = mn; renderMotors(); }
function setSkip(i, chk) { curMotors[i].skipped = chk ? 1 : 0; renderMotors(); }

async function toggleClip() {
  if (clipTimer) { stopClip(); return; }
  if (!clipFrames.length) {
    document.getElementById('clipStatus').textContent = 'Memuat klip 2 detik...';
    const res = await fetch(`/api/clip/${curIdx}`);
    const d = await res.json();
    clipFrames = d.frames || [];
  }
  if (!clipFrames.length) return;
  const sl = document.getElementById('clipSlider');
  sl.max = clipFrames.length - 1;
  clipPos = 0;
  document.getElementById('playBtn').textContent = '⏸ Jeda Klip (Spasi)';
  document.getElementById('modeBadge').textContent = 'Mode: Replay 2 Detik Sebelum Frame Target';
  clipTimer = setInterval(() => {
    const cf = clipFrames[clipPos];
    document.getElementById('previewImg').src = cf.b64;
    sl.value = clipPos;
    document.getElementById('clipStatus').textContent = `f=${cf.frame} (${clipPos + 1}/${clipFrames.length})`;
    clipPos = (clipPos + 1) % clipFrames.length;
  }, 150);
}

function scrubClip(val) {
  if (!clipFrames.length) return;
  stopClip();
  const cf = clipFrames[parseInt(val, 10)];
  if (cf) {
    document.getElementById('previewImg').src = cf.b64;
    document.getElementById('clipStatus').textContent = `f=${cf.frame}`;
  }
}

function showTargetFrame() {
  stopClip();
  loadPoint(curIdx);
}

async function saveCurrent(skipAll) {
  const payload = {
    point_idx: curIdx,
    note: document.getElementById('noteInput').value || '',
    motors: curMotors.map(m => ({ ...m, skipped: skipAll ? 1 : (m.skipped ? 1 : 0) }))
  };
  const res = await fetch('/api/save', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  const d = await res.json();
  points[curIdx].labeled = true;
  updateProgress(d.labeled_count);
}

async function saveAndNext() {
  await saveCurrent(false);
  if (curIdx + 1 < points.length) await loadPoint(curIdx + 1);
}

async function skipWholePoint() {
  await saveCurrent(true);
  if (curIdx + 1 < points.length) await loadPoint(curIdx + 1);
}

function nav(delta) {
  const ni = curIdx + delta;
  if (ni >= 0 && ni < points.length) loadPoint(ni);
}

function jumpToVideo() {
  const v = document.getElementById('videoSel').value;
  const idx = points.findIndex(p => p.video === v);
  if (idx >= 0) loadPoint(idx);
}

function jumpNextUnlabeled() {
  const idx = points.findIndex((p, i) => i > curIdx && !p.labeled);
  const fallback = idx >= 0 ? idx : points.findIndex(p => !p.labeled);
  if (fallback >= 0) loadPoint(fallback);
}

document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' && e.target.type === 'text') return;
  if (e.code === 'Space') { e.preventDefault(); toggleClip(); }
  else if (e.code === 'Enter') { e.preventDefault(); saveAndNext(); }
  else if (e.key === 't' || e.key === 'T') { showTargetFrame(); }
});

init();
</script>
</body>
</html>
"""


def create_app(video_dir: str, out_csv: str, step: int = 60, start: int = 45):
    app = Flask(__name__)
    points = build_interval_points(video_dir=video_dir, step=step, start=start)
    detector = BlindMotorDetector()
    csv_lock = threading.Lock()
    saved_by_point = {}

    if os.path.isfile(out_csv):
        with open(out_csv, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                pid = row["point_id"]
                saved_by_point.setdefault(pid, []).append(row)

    def count_labeled():
        return sum(1 for p in points if p["point_id"] in saved_by_point)

    @app.route("/")
    def index():
        return render_template_string(HTML_PAGE)

    @app.route("/api/points")
    def api_points():
        out = []
        for p in points:
            out.append({
                "point_id": p["point_id"],
                "video": p["video"],
                "is_ai": p["is_ai"],
                "lighting": p["lighting"],
                "frame_t": p["frame_t"],
                "time_sec": p["time_sec"],
                "proc_stride": p["proc_stride"],
                "labeled": p["point_id"] in saved_by_point,
            })
        return jsonify({"points": out, "labeled_count": count_labeled()})

    @app.route("/api/point/<int:idx>")
    def api_point(idx: int):
        p = points[idx]
        frame, boxes = detector.detect_motors(p["video_path"], p["frame_t"])
        if frame is None:
            return jsonify({"error": "Gagal membaca frame"}), 500

        vis = frame.copy()
        h, w = vis.shape[:2]
        for mi, b in enumerate(boxes):
            cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), (0, 230, 70), 3)
            lbl = f"M{mi + 1}"
            cv2.rectangle(vis, (b[0], max(0, b[1] - 32)), (b[0] + 66, b[1]), (0, 230, 70), -1)
            cv2.putText(vis, lbl, (b[0] + 6, max(22, b[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2, cv2.LINE_AA)

        if w > 960:
            nh = int(round(h * (960.0 / w)))
            vis = cv2.resize(vis, (960, nh), interpolation=cv2.INTER_AREA)
        _, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

        existing = saved_by_point.get(p["point_id"], [])
        note = existing[0]["note"] if existing else ""
        motors_payload = []
        for mi, b in enumerate(boxes):
            prev = existing[mi] if mi < len(existing) else None
            motors_payload.append({
                "motor_idx": mi,
                "bbox": b,
                "gt_signal": prev["gt_signal"] if prev else "MATI",
                "gt_maneuver": prev["gt_maneuver"] if prev else "LURUS",
                "skipped": int(prev["skipped"]) if prev else 0,
            })

        return jsonify({
            "image_b64": b64,
            "motors": motors_payload,
            "note": note,
            "labeled": p["point_id"] in saved_by_point,
        })

    @app.route("/api/clip/<int:idx>")
    def api_clip(idx: int):
        p = points[idx]
        t_end = int(p["frame_t"])
        t_start = max(0, t_end - 60 * int(p["proc_stride"]))
        sample_frames = np.linspace(t_start, t_end, 15, dtype=int).tolist()

        cap = cv2.VideoCapture(p["video_path"])
        out_frames = []
        for fno in sample_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fno))
            ret, fr = cap.read()
            if not ret or fr is None:
                continue
            h, w = fr.shape[:2]
            if w > 720:
                fr = cv2.resize(fr, (720, int(round(h * (720.0 / w)))), interpolation=cv2.INTER_AREA)
            cv2.putText(fr, f"Frame {fno}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 255), 2, cv2.LINE_AA)
            _, buf = cv2.imencode(".jpg", fr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            out_frames.append({
                "frame": int(fno),
                "b64": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"),
            })
        cap.release()
        return jsonify({"frames": out_frames})

    @app.route("/api/save", methods=["POST"])
    def api_save():
        data = request.get_json(force=True)
        p = points[int(data["point_idx"])]
        note = str(data.get("note", "") or "")
        motors = data.get("motors", [])

        new_rows = []
        if not motors:
            new_rows.append({
                "point_id": p["point_id"], "video": p["video"], "is_ai": p["is_ai"],
                "lighting": p["lighting"], "proc_stride": p["proc_stride"], "proc_idx": p["proc_idx"],
                "frame_t": p["frame_t"], "time_sec": p["time_sec"], "motor_idx": -1,
                "bbox_x1": 0, "bbox_y1": 0, "bbox_x2": 0, "bbox_y2": 0,
                "gt_signal": "MATI", "gt_maneuver": "LURUS",
                "gt_verdict_7": "NORMAL_LURUS", "gt_binary_anomaly": 0,
                "skipped": 1, "note": note,
            })
        else:
            for mi, m in enumerate(motors):
                b = m["bbox"]
                sig = m.get("gt_signal", "MATI")
                man = m.get("gt_maneuver", "LURUS")
                v7, is_anom = map_gt_to_verdict7(sig, man)
                new_rows.append({
                    "point_id": p["point_id"], "video": p["video"], "is_ai": p["is_ai"],
                    "lighting": p["lighting"], "proc_stride": p["proc_stride"], "proc_idx": p["proc_idx"],
                    "frame_t": p["frame_t"], "time_sec": p["time_sec"], "motor_idx": mi,
                    "bbox_x1": b[0], "bbox_y1": b[1], "bbox_x2": b[2], "bbox_y2": b[3],
                    "gt_signal": sig, "gt_maneuver": man,
                    "gt_verdict_7": v7, "gt_binary_anomaly": is_anom,
                    "skipped": int(m.get("skipped", 0)), "note": note,
                })

        with csv_lock:
            saved_by_point[p["point_id"]] = new_rows
            os.makedirs(os.path.dirname(out_csv), exist_ok=True)
            all_rows = []
            for pt in points:
                all_rows.extend(saved_by_point.get(pt["point_id"], []))
            tmp_path = out_csv + ".tmp"
            with open(tmp_path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                w.writeheader()
                w.writerows(all_rows)
            os.replace(tmp_path, out_csv)

        return jsonify({"ok": True, "labeled_count": count_labeled()})

    return app


def main():
    parser = argparse.ArgumentParser(description="Blind GT Labeler berbasis interval adil.")
    parser.add_argument("--video-dir", default=os.path.join("videodataset", "short"))
    parser.add_argument("--step", type=int, default=60, help="Interval frame terproses (default 60 = ~2 dtk)")
    parser.add_argument("--start", type=int, default=45, help="Frame terproses awal (default 45 = ~1.5 dtk)")
    parser.add_argument("--port", type=int, default=5200)
    parser.add_argument("--out-csv", default=os.path.join(CABANG_B_DIR, "gt_short_labels.csv"))
    args = parser.parse_args()

    os.chdir(WORKSPACE_DIR)
    app = create_app(args.video_dir, args.out_csv, step=args.step, start=args.start)
    print(f"[INFO] Blind GT Labeler berjalan di http://127.0.0.1:{args.port}")
    print(f"[INFO] Video dir: {args.video_dir} | Step: {args.step} frame terproses | Output: {args.out_csv}")
    app.run(host="127.0.0.1", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
