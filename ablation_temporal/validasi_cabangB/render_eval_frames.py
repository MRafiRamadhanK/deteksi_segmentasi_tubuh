import argparse
import os
import sys
import cv2
import pandas as pd
import torch

WORKSPACE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from main_track_c_bev_ipm import FalseTurnSignalEngine, resolve_default_model_path
from ablation_temporal.validasi_cabangB.models_cabangB import CABANG_B_STAGES, build_stage_model

CABANG_B_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description="Render dan simpan gambar frame hasil deteksi Validasi Cabang B.")
    parser.add_argument("--gt-csv", default=os.path.join(CABANG_B_DIR, "gt_short_labels.csv"))
    parser.add_argument("--video-dir", default=os.path.join("videodataset", "short"))
    parser.add_argument("--weights-dir", default=os.path.join(CABANG_B_DIR, "weights"))
    parser.add_argument("--out-dir", default=os.path.join(os.path.dirname(CABANG_B_DIR), "validasi_end_to_end", "frames"))
    parser.add_argument("--stage", type=int, default=4, choices=[1, 2, 3, 4], help="Stage 1..4 (default: 4 Full System)")
    parser.add_argument("--video", type=str, default=None, help="Filter nama video tertentu (opsional)")
    parser.add_argument("--max-width", type=int, default=1280, help="Resize lebar maksimum gambar output (0 = native)")
    args = parser.parse_args()

    os.chdir(WORKSPACE_DIR)
    df = pd.read_csv(args.gt_csv, encoding="utf-8-sig")
    df = df[df["skipped"].astype(int) == 0].copy()
    if args.video:
        df = df[df["video"] == args.video].copy()
    if len(df) == 0:
        raise RuntimeError("Tidak ada sampel GT aktif untuk dirender.")

    stage_cfg = next(s for s in CABANG_B_STAGES if s["id"] == args.stage)
    save_dir = os.path.join(args.out_dir, f"stage{args.stage}")
    os.makedirs(save_dir, exist_ok=True)

    engine = FalseTurnSignalEngine(model_path=resolve_default_model_path(), horizon_ratio=0.32)
    engine.show_mask = True
    engine.show_bev = True
    engine.show_horizon = True

    if stage_cfg["kind"] == "rule":
        engine.seq_net = build_stage_model(stage_cfg, hidden_dim=48).to(engine.device).eval()
    else:
        wpath = os.path.join(args.weights_dir, f"{stage_cfg['key']}.pt")
        ckpt = torch.load(wpath, map_location=engine.device, weights_only=False)
        net = build_stage_model(stage_cfg, hidden_dim=ckpt.get("hidden_dim", 48)).to(engine.device)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        engine.seq_net = net

    print(f"[RENDER] Stage {args.stage}: {stage_cfg['short_name']} -> {save_dir}")
    total_saved = 0

    for vname, vdf in df.groupby("video", sort=True):
        vpath = os.path.join(args.video_dir, vname)
        if not os.path.isfile(vpath):
            print(f"  [SKIP] Video tidak ditemukan: {vpath}")
            continue

        target_frames = sorted(set(int(x) for x in vdf["frame_t"].tolist()))
        max_f = max(target_frames)
        target_set = set(target_frames)
        stride = int(vdf["proc_stride"].iloc[0]) if "proc_stride" in vdf.columns else 1
        stem = os.path.splitext(vname)[0]

        engine.reset_tracking()
        cap = cv2.VideoCapture(vpath)
        f_idx = 0
        saved_v = 0
        while f_idx <= max_f:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            if f_idx % stride == 0:
                annotated, _ = engine.process_frame(fr.copy(), is_photo=False)
                if f_idx in target_set:
                    out_img = annotated
                    if args.max_width > 0 and out_img.shape[1] > args.max_width:
                        sc = args.max_width / float(out_img.shape[1])
                        out_img = cv2.resize(out_img, (args.max_width, max(2, int(round(out_img.shape[0] * sc)))), interpolation=cv2.INTER_AREA)
                    out_path = os.path.join(save_dir, f"{stem}_f{f_idx:06d}.jpg")
                    cv2.imwrite(out_path, out_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    saved_v += 1
                    total_saved += 1
            f_idx += 1
        cap.release()
        print(f"  -> {vname}: {saved_v} frame disimpan")

    print(f"[SELESAI] Total {total_saved} gambar frame disimpan di: {save_dir}")


if __name__ == "__main__":
    main()
