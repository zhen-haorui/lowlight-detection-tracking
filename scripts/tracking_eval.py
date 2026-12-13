#!/usr/bin/env python3
"""ByteTrack tracking on synthetically darkened MOT17-02 (first 150 frames).

Synthetic low light: I_dark = 255 * (I/255)^2.0  (gamma darkening).
Variants compared with identical detector/tracker settings:
  dark_raw : darkened frames as-is
  gamma04  : darkened + Gamma correction gamma=0.4 (net exponent 0.8)
  zero_dce : darkened + Zero-DCE enhancement

Detector: YOLO11n COCO pretrained, person class only, imgsz=960,
conf=0.1, NMS IoU=0.7. Tracker: Ultralytics ByteTrack implementation
(Zhang et al., ECCV 2022) with scripts/bytetrack_lowlight.yaml
(default thresholds; see that file for a tested-and-rejected
low-threshold variant),
https://github.com/ifzhang/ByteTrack).

GT: MOT17 gt.txt, consider flag=1 and class=1 (pedestrian) only,
frames 1..150. Metrics: MOTA / IDF1 / ID switches with per-frame
Hungarian matching at IoU>=0.5 (scipy linear_sum_assignment);
IDF1 via global GT-id/track-id assignment maximising matched pairs.
Note: synthetic darkening is a simulation, not real night footage.
"""
import csv
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from common import ROOT, gamma_correct, load_zero_dce, zero_dce_enhance
from detection_eval import iou

N_FRAMES = 150
DARK_GAMMA = 2.0
VARIANTS = ["bright", "dark_raw", "gamma04", "zero_dce"]
IMGSZ = 960
CONF = 0.1


def darken(img_bgr):
    x = img_bgr.astype(np.float64) / 255.0
    return (np.power(x, DARK_GAMMA) * 255).round().astype(np.uint8)


def load_gt(seq_dir: Path):
    gt = {}  # frame -> {id: xyxy}
    for line in (seq_dir / "gt" / "gt.txt").read_text().splitlines():
        p = line.split(",")
        frame, tid = int(p[0]), int(p[1])
        x, y, w, h = map(float, p[2:6])
        consider, cls = int(p[6]), int(p[7])
        if frame > N_FRAMES or consider != 1 or cls != 1:
            continue
        gt.setdefault(frame, {})[tid] = (x, y, x + w, y + h)
    return gt


def evaluate(tracks, gt):
    """tracks: frame -> {track_id: xyxy}. Returns MOTA/IDF1/IDSW etc."""
    fn = fp = idsw = 0
    n_gt = sum(len(v) for v in gt.values())
    n_pred = sum(len(v) for v in tracks.values())
    last_match = {}          # gt_id -> track_id of previous match
    pair_counts = {}         # (gt_id, track_id) -> matched frames
    for frame in range(1, N_FRAMES + 1):
        g = gt.get(frame, {})
        t = tracks.get(frame, {})
        g_ids, t_ids = list(g), list(t)
        matched_g, matched_t = set(), set()
        if g_ids and t_ids:
            cost = np.ones((len(g_ids), len(t_ids)))
            for i, gid in enumerate(g_ids):
                for j, tid in enumerate(t_ids):
                    cost[i, j] = 1 - iou(g[gid], t[tid])
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] <= 0.5:  # IoU >= 0.5
                    gid, tid = g_ids[i], t_ids[j]
                    matched_g.add(gid)
                    matched_t.add(tid)
                    if gid in last_match and last_match[gid] != tid:
                        idsw += 1
                    last_match[gid] = tid
                    pair_counts[(gid, tid)] = pair_counts.get((gid, tid), 0) + 1
        fn += len(g_ids) - len(matched_g)
        fp += len(t_ids) - len(matched_t)
    mota = 1 - (fn + fp + idsw) / n_gt if n_gt else 0.0
    # IDF1: global assignment maximising identity true positives
    g_all = sorted({g for g, _ in pair_counts})
    t_all = sorted({t for _, t in pair_counts})
    idtp = 0
    if g_all and t_all:
        gain = np.zeros((len(g_all), len(t_all)))
        for (g, t), c in pair_counts.items():
            gain[g_all.index(g), t_all.index(t)] = c
        rows, cols = linear_sum_assignment(-gain)
        idtp = int(gain[rows, cols].sum())
    idfn, idfp = n_gt - idtp, n_pred - idtp
    idf1 = 2 * idtp / (2 * idtp + idfp + idfn) if idtp else 0.0
    return {"mota": mota, "idf1": idf1, "id_switches": idsw,
            "fn": fn, "fp": fp, "gt_boxes": n_gt, "pred_boxes": n_pred,
            "idtp": idtp}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    help="run only these variants and merge into existing "
                         "results/tracking_summary.json if present")
    args = ap.parse_args()
    run_variants = args.only or VARIANTS
    seq_dir = (ROOT / "data" / "_hf_mot17" / "train" / "MOT17-02-FRCNN")
    gt = load_gt(seq_dir)
    print(f"GT pedestrian boxes in {N_FRAMES} frames: "
          f"{sum(len(v) for v in gt.values())}, "
          f"identities: {len({i for v in gt.values() for i in v})}")

    dce = load_zero_dce(ROOT / "weights" / "Epoch99.pth")
    work = ROOT / "data" / "_mot_variants"  # frames cached across runs

    summary = {}
    key_frames = [30, 75, 120]
    panels = {f: {} for f in key_frames}

    for variant in run_variants:
        vdir = work / variant
        vdir.mkdir(parents=True, exist_ok=True)
        timing_file = work / f"{variant}_preprocess.json"
        cached = (len(list(vdir.glob("*.jpg"))) == N_FRAMES
                  and timing_file.exists())
        pre_times = []
        for frame in range(1, N_FRAMES + 1):
            if cached:
                break
            img = cv2.imread(str(seq_dir / "img1" / f"{frame:06d}.jpg"))
            t0 = time.perf_counter()
            if variant == "bright":
                proc = img  # un-darkened reference (pipeline sanity check)
            elif variant == "dark_raw":
                proc = darken(img)
            elif variant == "gamma04":
                rgb = cv2.cvtColor(darken(img), cv2.COLOR_BGR2RGB)
                proc = cv2.cvtColor(gamma_correct(rgb, 0.4),
                                    cv2.COLOR_RGB2BGR)
            else:
                rgb = cv2.cvtColor(darken(img), cv2.COLOR_BGR2RGB)
                proc = cv2.cvtColor(zero_dce_enhance(dce, rgb),
                                    cv2.COLOR_RGB2BGR)
            pre_times.append(time.perf_counter() - t0)
            cv2.imwrite(str(vdir / f"{frame:06d}.jpg"), proc,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        if cached:
            pre_mean_ms = json.loads(timing_file.read_text())["mean_ms"]
        else:
            pre_mean_ms = float(np.mean(pre_times) * 1000)
            timing_file.write_text(json.dumps({"mean_ms": pre_mean_ms}))

        model = YOLO(str(ROOT / "weights" / "yolo11n.pt"))
        tracks = {}
        t0 = time.perf_counter()
        results = model.track(source=str(vdir), tracker=str(Path(__file__).parent / "bytetrack_lowlight.yaml"),
                              classes=[0], conf=CONF, iou=0.7, imgsz=IMGSZ,
                              stream=True, verbose=False)
        for frame, res in enumerate(results, start=1):
            frame_tracks = {}
            if res.boxes.id is not None:
                for box, tid in zip(res.boxes.xyxy.tolist(),
                                    res.boxes.id.tolist()):
                    frame_tracks[int(tid)] = tuple(box)
            tracks[frame] = frame_tracks
            if frame in panels:
                img = cv2.imread(str(vdir / f"{frame:06d}.jpg"))
                for tid, box in frame_tracks.items():
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    cv2.putText(img, str(tid), (x1, max(20, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255),
                                2)
                cv2.putText(img, f"{variant} frame {frame}", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
                panels[frame][variant] = cv2.resize(img, (640, 360))
        track_time = time.perf_counter() - t0
        metrics = evaluate(tracks, gt)
        metrics.update({
            "preprocess_ms_per_frame": pre_mean_ms,
            "detect_track_ms_per_frame": track_time / N_FRAMES * 1000,
            "n_track_ids": len({t for v in tracks.values() for t in v}),
        })
        summary[variant] = metrics
        print(f"{variant}: MOTA={metrics['mota']:.4f} "
              f"IDF1={metrics['idf1']:.4f} IDSW={metrics['id_switches']} "
              f"FN={metrics['fn']} FP={metrics['fp']}")

    if all(v in panels[key_frames[0]] for v in VARIANTS):
        rows = [np.hstack([panels[f][v] for v in VARIANTS])
                for f in key_frames]
        cv2.imwrite(str(ROOT / "results" / "tracking_keyframes.png"),
                    np.vstack(rows))
    # merge with previous results when running a subset of variants
    prev_path = ROOT / "results" / "tracking_summary.json"
    if args.only and prev_path.exists():
        prev = json.loads(prev_path.read_text()).get("variants", {})
        prev.update(summary)
        summary = {v: prev[v] for v in VARIANTS if v in prev}

    meta = {
        "sequence": "MOT17-02 train, first 150 frames, 1920x1080, 30fps",
        "synthetic_low_light": f"I_dark = 255*(I/255)^{DARK_GAMMA}",
        "detector": f"YOLO11n COCO pretrained, person only, imgsz={IMGSZ}, "
                    f"conf={CONF}, NMS IoU=0.7",
        "tracker": "Ultralytics ByteTrack implementation with "
                   "scripts/bytetrack_lowlight.yaml (default thresholds "
                   "track_high=0.25, track_low=0.1, new_track=0.25), "
                   "Zhang et al. ECCV 2022",
        "gt_filter": "consider=1 and class=1 (pedestrian)",
        "metrics": "MOTA/IDF1/IDSW, per-frame Hungarian matching IoU>=0.5, "
                   "own implementation with scipy",
        "environment": "4-core CPU, no GPU",
        "variants": summary,
    }
    with open(ROOT / "results" / "tracking_summary.json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    with open(ROOT / "results" / "tracking_ablation.csv", "w",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "MOTA", "IDF1", "ID_switches", "FN", "FP",
                    "GT_boxes", "pred_boxes", "track_ids",
                    "preprocess_ms_per_frame", "detect_track_ms_per_frame"])
        for v in VARIANTS:
            s = summary[v]
            w.writerow([v, f"{s['mota']:.4f}", f"{s['idf1']:.4f}",
                        s["id_switches"], s["fn"], s["fp"], s["gt_boxes"],
                        s["pred_boxes"], s["n_track_ids"],
                        f"{s['preprocess_ms_per_frame']:.1f}",
                        f"{s['detect_track_ms_per_frame']:.1f}"])
    print("written results/tracking_summary.json, tracking_ablation.csv, "
          "tracking_keyframes.png")


if __name__ == "__main__":
    main()
