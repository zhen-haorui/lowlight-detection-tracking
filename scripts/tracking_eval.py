#!/usr/bin/env python3
"""Run independent, continuous ByteTrack ablations and evaluate with TrackEval."""
import argparse
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
SEQ = "MOT17-02-FRCNN"
VARIANTS = ("bright", "dark_raw", "gamma04", "zero_dce")
DARK_GAMMA = 2.0
IMGSZ = 960
CONF = 0.1
NMS_IOU = 0.7
CONFIG = Path(__file__).with_name("bytetrack_lowlight.yaml")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clip_gt(source, dest, n_frames):
    with source.open(newline="") as f, dest.open("w", newline="") as output:
        writer = csv.writer(output)
        for row in csv.reader(f):
            if row and 1 <= int(row[0]) <= n_frames:
                writer.writerow(row)  # Keep the full MOT17 schema and distractors.


def evaluate_trackeval(output, seq, variants, n_frames):
    import trackeval

    dataset = trackeval.datasets.MotChallenge2DBox({
        "GT_FOLDER": str(output / "gt"), "TRACKERS_FOLDER": str(output / "trackers"),
        "SKIP_SPLIT_FOL": True, "SEQ_INFO": {seq: n_frames},
        "TRACKERS_TO_EVAL": variants, "DO_PREPROC": True, "PRINT_CONFIG": False,
    })
    metrics = (
        trackeval.metrics.CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
        trackeval.metrics.Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
        trackeval.metrics.HOTA(),
    )
    out = {}
    for variant in variants:
        data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(variant, seq), "pedestrian")
        clear, identity, hota = (m.eval_sequence(data) for m in metrics)
        out[variant] = {
            "mota": float(clear["MOTA"]), "idf1": float(identity["IDF1"]),
            "hota": float(hota["HOTA"].mean()), "id_switches": int(clear["IDSW"]),
            "fn": int(clear["CLR_FN"]), "fp": int(clear["CLR_FP"]),
            "gt_boxes": int(data["num_gt_dets"]), "pred_boxes": int(data["num_tracker_dets"]),
        }
    return out


def track_frames(model, frames, dest, observer=None):
    """Pair outputs with explicit MOT frame numbers without re-encoding frames."""
    track_ms = 0.0
    with dest.open("w", newline="") as f:
        writer = csv.writer(f)
        for frame, img in frames:
            start = time.perf_counter()
            results = model.track(img, tracker=str(CONFIG), persist=True, classes=[0],
                                  conf=CONF, iou=NMS_IOU, imgsz=IMGSZ, verbose=False)
            track_ms += (time.perf_counter() - start) * 1000
            if observer is not None:
                observer(frame, results[0])
            boxes = results[0].boxes
            if boxes is None or boxes.id is None:
                continue
            for xyxy, tid, conf in zip(boxes.xyxy.tolist(), boxes.id.tolist(), boxes.conf.tolist()):
                x1, y1, x2, y2 = xyxy
                # MOT files use one-based positions; YOLO result coordinates are zero-based.
                writer.writerow([frame, int(tid), x1 + 1, y1 + 1, x2 - x1, y2 - y1,
                                 float(conf), -1, -1, -1])
    return track_ms


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="+", choices=VARIANTS)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--seq-dir", type=Path,
                    default=ROOT / "data" / "_hf_mot17" / "train" / SEQ)
    ap.add_argument("--output", type=Path, help="new, non-existing directory for this run")
    args = ap.parse_args(argv)
    if args.frames < 1:
        ap.error("--frames must be positive")
    variants = list(dict.fromkeys(args.only or VARIANTS))
    seq_dir = args.seq_dir
    source_gt = seq_dir / "gt" / "gt.txt"
    frame_paths = [seq_dir / "img1" / f"{i:06d}.jpg" for i in range(1, args.frames + 1)]
    missing = [p for p in [source_gt, *frame_paths] if not p.is_file()]
    if missing:
        ap.error(f"missing required input {missing[0]} ({len(missing)} files missing)")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or ROOT / "results" / "tracking_runs" / stamp
    if output.exists():
        ap.error(f"output already exists: {output}; use a new directory")

    import cv2
    import numpy as np
    from ultralytics import YOLO
    import trackeval  # Fail before inference if the evaluation dependency is missing.
    from common import (YOLO11N_SHA256, gamma_correct, load_zero_dce,
                        verify_weights, zero_dce_enhance)

    weights = ROOT / "weights" / "yolo11n.pt"
    dce_path = ROOT / "weights" / "Epoch99.pth"
    detector_hash = verify_weights(weights, YOLO11N_SHA256)
    output.mkdir(parents=True)
    seq = seq_dir.name
    clipped = output / "gt" / seq / "gt" / "gt.txt"
    clipped.parent.mkdir(parents=True)
    clip_gt(source_gt, clipped, args.frames)
    dce = load_zero_dce(dce_path) if "zero_dce" in variants else None
    timing = {}
    keyframes = sorted({1 + (args.frames - 1) * k // 4 for k in (1, 2, 3)})
    panels = {frame: [] for frame in keyframes}
    for variant in variants:
        dest = output / "trackers" / variant / "data" / (seq + ".txt")
        dest.parent.mkdir(parents=True)
        preprocess_times = []

        def frames():
            for frame, path in enumerate(frame_paths, 1):
                img = cv2.imread(str(path))
                if img is None:
                    raise ValueError(f"Cannot decode frame {path}")
                start = time.perf_counter()
                if variant != "bright":
                    img = np.round(255 * (img.astype(np.float64) / 255) ** DARK_GAMMA).astype(np.uint8)
                    if variant != "dark_raw":
                        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        rgb = gamma_correct(rgb, 0.4) if variant == "gamma04" else zero_dce_enhance(dce, rgb)
                        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                preprocess_times.append((time.perf_counter() - start) * 1000)
                yield frame, img

        def keyframe_panel(frame, result):
            if frame not in panels:
                return
            panel = result.plot(labels=True, conf=False)
            cv2.putText(panel, f"{variant} / {frame}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1.5, (0, 255, 255), 3)
            panels[frame].append(cv2.resize(panel, (640, 360)))

        # The same model persists across frames; a new instance isolates each ablation.
        track_ms = track_frames(YOLO(str(weights)), frames(), dest, keyframe_panel)
        timing[variant] = {
            "preprocess_ms_per_frame": sum(preprocess_times) / args.frames,
            "track_ms_per_frame_including_warmup": track_ms / args.frames,
        }

    metrics = evaluate_trackeval(output, seq, variants, args.frames)
    cv2.imwrite(str(output / "tracking_keyframes.png"),
                np.vstack([np.hstack(panels[frame]) for frame in keyframes]))
    for v in variants:
        metrics[v].update(timing[v])
    hashes = {p.name: sha256(p) for p in frame_paths}
    summary = {
        "schema": "tracking-v2", "sequence": seq, "frame_count": args.frames,
        "frames_sha256": hashes, "clipped_gt_sha256": sha256(clipped),
        "detector_weights_sha256": detector_hash,
        "zero_dce_weights_sha256": sha256(dce_path) if dce is not None else None,
        "bytetrack_config_sha256": sha256(CONFIG), "persist": True,
        "synthetic_dark_gamma": DARK_GAMMA, "correction_gamma": 0.4,
        "imgsz": IMGSZ, "detector_conf": CONF, "nms_iou": NMS_IOU,
        "evaluator": "TrackEval MOT17 pedestrian, with distractor preprocessing",
        "versions": {pkg: version(pkg) for pkg in ("ultralytics", "trackeval", "torch")},
        "variants": metrics,
    }
    (output / "bytetrack_config.yaml").write_bytes(CONFIG.read_bytes())
    (output / "tracking_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (output / "tracking_ablation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, ["variant", *next(iter(metrics.values()))])
        writer.writeheader()
        writer.writerows({"variant": v, **metrics[v]} for v in variants)
    print(output / "tracking_summary.json")


if __name__ == "__main__":
    main()
