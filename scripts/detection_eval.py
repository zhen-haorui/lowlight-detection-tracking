#!/usr/bin/env python3
"""Detection ablation on the ExDark stratified 400-image subset.

Three preprocessing variants, identical detector settings:
  raw      : original low-light image
  gamma04  : Gamma correction, I_out = I^0.4 (I in [0,1])
  zero_dce : Zero-DCE official pretrained model (weights_only=True)

Detector: YOLO11n COCO pretrained (Ultralytics assets v8.3.0), imgsz=640,
conf=0.001 (for AP), NMS IoU=0.7, classes restricted to the 12 COCO ids
that map to ExDark classes. Precision/Recall reported at conf=0.25,
IoU=0.5, micro-averaged over classes.

Metrics: canonical COCOeval bbox AP, plus self-implemented 101-point AP
as a comparison with earlier runs. Default: a 400-image test subset.
"""
import argparse
import csv
import hashlib
from datetime import datetime, timezone
from importlib.metadata import version
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from common import (EXDARK_TO_COCO, ROOT, YOLO11N_SHA256, gamma_correct,
                    load_zero_dce, verify_weights, zero_dce_enhance)

from coco_metrics import evaluate_coco, make_coco_inputs
from exdark_labels import EXDARK_NAMES, read_labels, validate_yaml
COCO_TO_EXDARK = {v: k for k, v in EXDARK_TO_COCO.items()}
VARIANTS = ["raw", "gamma04", "zero_dce"]
CONF_AP = 0.001
CONF_PR = 0.25
NMS_IOU = 0.7
IMGSZ = 640


def load_gt(test_dir: Path, files):
    """Return {file: [(exdark_name, xyxy_pixels), ...]}, image sizes."""
    gt, sizes = {}, {}
    for name in files:
        img = cv2.imread(str(test_dir / "images" / name))
        if img is None:
            raise ValueError(f"Cannot decode image {name}")
        h, w = img.shape[:2]
        sizes[name] = (w, h)
        boxes = []
        label = test_dir / "labels" / (Path(name).stem + ".txt")
        for cls, xc, yc, bw, bh in read_labels(label):
            boxes.append((EXDARK_NAMES[cls],
                          ((xc - bw / 2) * w, (yc - bh / 2) * h,
                           (xc + bw / 2) * w, (yc + bh / 2) * h)))
        gt[name] = boxes
    return gt, sizes


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def ap_for_class(preds, gt, cls, iou_thr):
    """preds: list of (file, conf, xyxy) for this class. 101-point AP."""
    n_gt = sum(1 for boxes in gt.values() for c, _ in boxes if c == cls)
    if n_gt == 0:
        return None
    matched = {f: [False] * len([1 for c, _ in boxes if c == cls])
               for f, boxes in gt.items()}
    gt_boxes = {f: [b for c, b in boxes if c == cls] for f, boxes in gt.items()}
    tp = np.zeros(len(preds))
    fp = np.zeros(len(preds))
    for i, (f, conf, box) in enumerate(sorted(preds, key=lambda x: -x[1])):
        best_iou, best_j = iou_thr, -1
        for j, gb in enumerate(gt_boxes[f]):
            if matched[f][j]:
                continue
            v = iou(box, gb)
            if v >= best_iou:
                best_iou, best_j = v, j
        if best_j >= 0:
            matched[f][best_j] = True
            tp[i] = 1
        else:
            fp[i] = 1
    tp_c = np.cumsum(tp)
    fp_c = np.cumsum(fp)
    recall = tp_c / n_gt
    precision = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    # 101-point interpolation
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        p = precision[recall >= r].max() if np.any(recall >= r) else 0.0
        ap += p / 101
    return ap


def pr_at_conf(preds_by_class, gt, conf_thr=CONF_PR, iou_thr=0.5):
    tp = fp = fn = 0
    for cls in EXDARK_NAMES:
        preds = [p for p in preds_by_class[cls] if p[1] >= conf_thr]
        gt_boxes = {f: [b for c, b in boxes if c == cls]
                    for f, boxes in gt.items()}
        matched = {f: [False] * len(v) for f, v in gt_boxes.items()}
        for f, conf, box in sorted(preds, key=lambda x: -x[1]):
            best_iou, best_j = iou_thr, -1
            for j, gb in enumerate(gt_boxes[f]):
                if matched[f][j]:
                    continue
                v = iou(box, gb)
                if v >= best_iou:
                    best_iou, best_j = v, j
            if best_j >= 0:
                matched[f][best_j] = True
                tp += 1
            else:
                fp += 1
        fn += sum(len(v) - sum(m) for v, m in
                  ((gt_boxes[f], matched[f]) for f in gt_boxes))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall, tp, fp, fn


def draw_boxes(img_bgr, boxes, color, label_prefix=""):
    out = img_bgr.copy()
    for cls, box in boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f"{label_prefix}{cls}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, help="new, non-existing directory for this run")
    ap.add_argument("--manifest", type=Path, default=ROOT / "results" / "subset_manifest.json")
    args = ap.parse_args()
    source_manifest = args.manifest
    manifest = json.loads(source_manifest.read_text())
    files = manifest["files"]
    if not files or len(files) != len(set(files)) or any(Path(name).name != name for name in files):
        ap.error("manifest must contain unique image basenames")
    test_dir = ROOT / "data" / "_hf_exdark" / "data" / "test"
    validate_yaml(test_dir.parent / "data.yaml")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or ROOT / "results" / "detection_runs" / stamp
    if output.exists():
        ap.error(f"output already exists: {output}; use a new directory")
    gt, sizes = load_gt(test_dir, files)
    counts = dict(Counter(c for boxes in gt.values() for c, _ in boxes))
    if ("instances_in_subset" in manifest and counts != manifest["instances_in_subset"]
            or "subset_size" in manifest and len(files) != manifest["subset_size"]
            or "total_instances" in manifest and sum(counts.values()) != manifest["total_instances"]):
        ap.error("manifest annotation count disagrees with the local files")
    print(f"subset: {len(files)} images, "
          f"{sum(len(v) for v in gt.values())} GT instances")

    detector_weights = ROOT / "weights" / "yolo11n.pt"
    dce_weights = ROOT / "weights" / "Epoch99.pth"
    detector_hash = verify_weights(detector_weights, YOLO11N_SHA256)
    output.mkdir(parents=True)
    (output / "subset_manifest.json").write_bytes(source_manifest.read_bytes())
    # GT annotation sanity-check figure (up to 3 samples)
    check = []
    for name in files[:: max(1, len(files) // 3)][:3]:
        img = cv2.imread(str(test_dir / "images" / name))
        check.append(draw_boxes(img, gt[name], (0, 255, 0), "GT:"))
    cv2.imwrite(str(output / "gt_check.png"),
                np.hstack([cv2.resize(c, (426, 426)) for c in check]))

    dce = load_zero_dce(dce_weights)
    model = YOLO(str(detector_weights))
    coco_ids = sorted(COCO_TO_EXDARK.keys())

    # warmup (not timed)
    warm = cv2.imread(str(test_dir / "images" / files[0]))
    for _ in range(3):
        model.predict(warm, imgsz=IMGSZ, conf=CONF_AP, iou=NMS_IOU,
                      classes=coco_ids, verbose=False)

    summary = {}
    n_samples = min(3, len(files))
    figure_samples = [files[i * len(files) // n_samples] for i in range(n_samples)]
    figure_panels = {f: {} for f in figure_samples}

    for variant in VARIANTS:
        preds_by_class = {c: [] for c in EXDARK_NAMES}
        pre_times, det_times = [], []
        for name in files:
            img_bgr = cv2.imread(str(test_dir / "images" / name))
            t0 = time.perf_counter()
            if variant == "raw":
                proc = img_bgr
            elif variant == "gamma04":
                rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                proc = cv2.cvtColor(gamma_correct(rgb, 0.4),
                                    cv2.COLOR_RGB2BGR)
            else:
                rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                proc = cv2.cvtColor(zero_dce_enhance(dce, rgb),
                                    cv2.COLOR_RGB2BGR)
            t1 = time.perf_counter()
            res = model.predict(proc, imgsz=IMGSZ, conf=CONF_AP, iou=NMS_IOU,
                                classes=coco_ids, max_det=300,
                                verbose=False)[0]
            t2 = time.perf_counter()
            pre_times.append(t1 - t0)
            det_times.append(t2 - t1)
            for box, conf, cls in zip(res.boxes.xyxy.tolist(),
                                      res.boxes.conf.tolist(),
                                      res.boxes.cls.tolist()):
                preds_by_class[COCO_TO_EXDARK[int(cls)]].append(
                    (name, float(conf), tuple(box)))
            if name in figure_panels:
                shown = [(COCO_TO_EXDARK[int(c)], tuple(b))
                         for b, cf, c in zip(res.boxes.xyxy.tolist(),
                                             res.boxes.conf.tolist(),
                                             res.boxes.cls.tolist())
                         if cf >= CONF_PR]
                panel = draw_boxes(proc, shown, (0, 0, 255))
                cv2.putText(panel, variant, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                figure_panels[name][variant] = cv2.resize(panel, (426, 426))

        per_class = {}
        for cls in EXDARK_NAMES:
            aps = [ap_for_class(preds_by_class[cls], gt, cls, t)
                   for t in np.arange(0.5, 0.96, 0.05)]
            per_class[cls] = {
                "ap50": aps[0],
                "ap50_95": float(np.mean(aps)) if aps[0] is not None else None,
                "gt_instances": sum(1 for boxes in gt.values()
                                    for c, _ in boxes if c == cls),
            }
        truth, predictions = make_coco_inputs(gt, sizes, preds_by_class, EXDARK_NAMES)
        if variant == "raw":
            (output / "coco_ground_truth.json").write_text(json.dumps(truth))
        (output / f"coco_predictions_{variant}.json").write_text(json.dumps(predictions))
        canonical = evaluate_coco(truth, predictions)
        precision, recall, tp, fp, fn = pr_at_conf(preds_by_class, gt)
        ap50 = [v["ap50"] for v in per_class.values() if v["ap50"] is not None]
        ap50_95 = [v["ap50_95"] for v in per_class.values() if v["ap50_95"] is not None]
        summary[variant] = {
            "map50": float(np.mean(ap50)) if ap50 else None,
            "map50_95": float(np.mean(ap50_95)) if ap50_95 else None,
            "precision_at_conf025_iou05": precision,
            "recall_at_conf025_iou05": recall,
            "tp": tp, "fp": fp, "fn": fn,
            "preprocess_ms_per_image": float(np.mean(pre_times) * 1000),
            "detect_ms_per_image": float(np.mean(det_times) * 1000),
            "total_ms_per_image": float((np.mean(pre_times)
                                         + np.mean(det_times)) * 1000),
            "fps_preprocess_and_predict": float(1.0 / (np.mean(pre_times)
                                           + np.mean(det_times))),
            "per_class": per_class,
            "cocoeval": canonical,
        }
        s = summary[variant]
        print(f"{variant}: COCOeval mAP50={canonical['map50']}, mAP50-95={canonical['map50_95']} "
              f"P={precision:.4f} R={recall:.4f} "
              f"pre={s['preprocess_ms_per_image']:.1f}ms "
              f"det={s['detect_ms_per_image']:.1f}ms")

    rows = []
    for f in figure_samples:
        rows.append(np.hstack([figure_panels[f][v] for v in VARIANTS]))
    cv2.imwrite(str(output / "detection_comparison.png"),
                np.vstack(rows))

    meta = {
        "schema": "detection-v2",
        "dataset": "ExDark mirror test subset, not full ExDark",
        "manifest_sha256": hashlib.sha256(source_manifest.read_bytes()).hexdigest(),
        "label_yaml_sha256": hashlib.sha256((test_dir.parent / "data.yaml").read_bytes()).hexdigest(),
        "image_count": len(files),
        "gt_instances": sum(map(len, gt.values())),
        "images_sha256": {n: hashlib.sha256((test_dir / "images" / n).read_bytes()).hexdigest()
                          for n in files},
        "labels_sha256": {n: hashlib.sha256((test_dir / "labels" / (Path(n).stem + ".txt")).read_bytes()).hexdigest()
                          for n in files},
        "detector_weights_sha256": detector_hash,
        "zero_dce_weights_sha256": hashlib.sha256(dce_weights.read_bytes()).hexdigest(),
        "detector": "YOLO11n COCO pretrained, Ultralytics assets v8.3.0",
        "imgsz": IMGSZ, "conf_for_ap": CONF_AP, "nms_iou": NMS_IOU,
        "precision_recall": f"conf={CONF_PR}, IoU=0.5, micro-average",
        "ap_method": "COCO-style 101-point interpolation, own implementation",
        "class_mapping_exdark_to_coco": EXDARK_TO_COCO,
        "versions": {pkg: version(pkg) for pkg in ("torch", "ultralytics", "pycocotools")},
        "timing": "batch 1, sequential preprocess+predict, excludes image decode",
        "canonical_ap_method": "pycocotools COCOeval bbox, maxDets=[1,10,100]",
        "variants": summary,
    }
    with open(output / "detection_summary.json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    with open(output / "detection_ablation.csv", "w",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "COCOeval_mAP50", "COCOeval_mAP50_95",
                    "custom_mAP50", "custom_mAP50_95", "Precision@0.25",
                    "Recall@0.25", "preprocess_ms", "detect_ms",
                    "preprocess_and_predict_ms", "preprocess_and_predict_fps"])
        for v in VARIANTS:
            s = summary[v]
            w.writerow([v, s["cocoeval"]["map50"], s["cocoeval"]["map50_95"],
                         s["map50"], s["map50_95"],
                        f"{s['precision_at_conf025_iou05']:.4f}",
                        f"{s['recall_at_conf025_iou05']:.4f}",
                        f"{s['preprocess_ms_per_image']:.1f}",
                        f"{s['detect_ms_per_image']:.1f}",
                        f"{s['total_ms_per_image']:.1f}",
                        f"{s['fps_preprocess_and_predict']:.2f}"])
    with open(output / "per_class_ap.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "gt_instances"] +
                   [f"{v}_custom_AP50" for v in VARIANTS] +
                   [f"{v}_custom_AP50_95" for v in VARIANTS])
        for cls in EXDARK_NAMES:
            w.writerow([cls, summary["raw"]["per_class"][cls]["gt_instances"]]
                       + [summary[v]["per_class"][cls]["ap50"]
                          for v in VARIANTS]
                       + [summary[v]["per_class"][cls]["ap50_95"]
                          for v in VARIANTS])
    print(output / "detection_summary.json")


if __name__ == "__main__":
    main()
