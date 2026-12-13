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

Metrics: COCO-style AP with 101-point interpolation, implemented here
(per-class greedy matching by descending confidence at each IoU threshold).
This is a 400-image subset of the ExDark test split, NOT the full dataset.
"""
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from common import EXDARK_TO_COCO, ROOT, gamma_correct, load_zero_dce, zero_dce_enhance

EXDARK_NAMES = ['Bicycle', 'Boat', 'Bottle', 'Bus', 'Car', 'Cat', 'Chair',
                'Cup', 'Dog', 'Motorbike', 'People', 'Table']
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
        h, w = img.shape[:2]
        sizes[name] = (w, h)
        boxes = []
        label = test_dir / "labels" / (Path(name).stem + ".txt")
        if label.exists():
            for line in label.read_text().splitlines():
                p = line.split()
                if len(p) != 5:
                    continue
                cls, xc, yc, bw, bh = int(p[0]), *map(float, p[1:])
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
    manifest = json.loads((ROOT / "results" / "subset_manifest.json").read_text())
    files = manifest["files"]
    test_dir = ROOT / "data" / "_hf_exdark" / "data" / "test"
    gt, sizes = load_gt(test_dir, files)
    print(f"subset: {len(files)} images, "
          f"{sum(len(v) for v in gt.values())} GT instances")

    # GT annotation sanity-check figure (3 samples)
    check = []
    for name in files[:: max(1, len(files) // 3)][:3]:
        img = cv2.imread(str(test_dir / "images" / name))
        check.append(draw_boxes(img, gt[name], (0, 255, 0), "GT:"))
    cv2.imwrite(str(ROOT / "results" / "gt_check.png"),
                np.hstack([cv2.resize(c, (426, 426)) for c in check]))

    dce = load_zero_dce(ROOT / "weights" / "Epoch99.pth")
    model = YOLO(str(ROOT / "weights" / "yolo11n.pt"))
    coco_ids = sorted(COCO_TO_EXDARK.keys())

    # warmup (not timed)
    warm = cv2.imread(str(test_dir / "images" / files[0]))
    for _ in range(3):
        model.predict(warm, imgsz=IMGSZ, conf=CONF_AP, iou=NMS_IOU,
                      classes=coco_ids, verbose=False)

    summary = {}
    figure_samples = [files[i] for i in (0, 130, 260)]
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
                "ap50_95": float(np.mean(aps)),
                "gt_instances": sum(1 for boxes in gt.values()
                                    for c, _ in boxes if c == cls),
            }
        precision, recall, tp, fp, fn = pr_at_conf(preds_by_class, gt)
        summary[variant] = {
            "map50": float(np.mean([v["ap50"] for v in per_class.values()])),
            "map50_95": float(np.mean([v["ap50_95"]
                                       for v in per_class.values()])),
            "precision_at_conf025_iou05": precision,
            "recall_at_conf025_iou05": recall,
            "tp": tp, "fp": fp, "fn": fn,
            "preprocess_ms_per_image": float(np.mean(pre_times) * 1000),
            "detect_ms_per_image": float(np.mean(det_times) * 1000),
            "total_ms_per_image": float((np.mean(pre_times)
                                         + np.mean(det_times)) * 1000),
            "fps_end_to_end": float(1.0 / (np.mean(pre_times)
                                           + np.mean(det_times))),
            "per_class": per_class,
        }
        s = summary[variant]
        print(f"{variant}: mAP50={s['map50']:.4f} mAP50-95={s['map50_95']:.4f} "
              f"P={precision:.4f} R={recall:.4f} "
              f"pre={s['preprocess_ms_per_image']:.1f}ms "
              f"det={s['detect_ms_per_image']:.1f}ms")

    rows = []
    for f in figure_samples:
        rows.append(np.hstack([figure_panels[f][v] for v in VARIANTS]))
    cv2.imwrite(str(ROOT / "results" / "detection_comparison.png"),
                np.vstack(rows))

    meta = {
        "dataset": "ExDark test split stratified subset (400 images, "
                   "1318 instances, seed=42) - subset, not full ExDark",
        "detector": "YOLO11n COCO pretrained, Ultralytics assets v8.3.0",
        "imgsz": IMGSZ, "conf_for_ap": CONF_AP, "nms_iou": NMS_IOU,
        "precision_recall": f"conf={CONF_PR}, IoU=0.5, micro-average",
        "ap_method": "COCO-style 101-point interpolation, own implementation",
        "class_mapping_exdark_to_coco": EXDARK_TO_COCO,
        "environment": "4-core CPU, no GPU, torch 2.15.0+cpu, "
                       "ultralytics 8.4.236, batch=1 sequential timing",
        "variants": summary,
    }
    with open(ROOT / "results" / "detection_summary.json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    with open(ROOT / "results" / "detection_ablation.csv", "w",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "mAP@0.5", "mAP@0.5:0.95", "Precision@0.25",
                    "Recall@0.25", "preprocess_ms", "detect_ms",
                    "total_ms", "FPS"])
        for v in VARIANTS:
            s = summary[v]
            w.writerow([v, f"{s['map50']:.4f}", f"{s['map50_95']:.4f}",
                        f"{s['precision_at_conf025_iou05']:.4f}",
                        f"{s['recall_at_conf025_iou05']:.4f}",
                        f"{s['preprocess_ms_per_image']:.1f}",
                        f"{s['detect_ms_per_image']:.1f}",
                        f"{s['total_ms_per_image']:.1f}",
                        f"{s['fps_end_to_end']:.2f}"])
    with open(ROOT / "results" / "per_class_ap.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "gt_instances"] +
                   [f"{v}_AP50" for v in VARIANTS] +
                   [f"{v}_AP50_95" for v in VARIANTS])
        for cls in EXDARK_NAMES:
            w.writerow([cls, summary["raw"]["per_class"][cls]["gt_instances"]]
                       + [f"{summary[v]['per_class'][cls]['ap50']:.4f}"
                          for v in VARIANTS]
                       + [f"{summary[v]['per_class'][cls]['ap50_95']:.4f}"
                          for v in VARIANTS])
    print("written results/detection_summary.json, detection_ablation.csv, "
          "per_class_ap.csv, detection_comparison.png, gt_check.png")


if __name__ == "__main__":
    main()
