#!/usr/bin/env python3
"""Download ExDark test split + MOT17-02 frames, build stratified subset.

Sources (public, recorded in README):
- ExDark YOLO-format mirror: https://huggingface.co/datasets/dronefreak/ExDark
  (unofficial two-hop redistribution: official ExDark -> Roboflow export ->
  this mirror; images pre-resized to 640x640; original authors request
  non-commercial use)
- MOT17 mirror: https://huggingface.co/datasets/Hercules17/MOT17
  (convenience mirror of MOTChallenge MOT17; follow original terms)
- YOLO11n COCO pretrained weights: Ultralytics assets release (AGPL-3.0)
"""
import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

from common import ROOT, download

EXDARK_REPO = "dronefreak/ExDark"
MOT_REPO = "Hercules17/MOT17"
YOLO_WEIGHTS_URL = ("https://github.com/ultralytics/assets/releases/"
                    "download/v8.3.0/yolo11n.pt")
EXDARK_NAMES = ['Bicycle', 'Boat', 'Bottle', 'Bus', 'Car', 'Cat', 'Chair',
                'Cup', 'Dog', 'Motorbike', 'People', 'Table']


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_exdark_test():
    from huggingface_hub import snapshot_download
    dest = ROOT / "data" / "_hf_exdark"
    snapshot_download(EXDARK_REPO, repo_type="dataset", local_dir=dest,
                      allow_patterns=["data/data.yaml", "data/test/**"])
    return dest / "data" / "test"


def download_mot17(n_frames: int):
    from huggingface_hub import snapshot_download
    dest = ROOT / "data" / "_hf_mot17"
    patterns = [f"train/MOT17-02-FRCNN/img1/{i:06d}.jpg"
                for i in range(1, n_frames + 1)]
    patterns += ["train/MOT17-02-FRCNN/gt/gt.txt",
                 "train/MOT17-02-FRCNN/seqinfo.ini"]
    snapshot_download(MOT_REPO, repo_type="dataset", local_dir=dest,
                      allow_patterns=patterns)
    return dest / "train" / "MOT17-02-FRCNN"


def read_labels(label_path: Path):
    rows = []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            p = line.split()
            if len(p) == 5:
                rows.append((int(p[0]), *map(float, p[1:])))
    return rows


def stratified_subset(test_dir: Path, n: int, seed: int):
    images = sorted(p for p in (test_dir / "images").glob("*")
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    groups = collections.defaultdict(list)
    label_cache = {}
    for img in images:
        labels = read_labels(test_dir / "labels" / (img.stem + ".txt"))
        label_cache[img.name] = labels
        if labels:
            dominant = collections.Counter(r[0] for r in labels).most_common(1)[0][0]
        else:
            dominant = -1
        groups[dominant].append(img.name)
    rng = random.Random(seed)
    for v in groups.values():
        rng.shuffle(v)
    # proportional allocation with largest-remainder rounding
    total = len(images)
    alloc, remainders = {}, []
    for cls, names in groups.items():
        exact = n * len(names) / total
        alloc[cls] = int(exact)
        remainders.append((exact - int(exact), cls))
    for _, cls in sorted(remainders, reverse=True)[: n - sum(alloc.values())]:
        alloc[cls] += 1
    selected = []
    for cls, k in alloc.items():
        selected += groups[cls][:k]
    selected.sort()
    instances = collections.Counter()
    for name in selected:
        for r in label_cache[name]:
            instances[EXDARK_NAMES[r[0]]] += 1
    manifest = {
        "source": f"https://huggingface.co/datasets/{EXDARK_REPO}",
        "split": "test (734 images in mirror)",
        "subset_size": len(selected),
        "sampling": ("stratified by dominant GT class, proportional allocation, "
                     f"seed={seed}"),
        "class_names_exdark_order": EXDARK_NAMES,
        "instances_in_subset": dict(sorted(instances.items())),
        "total_instances": int(sum(instances.values())),
        "files": selected,
    }
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset-size", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mot-frames", type=int, default=150)
    args = ap.parse_args()

    test_dir = download_exdark_test()
    n_test = len(list((test_dir / "images").glob("*")))
    print(f"ExDark test images: {n_test}")

    manifest = stratified_subset(test_dir, args.subset_size, args.seed)
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "subset_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print("subset instances:", manifest["instances_in_subset"],
          "total", manifest["total_instances"])

    seq_dir = download_mot17(args.mot_frames)
    n_frames = len(list((seq_dir / "img1").glob("*.jpg")))
    print(f"MOT17-02 frames downloaded: {n_frames}")
    print((seq_dir / "seqinfo.ini").read_text())

    weights = ROOT / "weights" / "yolo11n.pt"
    download(YOLO_WEIGHTS_URL, weights)
    print(f"yolo11n.pt {weights.stat().st_size} bytes sha256 {sha256(weights)}")


if __name__ == "__main__":
    main()
