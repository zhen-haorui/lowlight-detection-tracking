#!/usr/bin/env python3
"""Fine-tune YOLO11n on the ExDark train split (GPU recommended).

NOT run in the delivered results: the evaluation environment has only a
4-core CPU and no GPU, so full fine-tuning was not feasible there and no
fine-tuning numbers are claimed. Run this on a GPU machine:

    pip install -r requirements.txt   # with a CUDA torch build
    cd scripts && python train_finetune.py --epochs 50 --batch 16

It downloads the ExDark train/valid splits from the same public mirror
used by prepare_data.py (dronefreak/ExDark on Hugging Face; unofficial
redistribution of the ExDark dataset, research/non-commercial use),
writes a data.yaml with the 12 ExDark classes, and fine-tunes from the
COCO-pretrained yolo11n.pt. Afterwards, re-run detection_eval.py logic
with the fine-tuned weights on the same 400-image subset for a fair
before/after comparison (note: fine-tuned model outputs ExDark class
ids directly, so the COCO mapping in detection_eval.py must be bypassed).
"""
import argparse
from pathlib import Path

from common import ROOT, YOLO11N_SHA256, verify_weights
from exdark_labels import EXDARK_NAMES, validate_yaml
from prepare_data import EXDARK_REPO, EXDARK_REVISION


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0", help="GPU id, or 'cpu'")
    ap.add_argument("--freeze", type=int, default=10,
                    help="freeze first N layers (backbone) for small data")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    dest = ROOT / "data" / "_hf_exdark"
    snapshot_download(EXDARK_REPO, repo_type="dataset", revision=EXDARK_REVISION,
                      local_dir=dest,
                      allow_patterns=["data/data.yaml", "data/train/**", "data/valid/**"])
    data_root = dest / "data"
    validate_yaml(data_root / "data.yaml")
    yaml_path = ROOT / "data" / "exdark_finetune.yaml"
    yaml_path.write_text(
        f"path: {data_root}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        f"nc: {len(EXDARK_NAMES)}\n"
        f"names: {list(EXDARK_NAMES)}\n")

    from ultralytics import YOLO
    weights = ROOT / "weights" / "yolo11n.pt"
    verify_weights(weights, YOLO11N_SHA256)
    model = YOLO(str(weights))
    model.train(data=str(yaml_path), epochs=args.epochs, batch=args.batch,
                imgsz=args.imgsz, device=args.device, freeze=args.freeze,
                project=str(ROOT / "runs"), name="exdark_finetune",
                seed=42, patience=15)
    print("best weights:",
          ROOT / "runs" / "exdark_finetune" / "weights" / "best.pt")


if __name__ == "__main__":
    main()
