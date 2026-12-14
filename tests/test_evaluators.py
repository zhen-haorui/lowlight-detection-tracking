import csv
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import verify_weights
from coco_metrics import evaluate_coco, make_coco_inputs
from exdark_labels import EXDARK_NAMES, read_labels, validate_yaml
from tracking_eval import clip_gt, evaluate_trackeval, track_frames


class EvaluatorTests(unittest.TestCase):
    def test_coco_perfect_and_empty(self):
        gt = {"tiny.jpg": [("People", (1, 2, 11, 22))]}
        sizes = {"tiny.jpg": (64, 64)}
        preds = {"People": [("tiny.jpg", 0.9, (1, 2, 11, 22))]}
        truth, predictions = make_coco_inputs(gt, sizes, preds, EXDARK_NAMES)
        self.assertAlmostEqual(evaluate_coco(truth, predictions)["map50_95"], 1)
        self.assertAlmostEqual(evaluate_coco(truth, [])["map50_95"], 0)

    def test_weight_integrity_guard(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "weights.pt"
            expected = sha256(b"known").hexdigest()
            with self.assertRaises(FileNotFoundError):
                verify_weights(p, expected)
            p.write_bytes(b"known")
            self.assertEqual(verify_weights(p, expected), expected)
            p.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify_weights(p, expected)

    def test_label_schema_and_missing_file(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "labels.txt"
            with self.assertRaises(FileNotFoundError):
                read_labels(p)
            p.write_text("0 0.5 0.3 0.2 0.6\n")
            self.assertEqual(read_labels(p), [(0, 0.5, 0.3, 0.2, 0.6)])
            p.write_text("0 0.5 nan 0.2 0.6\n")
            with self.assertRaises(ValueError):
                read_labels(p)
            p.write_text("names: [People, Bicycle]\n")
            with self.assertRaises(ValueError):
                validate_yaml(p)

    def test_mot_persistent_call_and_official_distractor_filter(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            gt = out / "gt" / "sample" / "gt" / "gt.txt"
            gt.parent.mkdir(parents=True)
            raw = out / "source.txt"
            raw.write_text("1,1,11,21,20,30,1,1,1\n1,2,51,61,20,30,1,8,1\n"
                           "2,1,11,21,20,30,1,1,1\n3,1,11,21,20,30,1,1,1\n")
            clip_gt(raw, gt, 2)
            self.assertEqual(len(gt.read_text().splitlines()), 3)
            dest = out / "trackers" / "bright" / "data" / "sample.txt"
            dest.parent.mkdir(parents=True)
            class Model:
                def __init__(self):
                    self.calls = []

                def track(self, frame, **kwargs):
                    self.calls.append((frame, kwargs))
                    return [SimpleNamespace(boxes=SimpleNamespace(
                        xyxy=np.array([[10, 20, 30, 50], [50, 60, 70, 90]] if frame == "a"
                                      else [[10, 20, 30, 50]]),
                        id=np.array([1, 2] if frame == "a" else [1]),
                        conf=np.array([0.8, 0.7] if frame == "a" else [0.8])))]
            model = Model()
            track_frames(model, iter([(1, "a"), (2, "b")]), dest)
            self.assertEqual([f for f, _ in model.calls], ["a", "b"])
            self.assertTrue(all(args["persist"] for _, args in model.calls))
            with dest.open(newline="") as f:
                rows = list(csv.reader(f))
            self.assertEqual([row[:2] for row in rows], [["1", "1"], ["1", "2"], ["2", "1"]])
            metrics = evaluate_trackeval(out, "sample", ["bright"], 2)["bright"]
            self.assertEqual(metrics["id_switches"], 0)
            self.assertEqual(metrics["fp"], 0)  # The distractor match is removed.
            self.assertEqual(metrics["mota"], 1)
            self.assertEqual(metrics["idf1"], 1)
