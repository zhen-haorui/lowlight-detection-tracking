"""Canonical COCO bbox evaluation using ExDark's twelve category IDs."""
from contextlib import redirect_stdout
from io import StringIO

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def _xywh(box):
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def make_coco_inputs(gt, sizes, preds_by_class, class_names):
    ids = {name: idx for idx, name in enumerate(gt, 1)}
    categories = {name: idx for idx, name in enumerate(class_names, 1)}
    images = [{"id": ids[name], "file_name": name, "width": sizes[name][0],
               "height": sizes[name][1]} for name in gt]
    annotations = []
    for name, boxes in gt.items():
        for cls, box in boxes:
            bbox = _xywh(box)
            annotations.append({"id": len(annotations) + 1, "image_id": ids[name],
                                "category_id": categories[cls], "bbox": bbox,
                                "area": bbox[2] * bbox[3], "iscrowd": 0})
    truth = {"info": {}, "images": images, "annotations": annotations,
             "categories": [{"id": i, "name": cls} for cls, i in categories.items()]}
    predictions = [{"image_id": ids[name], "category_id": categories[cls],
                    "bbox": _xywh(box), "score": float(score)}
                   for cls, rows in preds_by_class.items() for name, score, box in rows]
    return truth, predictions


def evaluate_coco(truth, predictions):
    with redirect_stdout(StringIO()):
        gt = COCO()
        gt.dataset = truth
        gt.createIndex()
        if predictions:
            dt = gt.loadRes(predictions)
        else:
            dt = COCO()
            dt.dataset = {**truth, "annotations": []}
            dt.createIndex()
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    def metric(v):
        return float(v) if v >= 0 else None

    return {"map50_95": metric(evaluator.stats[0]), "map50": metric(evaluator.stats[1]),
            "ap_small": metric(evaluator.stats[3]), "ap_medium": metric(evaluator.stats[4]),
            "ap_large": metric(evaluator.stats[5]), "max_dets": evaluator.params.maxDets}
