"""Validate the mirror's actual label schema and YOLO annotations."""
import math
from pathlib import Path

EXDARK_NAMES = ("Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat", "Chair",
                "Cup", "Dog", "Motorbike", "People", "Table")


def validate_yaml(path):
    import yaml

    names = yaml.safe_load(Path(path).read_text())["names"]
    if isinstance(names, dict):
        names = [names[i] if i in names else names[str(i)] for i in range(len(names))]
    if tuple(names) != EXDARK_NAMES:
        raise ValueError(f"Unexpected label order in {path}: {names}")


def read_labels(path):
    rows = []
    # Missing labels are errors; explicitly empty files represent no objects.
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            cls, xc, yc, w, h = line.split()
            cls = int(cls)
            xc, yc, w, h = map(float, (xc, yc, w, h))
        except ValueError as exc:
            raise ValueError(f"Malformed YOLO label at {path}:{line_no}") from exc
        if (not 0 <= cls < len(EXDARK_NAMES)
                or not all(math.isfinite(x) and 0 <= x <= 1 for x in (xc, yc, w, h))
                or w <= 0 or h <= 0):
            raise ValueError(f"Invalid class or normalized dimensions at {path}:{line_no}")
        rows.append((cls, xc, yc, w, h))
    return rows
