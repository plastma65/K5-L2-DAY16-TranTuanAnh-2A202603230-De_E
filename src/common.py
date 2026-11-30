"""Hằng số và hàm dùng chung cho đề E (chuyển nhãn COCO -> guideline v1)."""
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")  # in tiếng Việt trên console Windows

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
IMG_DIR = DATA / "images"
ANN_FILE = DATA / "annotations" / "instances_val2017.json"
WORK = ROOT / "work"
EVID = ROOT / "evidence"
MANIFEST = ROOT / "data_manifest.csv"
SUBSET = WORK / "source_subset.json"
INTEGRITY = WORK / "integrity.json"
TODO = WORK / "edge_cases_todo.csv"

SEED = 16
TOL_PX = 2
MIN_SIDE_PX = 10
SOURCE_CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
STATUSES = {"converted", "blocked", "review"}

ANN_FIELDS = ["annotation_id", "sample_id", "method", "source_class", "status",
              "target_class", "ignore", "width", "height", "x1", "y1", "x2", "y2",
              "reason", "case_tag"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def sample_id(image_id: int) -> str:
    return f"coco-{image_id}"


def ann_id(coco_ann_id) -> str:
    return f"ann-{coco_ann_id}"


def xywh_to_xyxy(b):
    x, y, w, h = b
    return [x, y, x + w, y + h]


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b):
    return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def touches_border(b, W, H, margin=1):
    return b[0] <= margin or b[1] <= margin or b[2] >= W - margin or b[3] >= H - margin


def rides(person, vehicle) -> float:
    """Điểm 'người ngồi trên xe' (0 nếu không đạt): chân người nằm trong box xe
    (nới 10% chiều cao xe) và phần giao chiếm >= 20% diện tích người."""
    ap = area(person)
    if ap <= 0:
        return 0.0
    cx = (person[0] + person[2]) / 2
    foot = person[3]
    vh = vehicle[3] - vehicle[1]
    if not (vehicle[0] <= cx <= vehicle[2]):
        return 0.0
    if not (vehicle[1] <= foot <= vehicle[3] + 0.1 * vh):
        return 0.0
    r = inter(person, vehicle) / ap
    return r if r >= 0.2 else 0.0
