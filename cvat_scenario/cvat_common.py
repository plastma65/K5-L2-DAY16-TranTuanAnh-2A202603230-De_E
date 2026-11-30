"""Dùng chung cho kịch bản nhập liệu CVAT (3 bộ dữ liệu, 9 file).

Quy ước:
- 2D: box xyxy pixel, task CVAT kiểu rectangle.
- 3D (VinFast, "VF"): cuboid trong hệ LiDAR, z hướng lên, (x, y, z) là tâm hộp,
  length dọc hướng yaw, yaw (rad) quay quanh trục z. Đây là quy ước đích.
- 3D nguồn ngoài dạng KITTI: hệ camera (cam01), vị trí là tâm đáy hộp,
  kích thước theo thứ tự h w l, rotation_y quay quanh trục y của camera.
"""
import getpass
import json
import math
import os
import struct
import sys
from array import array
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PACK = HERE / "pack"                     # gói nhập liệu (chứa ảnh/point cloud) — KHÔNG commit
MANIFEST = HERE / "ingest_manifest.csv"  # danh sách 9 file + checksum (commit được)
FINGERPRINT = PACK / "fingerprint.json"  # nội dung kỳ vọng từng file (ở máy)
SCENARIO = HERE / "scenario.json"
EVID = ROOT / "evidence"

LABELS_2D = ["person", "cyclist", "car", "ignore"]
LABELS_3D = ["Car", "Truck", "Bus", "Cyclist", "Pedestrian"]
COCO80 = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
          "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
          "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
          "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
          "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
          "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
          "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
          "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
          "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
          "hair drier", "toothbrush"]
YOLO_TO_PROJECT = {"person": "person", "bicycle": "cyclist", "car": "car"}


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def save_json(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def connect(host, user):
    from cvat_sdk import make_client
    pw = os.environ.get("CVAT_PASSWORD") or getpass.getpass(f"Mật khẩu CVAT cho {user}: ")
    return make_client(host, credentials=(user, pw))


# ------------------------------------------------------------- hình học 3D

def mat_vec(m, v):
    return [sum(m[i][j] * v[j] for j in range(3)) for i in range(3)]


def rigid_parts(T):
    R = [row[:3] for row in T[:3]]
    t = [T[i][3] for i in range(3)]
    return R, t


def invert_rigid(T):
    R, t = rigid_parts(T)
    Rt = [[R[j][i] for j in range(3)] for i in range(3)]
    ti = [-v for v in mat_vec(Rt, t)]
    return Rt, ti


def wrap(a):
    return a % (2 * math.pi)


def yaw_delta(a, b):
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


def vf_to_kitti(box, cam_to_velo):
    """Cuboid VF (LiDAR) -> nhãn KITTI (camera cam01)."""
    Ri, ti = invert_rigid(cam_to_velo)
    bottom = [box["x"], box["y"], box["z"] - box["height"] / 2]
    pc = [a + b for a, b in zip(mat_vec(Ri, bottom), ti)]
    dc = mat_vec(Ri, [math.cos(box["yaw"]), math.sin(box["yaw"]), 0.0])
    ry = math.atan2(-dc[2], dc[0])
    return {"label": box["label"], "h": box["height"], "w": box["width"], "l": box["length"],
            "x": pc[0], "y": pc[1], "z": pc[2], "ry": ry}


def kitti_to_vf(k, cam_to_velo):
    """Nhãn KITTI (camera) -> cuboid VF (LiDAR). Đây là bước đổi quy ước ĐÚNG."""
    R, t = rigid_parts(cam_to_velo)
    pv = [a + b for a, b in zip(mat_vec(R, [k["x"], k["y"], k["z"]]), t)]
    dv = mat_vec(R, [math.cos(k["ry"]), 0.0, -math.sin(k["ry"])])
    return {"label": k["label"], "x": pv[0], "y": pv[1], "z": pv[2] + k["h"] / 2,
            "length": k["l"], "width": k["w"], "height": k["h"],
            "yaw": wrap(math.atan2(dv[1], dv[0]))}


def kitti_line(k):
    return (f"{k['label']} 0.00 0 0.00 0 0 0 0 {k['h']:.4f} {k['w']:.4f} {k['l']:.4f} "
            f"{k['x']:.4f} {k['y']:.4f} {k['z']:.4f} {k['ry']:.4f}")


def parse_kitti_line(line):
    p = line.split()
    return {"label": p[0], "h": float(p[8]), "w": float(p[9]), "l": float(p[10]),
            "x": float(p[11]), "y": float(p[12]), "z": float(p[13]), "ry": float(p[14])}


def cuboid_points(b):
    """Cuboid VF -> 16 số CVAT [x,y,z, rx,ry,rz, sx,sy,sz, 0*7]."""
    return [b["x"], b["y"], b["z"], 0.0, 0.0, b["yaw"], b["length"], b["width"], b["height"]] + [0.0] * 7


def cuboid_from_points(p, label):
    return {"label": label, "x": p[0], "y": p[1], "z": p[2], "length": abs(p[6]),
            "width": abs(p[7]), "height": abs(p[8]), "yaw": wrap(p[5])}


# ------------------------------------------------- point cloud (theo Day13/14)

def bin_to_pcd(path):
    """VF .bin (float32 x y z intensity) -> PCD nhị phân x y z rgb (xám theo intensity)."""
    vals = array("f")
    vals.frombytes(Path(path).read_bytes())
    n = len(vals) // 4
    head = ("# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z rgb\n"
            "SIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\n"
            f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n").encode("ascii")
    body = bytearray(n * 16)
    for i in range(n):
        x, y, z, it = vals[4 * i:4 * i + 4]
        g = 40 if it <= 0 else int(40 + 215 * min(1.0, math.log1p(it) / math.log1p(50.0)))
        struct.pack_into("<fffI", body, 16 * i, x, y, z, (g << 16) | (g << 8) | g)
    return head + bytes(body)


def yolo_objects(text, W, H, names):
    """Đọc YOLO txt với danh sách tên lớp `names`; giữ person/car, đổi về box xyxy pixel."""
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        c, cx, cy, w, h = line.split()
        name = names[int(c)]
        if name not in ("person", "car"):
            continue
        cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
        out.append({"label": YOLO_TO_PROJECT[name],
                    "box": [round(cx - w / 2, 2), round(cy - h / 2, 2), round(cx + w / 2, 2), round(cy + h / 2, 2)]})
    return out


def iou2d(a, b):
    # box suy biến (diện tích 0) không có IoU; coi là khớp nếu trùng tọa độ (sai số 0.5 px)
    if (a[2] - a[0]) * (a[3] - a[1]) <= 0 or (b[2] - b[0]) * (b[3] - b[1]) <= 0:
        return 1.0 if max(abs(x - y) for x, y in zip(a, b)) <= 0.5 else 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0
