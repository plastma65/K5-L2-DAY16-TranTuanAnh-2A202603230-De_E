"""Giả lập người vận hành nhập 9 file lên CVAT local, có cài các lỗi người trong scenario.json.

Mỗi lỗi được ghi rõ trong scenario.json (kịch bản), nên chạy lại cho cùng kết quả.
  python cvat_scenario/operator_sim.py --host http://localhost:8080 --user <tên>            # nhập có lỗi
  python cvat_scenario/operator_sim.py --host ... --user ... --clean                        # nhập đúng hết (đối chứng)
  python cvat_scenario/operator_sim.py --host ... --user ... --remove-existing              # xóa task cùng tiền tố trước khi nhập
"""
import argparse
import csv
import json
from pathlib import Path

from cvat_common import (COCO80, LABELS_2D, LABELS_3D, MANIFEST, PACK, SCENARIO, connect,
                         cuboid_points, kitti_to_vf, load_json, parse_kitti_line, yolo_objects)


def read_unit(unit, mistake=None, wrong_names=None):
    """Đọc file nguồn của một unit như người vận hành làm. Trả [{name, objects}] theo quy ước đích.
    `mistake` là loại lỗi người (hoặc None nếu làm đúng)."""
    uid = unit["unit_id"]
    d = PACK / uid
    frames = []
    if uid.startswith("COCO"):
        coco = load_json(d / "labels_coco.json")
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        by = {}
        for a in coco["annotations"]:
            x, y, w, h = a["bbox"]
            box = [x, y, w, h] if mistake == "xywh_as_xyxy" else [x, y, x + w, y + h]
            by.setdefault(a["image_id"], []).append({"label": cats[a["category_id"]], "box": box})
        for im in sorted(coco["images"], key=lambda i: i["file_name"]):
            frames.append({"name": im["file_name"], "objects": by.get(im["id"], [])})
    elif uid.startswith("YOLO"):
        from PIL import Image
        names = list(COCO80)
        if mistake == "wrong_class_names":
            names[:len(wrong_names)] = wrong_names
        for img in sorted((d / "obj_train_data").glob("*.jpg")):
            with Image.open(img) as im:
                W, H = im.size
            text = (d / "obj_train_data" / f"{img.stem}.txt").read_text(encoding="utf-8")
            frames.append({"name": img.name, "objects": yolo_objects(text, W, H, names)})
    else:
        calib = load_json(d / "calib_cam01.json")
        for txt in sorted((d / "label_kitti").glob("*.txt")):
            objs = []
            for line in txt.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                k = parse_kitti_line(line)
                if mistake == "kitti_not_converted":
                    b = {"label": k["label"], "x": k["x"], "y": k["y"], "z": k["z"],
                         "length": k["h"], "width": k["w"], "height": k["l"], "yaw": k["ry"] % 6.283185307179586}
                elif mistake == "dims_hwl_as_lwh":
                    kk = dict(k, h=k["l"], l=k["h"])
                    b = kitti_to_vf(kk, calib[txt.stem])
                else:
                    b = kitti_to_vf(k, calib[txt.stem])
                objs.append(b)
            frames.append({"name": txt.stem, "objects": objs})
    return frames


def create_task(client, unit):
    from cvat_sdk.core.proxies.tasks import ResourceType
    uid = unit["unit_id"]
    d = PACK / uid
    if uid.startswith("VF3D"):
        labels, res = [{"name": n, "type": "cuboid"} for n in LABELS_3D], [str(d / "bundle_cvat3d.zip")]
    else:
        labels = [{"name": n, "type": "rectangle"} for n in LABELS_2D]
        folder = d / ("images" if uid.startswith("COCO") else "obj_train_data")
        res = [str(p) for p in sorted(folder.glob("*.jpg"))]
    return client.tasks.create_from_data(
        spec={"name": unit["task_name"], "labels": labels, "segment_size": 100},
        resource_type=ResourceType.LOCAL, resources=res,
        data_params={"image_quality": 70, "sorting_method": "lexicographical"})


def push_shapes(task, frames, is3d):
    from cvat_sdk import models
    labels = {l.name: l.id for l in task.get_labels()}
    idx = {Path(f.name).stem.removesuffix("_pcd"): i for i, f in enumerate(task.get_meta().frames)}
    shapes = []
    for fr in frames:
        fi = idx[Path(fr["name"]).stem]
        for o in fr["objects"]:
            if is3d:
                pts = cuboid_points(o)
            else:  # CVAT cần x1<x2, y1<y2: sắp lại như công cụ nhập thường làm
                b = [float(v) for v in o["box"]]
                pts = [min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])]
            shapes.append(models.LabeledShapeRequest(type="cuboid" if is3d else "rectangle", frame=fi,
                                                     label_id=labels[o["label"]], points=pts))
    task.update_annotations(models.PatchedLabeledDataRequest(shapes=shapes))
    return len(shapes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://localhost:8080")
    ap.add_argument("--user", required=True)
    ap.add_argument("--clean", action="store_true", help="nhập đúng hết, không cài lỗi")
    ap.add_argument("--remove-existing", action="store_true",
                    help="xóa các task CVAT có cùng tiền tố trước khi nhập (chỉ task của kịch bản này)")
    a = ap.parse_args()
    sc = load_json(SCENARIO)
    errors = {} if a.clean else {e["unit"]: e for e in sc["human_errors"]}
    units = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    client = connect(a.host, a.user)
    if a.remove_existing:
        for t in client.tasks.list():
            if t.name.startswith(sc["task_prefix"] + "-"):
                print("Xóa task cũ:", t.id, t.name)
                t.remove()
    log = []
    for u in units:
        e = errors.get(u["unit_id"])
        kind = e["type"] if e else None
        if kind == "skip":
            print(f"{u['task_name']:34s} BỎ SÓT (kịch bản {e['id']})")
            log.append({"unit": u["unit_id"], "action": "skipped", "error": e["id"]})
            continue
        frames = read_unit(u, kind, sc.get("wrong_class_names_order"))
        for copy_no in range(2 if kind == "duplicate" else 1):
            task = create_task(client, u)
            n = push_shapes(task, frames, u["unit_id"].startswith("VF3D"))
            tag = f" (kịch bản {e['id']}: {kind})" if e else ""
            print(f"{u['task_name']:34s} task #{task.id}: {n} nhãn{tag}")
            log.append({"unit": u["unit_id"], "task_id": task.id, "objects": n, "error": e["id"] if e else ""})
    Path(PACK / "operator_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Xong. Nhật ký thao tác:", PACK / "operator_log.json")


if __name__ == "__main__":
    main()
