"""Dựng gói nhập liệu 9 file (3 bộ x 3 lô) + manifest + fingerprint.

Bộ 1 COCO  : 80 ảnh đề E, nhãn proposed (person/cyclist/car/ignore) ghi ở dạng COCO JSON (bbox xywh).
Bộ 2 YOLO  : 30 ảnh COCO val2017 lấy từ Day10 (YOLO txt, tâm + kích thước chuẩn hóa, id COCO-80).
Bộ 3 VF3D  : 15 frame VinFast (ref_A + ref_B Day14), nhãn ghi ở quy ước KITTI (camera cam01).

Đầu ra: cvat_scenario/pack/<unit>/... (không commit), cvat_scenario/ingest_manifest.csv,
cvat_scenario/pack/fingerprint.json.

Chạy (sau khi đề E đã có evidence/annotations.csv):
  python cvat_scenario/build_pack.py --yolo-root <Day10>/data_source/coco250 --vf-data <Data-VF> --vf-ref <ref_A.json> <ref_B.json>
"""
import argparse
import csv
import hashlib
import json
import random
import zipfile
from pathlib import Path

from cvat_common import (COCO80, FINGERPRINT, MANIFEST, PACK, ROOT, kitti_line, kitti_to_vf,
                         load_json, parse_kitti_line, save_json, vf_to_kitti, yolo_objects)

SEED = 16
MANIFEST_FIELDS = ["unit_id", "dataset", "batch", "task_name", "source_format", "source_convention",
                   "target_convention", "n_frames", "n_objects", "label_file", "label_sha256",
                   "data_sha256", "rights"]


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_many(paths):
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda x: Path(x).name):
        h.update(Path(p).name.encode())
        h.update(sha_file(p).encode())
    return h.hexdigest()


def split3(items):
    k = -(-len(items) // 3)
    return [items[i * k:(i + 1) * k] for i in range(3)]


def build_coco(prefix, units, fp):
    rows = list(csv.DictReader(open(ROOT / "evidence" / "annotations.csv", encoding="utf-8")))
    man = {r["sample_id"]: r for r in csv.DictReader(open(ROOT / "data_manifest.csv", encoding="utf-8"))}
    objs = {}
    for r in rows:
        if r["method"] != "proposed" or r["x1"] == "":
            continue
        if r["status"] == "converted" and r["ignore"] == "false":
            lab = r["target_class"]
        elif r["ignore"] == "true":
            lab = "ignore"
        else:
            continue
        objs.setdefault(r["sample_id"], []).append((lab, [int(r[k]) for k in ("x1", "y1", "x2", "y2")]))
    if not objs:
        raise SystemExit("DỪNG: evidence/annotations.csv chưa có nhãn proposed. Chốt kỳ vọng và chạy "
                         "src/convert.py trước, rồi mới dựng gói CVAT.")
    samples = sorted(man, key=lambda s: int(man[s]["source_item_id"]))
    for b, batch in enumerate(split3(samples), 1):
        uid = f"COCO-b{b}"
        d = PACK / uid
        (d / "images").mkdir(parents=True, exist_ok=True)
        coco = {"images": [], "annotations": [], "categories": [{"id": i + 1, "name": n} for i, n in
                                                                 enumerate(["person", "cyclist", "car", "ignore"])]}
        cid = {c["name"]: c["id"] for c in coco["categories"]}
        frames, n = [], 0
        for s in batch:
            iid = int(man[s]["source_item_id"])
            fn = f"{iid:012d}.jpg"
            src = ROOT / "data" / "images" / fn
            (d / "images" / fn).write_bytes(src.read_bytes())
            coco["images"].append({"id": iid, "file_name": fn})
            fobjs = []
            for lab, (x1, y1, x2, y2) in objs.get(s, []):
                n += 1
                coco["annotations"].append({"id": n, "image_id": iid, "category_id": cid[lab],
                                            "bbox": [x1, y1, x2 - x1, y2 - y1], "iscrowd": int(lab == "ignore")})
                fobjs.append({"label": lab, "box": [x1, y1, x2, y2]})
            frames.append({"name": fn, "objects": fobjs})
        save_json(d / "labels_coco.json", coco)
        imgs = list((d / "images").glob("*.jpg"))
        units.append(unit_row(prefix, uid, "COCO", b, "COCO JSON", "bbox xywh pixel", "rectangle xyxy pixel",
                              frames, d / "labels_coco.json", imgs,
                              "Ảnh COCO theo giấy phép Flickr từng ảnh; nhãn COCO CC BY 4.0; chỉ dùng lab"))
        fp[uid] = {"kind": "2d", "frames": frames}


def build_yolo(prefix, root, units, fp):
    root = Path(root)
    lbl_dir, img_dir = root / "labels" / "train2017", root / "images" / "train2017"
    cand = []
    for t in sorted(lbl_dir.glob("*.txt")):
        ids = {int(l.split()[0]) for l in t.read_text().splitlines() if l.strip()}
        if ids & {0, 2} and len(t.read_text().splitlines()) <= 25:
            cand.append(t)
    pick = sorted(random.Random(SEED).sample(cand, 30))
    for b, batch in enumerate(split3(pick), 1):
        uid = f"YOLO-b{b}"
        d = PACK / uid
        (d / "obj_train_data").mkdir(parents=True, exist_ok=True)
        (d / "obj.names").write_text("\n".join(COCO80) + "\n", encoding="utf-8")
        frames, n = [], 0
        from PIL import Image
        for t in batch:
            img = img_dir / f"{t.stem}.jpg"
            (d / "obj_train_data" / img.name).write_bytes(img.read_bytes())
            (d / "obj_train_data" / t.name).write_text(t.read_text(), encoding="utf-8")
            with Image.open(img) as im:
                W, H = im.size
            fobjs = yolo_objects(t.read_text(), W, H, COCO80)
            n += len(fobjs)
            frames.append({"name": img.name, "objects": fobjs})
        files = list((d / "obj_train_data").glob("*.jpg"))
        units.append(unit_row(prefix, uid, "YOLO", b, "YOLO 1.1 txt + obj.names (COCO-80)",
                              "cx cy w h chuẩn hóa 0-1, id lớp theo obj.names", "rectangle xyxy pixel",
                              frames, d / "obj.names", files,
                              "Ảnh COCO val2017 (Day10), giấy phép Flickr từng ảnh; chỉ dùng lab"))
        fp[uid] = {"kind": "2d", "frames": frames}


def vf_index(data):
    idx = {}
    for seq_dir in sorted(Path(data).glob("sequence_*")):
        seq = int(seq_dir.name.split("_")[1])
        stamps = sorted(p.stem for p in (seq_dir / "lidar").glob("*.bin"))
        for i, st in enumerate(stamps):
            idx[f"s{seq:02d}f{i:02d}"] = (seq_dir, st)
    return idx


def build_vf(prefix, data, refs, units, fp):
    from cvat_common import bin_to_pcd
    idx = vf_index(data)
    frames_all = {}
    for r in refs:
        frames_all.update(load_json(r)["frames"])
    names = sorted(frames_all)
    for b, batch in enumerate(split3(names), 1):
        uid = f"VF3D-b{b}"
        d = PACK / uid
        (d / "label_kitti").mkdir(parents=True, exist_ok=True)
        calib, frames, n = {}, [], 0
        bundle = d / "bundle_cvat3d.zip"
        with zipfile.ZipFile(bundle, "w", zipfile.ZIP_STORED) as z:
            for name in batch:
                seq_dir, st = idx[name]
                T = load_json(seq_dir / "calib.json")["calib"]["cam01"]["cam_to_velo"]
                calib[name] = T
                z.writestr(f"pointcloud/{name}.pcd", bin_to_pcd(seq_dir / "lidar" / f"{st}.bin"))
                cam = seq_dir / "cameras" / "cam01" / f"{st}.jpg"
                if cam.exists():
                    z.write(cam, f"related_images/{name}_pcd/cam01.jpg")
                lines, fobjs = [], []
                for box in frames_all[name]:
                    k = vf_to_kitti(box, T)
                    lines.append(kitti_line(k))
                    kk = parse_kitti_line(lines[-1])          # đúng giá trị đã ghi file (4 chữ số)
                    canon = kitti_to_vf(kk, T)
                    # chữ ký các lỗi người đã biết (để chẩn đoán, không dùng để nhập)
                    sig_dims = kitti_to_vf(dict(kk, h=kk["l"], l=kk["h"]), T)
                    fobjs.append({"label": box["label"], "canon": canon, "kitti": kk, "sig_dims": sig_dims})
                    n += 1
                (d / "label_kitti" / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                frames.append({"name": name, "objects": fobjs})
        save_json(d / "calib_cam01.json", calib)
        units.append(unit_row(prefix, uid, "VF3D", b, "KITTI label txt + calib cam01",
                              "camera cam01, tâm đáy, h w l, rotation_y", "LiDAR, tâm hộp, l w h, yaw quanh z",
                              frames, d / "label_kitti", [bundle],
                              "Dữ liệu VinFast của khóa học: không commit, không chia sẻ ngoài lớp"))
        fp[uid] = {"kind": "3d", "frames": frames}


def unit_row(prefix, uid, ds, b, fmt, src_conv, tgt_conv, frames, label_path, data_files, rights):
    lp = Path(label_path)
    lsha = sha_many(list(lp.glob("*.txt"))) if lp.is_dir() else sha_file(lp)
    return {"unit_id": uid, "dataset": ds, "batch": b, "task_name": f"{prefix}-{uid}",
            "source_format": fmt, "source_convention": src_conv, "target_convention": tgt_conv,
            "n_frames": len(frames), "n_objects": sum(len(f["objects"]) for f in frames),
            "label_file": lp.relative_to(PACK).as_posix(), "label_sha256": lsha,
            "data_sha256": sha_many(data_files), "rights": rights}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo-root", required=True)
    ap.add_argument("--vf-data", required=True)
    ap.add_argument("--vf-ref", nargs="+", required=True)
    ap.add_argument("--prefix", default=None)
    a = ap.parse_args()
    prefix = a.prefix or load_json(Path(__file__).with_name("scenario.json"))["task_prefix"]
    units, fp = [], {}
    build_coco(prefix, units, fp)
    build_yolo(prefix, a.yolo_root, units, fp)
    build_vf(prefix, a.vf_data, a.vf_ref, units, fp)
    with open(MANIFEST, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(units)
    save_json(FINGERPRINT, fp)
    for u in units:
        print(f"{u['task_name']:34s} frames={u['n_frames']:3d} objects={u['n_objects']:4d}  {u['source_format']}")
    print(f"Manifest: {MANIFEST.relative_to(ROOT)} ({len(units)} file)")


if __name__ == "__main__":
    main()
