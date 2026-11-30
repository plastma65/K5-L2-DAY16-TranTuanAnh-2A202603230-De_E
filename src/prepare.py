"""Bước 1: chọn ảnh COCO val2017 theo nhóm ca biên (seed cố định), tải ảnh,
ghi data_manifest.csv, tập nhãn nguồn đóng băng và danh sách ca biên cần chốt kỳ vọng.

Chạy: python src/prepare.py [--checker TenNguoiKiem]
"""
import argparse
import datetime
import random
import urllib.request
from collections import defaultdict

from PIL import Image, ImageDraw

from common import (ANN_FILE, IMG_DIR, INTEGRITY, MANIFEST, MIN_SIDE_PX, SEED,
                    SOURCE_CLASSES, SUBSET, TODO, WORK, ann_id, inter, load_json,
                    sample_id, save_json, sha256, touches_border, write_csv,
                    xywh_to_xyxy)

# (thẻ, số ảnh lấy theo thẻ) — lấy lần lượt, ảnh đã chọn không lấy lại
QUOTAS = [("nguoi-xe-dap", 15), ("nguoi-xe-may", 15), ("vung-bo-qua", 12),
          ("xe-tai-bus", 12), ("sat-mep", 12), ("thuong", 14)]
MAX_ANN_PER_IMG = 25          # bỏ ảnh quá đông để kiểm bằng mắt được
CASES_PER_TAG = 8             # số ca biên tối đa mỗi thẻ cần chốt kỳ vọng
TAG_ORDER = ["nguoi-xe-dap", "nguoi-xe-may", "xe-dap-khong-nguoi", "vung-bo-qua",
             "xe-tai-bus", "sat-mep", "box-nho"]

MANIFEST_FIELDS = ["sample_id", "source_name", "source_url", "source_version",
                   "source_item_id", "access_date", "license_ref", "rights_status",
                   "approved_use", "rights_checked_on", "rights_checked_by",
                   "share_allowed", "transformations", "checksum", "role", "group_id"]
TODO_FIELDS = ["annotation_id", "sample_id", "source_class", "case_tag", "width", "height",
               "src_x1", "src_y1", "src_x2", "src_y2",
               "exp_status", "exp_target_class", "exp_ignore",
               "exp_x1", "exp_y1", "exp_x2", "exp_y2", "exp_reason"]


def ann_tags(a, anns, cats, W, H):
    name = cats[a["category_id"]]
    b = xywh_to_xyxy(a["bbox"])
    tags = []
    if a.get("iscrowd"):
        return ["vung-bo-qua"] if name in ("person", "car") else []
    if name in ("bus", "truck"):
        tags.append("xe-tai-bus")
    others = [(cats[o["category_id"]], xywh_to_xyxy(o["bbox"])) for o in anns
              if o["id"] != a["id"] and not o.get("iscrowd")]
    if name == "bicycle" and not any(n == "person" and inter(b, ob) > 0 for n, ob in others):
        tags.append("xe-dap-khong-nguoi")
    if name == "person":
        if any(n == "bicycle" and inter(b, ob) > 0 for n, ob in others):
            tags.append("nguoi-xe-dap")
        if any(n == "motorcycle" and inter(b, ob) > 0 for n, ob in others):
            tags.append("nguoi-xe-may")
    if name in ("person", "car"):
        if touches_border(b, W, H):
            tags.append("sat-mep")
        if min(b[2] - b[0], b[3] - b[1]) < MIN_SIDE_PX:
            tags.append("box-nho")
    return tags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checker", default="TranTuanAnh")
    args = ap.parse_args()
    if not ANN_FILE.exists():
        raise SystemExit(f"Thiếu {ANN_FILE}. Giải nén annotations_trainval2017.zip vào data/ trước.")

    today = datetime.date.today().isoformat()
    coco = load_json(ANN_FILE)
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    imgs = {i["id"]: i for i in coco["images"]}
    lics = {l["id"]: l for l in coco["licenses"]}

    by_img = defaultdict(list)
    for a in coco["annotations"]:
        if cats[a["category_id"]] in SOURCE_CLASSES:
            by_img[a["image_id"]].append(a)

    buckets = defaultdict(list)
    for iid in sorted(by_img):
        anns = by_img[iid]
        if len(anns) > MAX_ANN_PER_IMG:
            continue
        im = imgs[iid]
        tags = {t for a in anns for t in ann_tags(a, anns, cats, im["width"], im["height"])}
        if not tags and any(cats[a["category_id"]] in ("person", "car") for a in anns):
            tags = {"thuong"}
        for t in tags:
            buckets[t].append(iid)

    rng = random.Random(SEED)
    chosen = {}
    for tag, q in QUOTAS:
        pool = [i for i in buckets[tag] if i not in chosen]
        for iid in rng.sample(pool, min(q, len(pool))):
            chosen[iid] = tag
    print(f"Đã chọn {len(chosen)} ảnh:", {t: sum(v == t for v in chosen.values()) for t, _ in QUOTAS})

    # tải ảnh + manifest
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for iid in sorted(chosen):
        im = imgs[iid]
        path = IMG_DIR / im["file_name"]
        if not path.exists():
            urllib.request.urlretrieve(im["coco_url"], path)
        with Image.open(path) as pil:
            if pil.size != (im["width"], im["height"]):
                raise SystemExit(f"Kích thước ảnh {iid} không khớp nhãn: {pil.size}")
        lic = lics[im["license"]]
        no_deriv = "NoDerivs" in lic["name"]
        manifest.append({
            "sample_id": sample_id(iid),
            "source_name": "COCO 2017",
            "source_url": im["coco_url"],
            "source_version": "val2017 + instances_val2017.json (annotations_trainval2017)",
            "source_item_id": str(iid),
            "access_date": today,
            "license_ref": f"Ảnh: {lic['name']} ({lic['url']}), Flickr {im.get('flickr_url', '')}; "
                           f"Nhãn: COCO CC BY 4.0 (https://cocodataset.org/#termsofuse)",
            "rights_status": "allowed",
            "approved_use": "lab Day16, học tập phi thương mại, không huấn luyện mô hình thương mại",
            "rights_checked_on": today,
            "rights_checked_by": args.checker,
            "share_allowed": "no" if no_deriv else "yes",
            "transformations": "none (overlay box chỉ tạo cho ảnh share_allowed=yes)",
            "checksum": "sha256:" + sha256(path),
            "role": "pool",
            "group_id": f"img-{iid}",
        })
    write_csv(MANIFEST, manifest, MANIFEST_FIELDS)

    # tập nhãn nguồn đóng băng
    sub_anns = [a for iid in sorted(chosen) for a in by_img[iid]]
    subset = {
        "info": {"source": "COCO instances_val2017.json", "seed": SEED, "created": today},
        "categories": [c for c in coco["categories"] if c["name"] in SOURCE_CLASSES],
        "images": [imgs[i] for i in sorted(chosen)],
        "annotations": sub_anns,
        "selection_reason": {str(i): t for i, t in sorted(chosen.items())},
    }
    save_json(SUBSET, subset)

    # ca biên cần chốt kỳ vọng bằng tay
    cand = defaultdict(list)
    for iid in sorted(chosen):
        im = imgs[iid]
        for a in by_img[iid]:
            tags = ann_tags(a, by_img[iid], cats, im["width"], im["height"])
            for t in TAG_ORDER:
                if t in tags:
                    cand[t].append(a)
                    break
    todo, review_imgs = [], defaultdict(list)
    for t in TAG_ORDER:
        for a in rng.sample(cand[t], min(CASES_PER_TAG, len(cand[t]))):
            im = imgs[a["image_id"]]
            b = xywh_to_xyxy(a["bbox"])
            todo.append({
                "annotation_id": ann_id(a["id"]), "sample_id": sample_id(a["image_id"]),
                "source_class": cats[a["category_id"]], "case_tag": t,
                "width": im["width"], "height": im["height"],
                "src_x1": round(b[0], 1), "src_y1": round(b[1], 1),
                "src_x2": round(b[2], 1), "src_y2": round(b[3], 1),
                **{k: "" for k in TODO_FIELDS if k.startswith("exp_")},
            })
            review_imgs[a["image_id"]].append(a)
    write_csv(TODO, todo, TODO_FIELDS)
    print(f"Ca biên cần chốt kỳ vọng: {len(todo)} ->", TODO.relative_to(WORK.parent))
    print({t: sum(r['case_tag'] == t for r in todo) for t in TAG_ORDER})

    # ảnh hỗ trợ chốt kỳ vọng (chỉ dùng ở máy): tất cả box nguồn, ca biên tô đậm
    out = WORK / "review"
    out.mkdir(parents=True, exist_ok=True)
    for iid, targets in review_imgs.items():
        im = imgs[iid]
        with Image.open(IMG_DIR / im["file_name"]).convert("RGB") as pil:
            d = ImageDraw.Draw(pil)
            tid = {a["id"] for a in targets}
            for a in by_img[iid]:
                b = xywh_to_xyxy(a["bbox"])
                hot = a["id"] in tid
                d.rectangle(b, outline=(255, 0, 0) if hot else (255, 255, 0), width=3 if hot else 1)
                d.text((b[0] + 2, b[1] + 2), f"{ann_id(a['id'])} {cats[a['category_id']]}"
                       + (" crowd" if a.get("iscrowd") else ""), fill=(255, 0, 0) if hot else (255, 255, 0))
            pil.save(out / f"{sample_id(iid)}.jpg", quality=90)

    save_json(INTEGRITY, {
        "instances_val2017_sha256": sha256(ANN_FILE),
        "source_subset_sha256": sha256(SUBSET),
        "prepared_on": today,
    })
    print("Xong. Manifest:", len(manifest), "dòng; nhãn nguồn:", len(sub_anns))


if __name__ == "__main__":
    main()
