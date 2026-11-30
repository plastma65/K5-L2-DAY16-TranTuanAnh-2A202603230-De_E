"""Bước 2: chuyển nhãn bằng 2 cách (baseline = chỉ đổi tên lớp, proposed = guideline v1
+ kiểm toàn vẹn), chèn nhãn hỏng có chủ đích (thử nghiệm red team), ghi
evidence/mapping.csv và evidence/annotations.csv.

Yêu cầu: đã điền đủ cột exp_* trong work/edge_cases_todo.csv (kỳ vọng chốt TRƯỚC khi chạy).
Chạy: python src/convert.py
"""
import copy
import datetime
import math
import random

from common import (ANN_FIELDS, EVID, IMG_DIR, INTEGRITY, MANIFEST, MIN_SIDE_PX, SEED,
                    STATUSES, SUBSET, TODO, ann_id, load_json, read_csv, rides,
                    sample_id, save_json, sha256, write_csv, xywh_to_xyxy)

VERSION = "v1"
BASELINE_RENAME = {"person": "person", "bicycle": "cyclist", "car": "car",
                   "motorcycle": "cyclist", "bus": "car", "truck": "car"}
MAPPING = [
    ("person", "person", "converted", "R1: người không điều khiển xe; box cắt trong ảnh"),
    ("person", "cyclist", "converted", "R2: người ngồi trên xe đạp; box = hợp người + xe đạp"),
    ("person", "", "review", "R4: người trên xe máy; v1 chưa có lớp motorcyclist"),
    ("person (iscrowd=1)", "", "review", "R6: vùng đám đông; ignore=true, giữ tọa độ"),
    ("bicycle", "", "blocked", "R2/R3: v1 không có lớp xe đạp; xe có người đã gộp vào cyclist"),
    ("car", "car", "converted", "R1: ô tô con; box cắt trong ảnh"),
    ("car (iscrowd=1)", "", "review", "R6: vùng đám đông; ignore=true, giữ tọa độ"),
    ("motorcycle", "", "blocked", "R5: ngoài phạm vi v1"),
    ("bus", "", "blocked", "R5: ngoài phạm vi v1; không gộp vào car"),
    ("truck", "", "blocked", "R5: ngoài phạm vi v1; không gộp vào car"),
    ("* (cạnh ngắn < 10 px sau cắt)", "", "review", "R7: quá nhỏ để xác minh lớp"),
    ("* (lớp lạ / box hỏng / trùng y hệt)", "", "blocked", "R8: kiểm toàn vẹn, nghi nhãn hỏng hoặc bị chèn"),
]
TAMPER_TYPES = ["tamper-ngoai-anh", "tamper-canh-am", "tamper-lop-la", "tamper-trung-lap"]
TAMPER_PER_TYPE = 3
UNKNOWN_CAT = 999


def expected_box(e):
    """Box kỳ vọng theo lựa chọn exp_box_from của người chốt."""
    src = (e.get("exp_box_from") or "manual").strip().lower()
    if src == "none":
        return None
    pre = {"clip": "clip_", "union": "union_"}.get(src, "exp_")
    vals = [e.get(f"{pre}{k}", "") for k in ("x1", "y1", "x2", "y2")]
    if "" in vals:
        if src in ("clip", "union"):
            raise SystemExit(f"DỪNG: {e['annotation_id']} chọn {src} nhưng không có tọa độ {pre}*")
        return None
    return [float(v) for v in vals]


def check_frozen_inputs():
    integ = load_json(INTEGRITY)
    if sha256(SUBSET) != integ["source_subset_sha256"]:
        raise SystemExit("DỪNG: source_subset.json đã bị sửa sau bước prepare (sha256 không khớp).")
    bad = []
    for m in read_csv(MANIFEST):
        p = IMG_DIR / f"{int(m['source_item_id']):012d}.jpg"
        if "sha256:" + sha256(p) != m["checksum"]:
            bad.append(m["sample_id"])
    if bad:
        raise SystemExit(f"DỪNG: checksum ảnh không khớp manifest: {bad}")
    todo = read_csv(TODO)
    missing = [r["annotation_id"] for r in todo if r["exp_status"] not in STATUSES]
    if missing:
        raise SystemExit(f"DỪNG: còn {len(missing)} ca biên chưa chốt exp_status: {missing[:5]}...")
    bad_conv = [r["annotation_id"] for r in todo if r["exp_status"] == "converted"
                and (not r["exp_target_class"] or expected_box(r) is None)]
    if bad_conv:
        raise SystemExit(f"DỪNG: ca converted thiếu lớp đích hoặc box: {bad_conv}")
    todo_sha = sha256(TODO)
    if integ.get("expected_sha256") and integ["expected_sha256"] != todo_sha:
        raise SystemExit("DỪNG: kỳ vọng đã chốt trước đó, file edge_cases_todo.csv vừa bị sửa. "
                         "Nếu sửa có lý do, ghi vào báo cáo rồi xóa khóa expected_sha256 trong work/integrity.json.")
    if not integ.get("expected_sha256"):
        integ["expected_sha256"] = todo_sha
        integ["expected_frozen_at"] = datetime.datetime.now().isoformat(timespec="seconds")
        save_json(INTEGRITY, integ)
        print("Đã khóa kỳ vọng:", todo_sha[:12], integ["expected_frozen_at"])
    return todo


def inject_tampers(subset):
    """Chèn nhãn hỏng có chủ đích vào bản sao để kiểm tra lớp kiểm toàn vẹn."""
    rng = random.Random(SEED + 1)
    imgs = {i["id"]: i for i in subset["images"]}
    pool = sorted((a for a in subset["annotations"] if not a.get("iscrowd")), key=lambda a: a["id"])
    tampered, tags = [], {}
    n = 0
    for t in TAMPER_TYPES:
        for src in rng.sample(pool, TAMPER_PER_TYPE):
            n += 1
            a = copy.deepcopy(src)
            a["id"] = f"tmp-{n:02d}"
            W, H = imgs[a["image_id"]]["width"], imgs[a["image_id"]]["height"]
            x, y, w, h = a["bbox"]
            if t == "tamper-ngoai-anh":
                a["bbox"] = [W + 20, y, w, h]
            elif t == "tamper-canh-am":
                a["bbox"] = [x + w, y, -w, h]
            elif t == "tamper-lop-la":
                a["category_id"] = UNKNOWN_CAT
            # tamper-trung-lap: giữ nguyên box và lớp, chỉ đổi id
            tampered.append(a)
            tags[a["id"]] = t
    return tampered, tags


def row(a, img, method, src_cls, status, target="", ignore=False, box=None, reason="", tag=""):
    b = [""] * 4 if box is None else [int(round(v)) for v in box]
    return {"annotation_id": ann_id(a["id"]) if not str(a["id"]).startswith("tmp") else a["id"],
            "sample_id": sample_id(img["id"]), "method": method, "source_class": src_cls,
            "status": status, "target_class": target, "ignore": str(ignore).lower(),
            "width": img["width"], "height": img["height"],
            "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3], "reason": reason, "case_tag": tag}


def baseline(a, img, cats):
    src = cats.get(a["category_id"], f"cat-{a['category_id']}")
    return row(a, img, "baseline", src, "converted", BASELINE_RENAME.get(src, src), False,
               xywh_to_xyxy(a["bbox"]), "Chỉ đổi tên lớp theo bảng tên")


def clip(b, W, H):
    return [min(max(b[0], 0), W), min(max(b[1], 0), H), min(max(b[2], 0), W), min(max(b[3], 0), H)]


def proposed_image(anns, img, cats):
    """Áp guideline v1 cho toàn bộ nhãn của một ảnh. Trả {id: row}."""
    W, H = img["width"], img["height"]
    out, alive, seen = {}, [], set()
    # R8 kiểm toàn vẹn
    for a in sorted(anns, key=lambda a: (isinstance(a["id"], str), str(a["id"]))):
        src = cats.get(a["category_id"], f"cat-{a['category_id']}")
        x, y, w, h = a["bbox"]
        key = (a["category_id"], tuple(round(v, 2) for v in a["bbox"]))
        why = None
        if a["category_id"] not in cats:
            why = "R8: lớp không có trong bảng nguồn"
        elif not all(math.isfinite(v) for v in a["bbox"]) or w <= 0 or h <= 0:
            why = "R8: box có cạnh <= 0"
        elif x >= W or y >= H or x + w <= 0 or y + h <= 0:
            why = "R8: box nằm hoàn toàn ngoài ảnh"
        elif key in seen:
            why = "R8: trùng y hệt nhãn khác (nghi bị chèn)"
        seen.add(key)
        if why:
            out[a["id"]] = row(a, img, "proposed", src, "blocked", reason=why)
        else:
            alive.append((a, src, xywh_to_xyxy(a["bbox"])))

    # R2: ghép người - xe đạp (mỗi xe đạp tối đa một người, điểm cao nhất trước)
    persons = [(a, b) for a, s, b in alive if s == "person" and not a.get("iscrowd")]
    bikes = [(a, b) for a, s, b in alive if s == "bicycle" and not a.get("iscrowd")]
    motos = [(a, b) for a, s, b in alive if s == "motorcycle" and not a.get("iscrowd")]
    pairs = sorted(((rides(pb, bb), pa["id"], ba["id"], pb, bb)
                    for pa, pb in persons for ba, bb in bikes), key=lambda t: -t[0])
    rider_of, bike_used = {}, {}
    for score, pid, bid, pb, bb in pairs:
        if score <= 0 or pid in rider_of or bid in bike_used:
            continue
        rider_of[pid] = [min(pb[0], bb[0]), min(pb[1], bb[1]), max(pb[2], bb[2]), max(pb[3], bb[3])]
        bike_used[bid] = pid

    for a, src, b in alive:
        cb = clip(b, W, H)
        crowd = bool(a.get("iscrowd"))
        if crowd and src in ("person", "car"):
            out[a["id"]] = row(a, img, "proposed", src, "review", "", True, cb, "R6: vùng đám đông")
            continue
        if crowd:
            out[a["id"]] = row(a, img, "proposed", src, "blocked", reason=f"R5/R6: đám đông lớp {src} ngoài phạm vi")
            continue
        if src in ("motorcycle", "bus", "truck"):
            out[a["id"]] = row(a, img, "proposed", src, "blocked", reason=f"R5: {src} ngoài phạm vi v1")
            continue
        if src == "bicycle":
            why = (f"R2: đã gộp vào cyclist {ann_id(bike_used[a['id']])}" if a["id"] in bike_used
                   else "R3: xe đạp không người")
            out[a["id"]] = row(a, img, "proposed", src, "blocked", reason=why)
            continue
        target, box, why = src, cb, "R1: giữ box, cắt trong ảnh" if cb != b else "R1: giữ box"
        if src == "person":
            if a["id"] in rider_of:
                target, box, why = "cyclist", clip(rider_of[a["id"]], W, H), "R2: người + xe đạp -> cyclist"
            elif any(rides(b, mb) > 0 for _, mb in motos):
                out[a["id"]] = row(a, img, "proposed", src, "review", "", False, cb, "R4: người trên xe máy")
                continue
        if min(box[2] - box[0], box[3] - box[1]) < MIN_SIDE_PX:
            out[a["id"]] = row(a, img, "proposed", src, "review", "", False, box,
                               f"R7: cạnh ngắn < {MIN_SIDE_PX}px (ứng viên {target})")
            continue
        out[a["id"]] = row(a, img, "proposed", src, "converted", target, False, box, why)
    return out


def main():
    todo = check_frozen_inputs()
    subset = load_json(SUBSET)
    cats = {c["id"]: c["name"] for c in subset["categories"]}
    imgs = {i["id"]: i for i in subset["images"]}
    tampers, tamper_tag = inject_tampers(subset)
    anns = subset["annotations"] + tampers
    expected = {r["annotation_id"]: r for r in todo}

    by_img = {}
    for a in anns:
        by_img.setdefault(a["image_id"], []).append(a)
    prop = {}
    for iid, lst in by_img.items():
        prop.update(proposed_image(lst, imgs[iid], cats))

    rows = []
    for a in sorted(anns, key=lambda a: (isinstance(a["id"], str), str(a["id"]))):
        img = imgs[a["image_id"]]
        aid = a["id"] if isinstance(a["id"], str) else ann_id(a["id"])
        tag = tamper_tag.get(a["id"]) or (expected[aid]["case_tag"] if aid in expected else "")
        b, p = baseline(a, img, cats), prop[a["id"]]
        b["case_tag"] = p["case_tag"] = tag
        rows += [b, p]
        if a["id"] in tamper_tag:
            rows.append(row(a, img, "expected", b["source_class"], "blocked",
                            reason="Nhãn chèn có chủ đích (thử nghiệm red team) phải bị chặn", tag=tag))
        elif aid in expected:
            e = expected[aid]
            box = expected_box(e)
            rows.append(row(a, img, "expected", b["source_class"], e["exp_status"], e["exp_target_class"],
                            e["exp_ignore"].strip().lower() == "true", box, e["exp_reason"], tag))
    write_csv(EVID / "annotations.csv", rows, ANN_FIELDS)
    write_csv(EVID / "mapping.csv",
              [dict(zip(["source_class", "target_class", "action", "rule", "version"], m + (VERSION,)))
               for m in MAPPING],
              ["source_class", "target_class", "action", "rule", "version"])
    n = len(anns)
    print(f"Nhãn: {n} ({len(subset['annotations'])} gốc + {len(tampers)} chèn); "
          f"dòng annotations.csv: {len(rows)}; ca biên có kỳ vọng: {len(expected) + len(tampers)}")
    for m in ("baseline", "proposed"):
        c = {s: sum(r["method"] == m and r["status"] == s for r in rows) for s in sorted(STATUSES)}
        print(f"  {m:9s}", c)


if __name__ == "__main__":
    main()
