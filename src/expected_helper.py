"""Bước 1b: thêm cột hình học hỗ trợ vào work/edge_cases_todo.csv để người chốt kỳ vọng
không phải tự tính tọa độ. Chỉ tính hình học thuần túy (không áp quy tắc ngữ nghĩa):
  clip_*  = box nguồn cắt trong ảnh, làm tròn pixel
  union_* = hợp box người với xe đạp chồng lên nhiều nhất (chỉ dòng person, nếu có)
Người chốt điền: exp_status, exp_target_class, exp_ignore, exp_box_from (clip|union|none|manual),
exp_reason. Chọn manual thì tự điền exp_x1..exp_y2.

Chạy: python src/expected_helper.py   (chạy lại không mất phần đã điền)
"""
from common import SUBSET, TODO, ann_id, inter, load_json, read_csv, write_csv, xywh_to_xyxy

FIELDS = ["annotation_id", "sample_id", "source_class", "case_tag", "width", "height",
          "src_x1", "src_y1", "src_x2", "src_y2",
          "clip_x1", "clip_y1", "clip_x2", "clip_y2",
          "union_bike_id", "union_x1", "union_y1", "union_x2", "union_y2",
          "exp_status", "exp_target_class", "exp_ignore", "exp_box_from",
          "exp_x1", "exp_y1", "exp_x2", "exp_y2", "exp_reason"]


def main():
    sub = load_json(SUBSET)
    cats = {c["id"]: c["name"] for c in sub["categories"]}
    anns = {ann_id(a["id"]): a for a in sub["annotations"]}
    by_img = {}
    for a in sub["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    rows = read_csv(TODO)
    for r in rows:
        a = anns[r["annotation_id"]]
        W, H = int(r["width"]), int(r["height"])
        b = xywh_to_xyxy(a["bbox"])
        c = [round(min(max(b[0], 0), W)), round(min(max(b[1], 0), H)),
             round(min(max(b[2], 0), W)), round(min(max(b[3], 0), H))]
        r.update(dict(zip(["clip_x1", "clip_y1", "clip_x2", "clip_y2"], c)))
        best, best_v = None, 0.0
        if r["source_class"] == "person":
            for o in by_img[a["image_id"]]:
                if cats[o["category_id"]] == "bicycle" and not o.get("iscrowd"):
                    v = inter(b, xywh_to_xyxy(o["bbox"]))
                    if v > best_v:
                        best, best_v = o, v
        if best:
            ob = xywh_to_xyxy(best["bbox"])
            u = [min(b[0], ob[0]), min(b[1], ob[1]), max(b[2], ob[2]), max(b[3], ob[3])]
            u = [round(min(max(u[0], 0), W)), round(min(max(u[1], 0), H)),
                 round(min(max(u[2], 0), W)), round(min(max(u[3], 0), H))]
            r.update({"union_bike_id": ann_id(best["id"]),
                      **dict(zip(["union_x1", "union_y1", "union_x2", "union_y2"], u))})
        for k in FIELDS:
            r.setdefault(k, "")
    write_csv(TODO, rows, FIELDS)
    print(f"Đã thêm cột hỗ trợ cho {len(rows)} ca biên ->", TODO)
    print("Có union (người chồng xe đạp):", sum(bool(r["union_bike_id"]) for r in rows))


if __name__ == "__main__":
    main()
