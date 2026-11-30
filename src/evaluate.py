"""Bước 3: đo kết quả từ evidence/annotations.csv: số trạng thái, lỗi box, tỷ lệ ca biên
khớp kỳ vọng (theo thẻ), kết quả thử nghiệm nhãn chèn; vẽ ảnh chồng box.

Chạy: python src/evaluate.py
"""
from collections import defaultdict

from PIL import Image, ImageDraw

from common import EVID, IMG_DIR, MANIFEST, STATUSES, TOL_PX, read_csv, write_csv

METHODS = ("baseline", "proposed")
COLORS = {"baseline": (255, 60, 60), "proposed": (40, 220, 40), "expected": (60, 140, 255)}
MAX_OVERLAYS = 80   # vẽ mọi ảnh ca biên được phép chia sẻ


def box(r):
    return None if r["x1"] == "" else [int(r[k]) for k in ("x1", "y1", "x2", "y2")]


def geom_error(r):
    if r["status"] != "converted" or r["ignore"] == "true":
        return None
    b, W, H = box(r), int(r["width"]), int(r["height"])
    if b is None:
        return "thiếu tọa độ"
    if b[2] <= b[0] or b[3] <= b[1]:
        return "box suy biến"
    if b[0] < 0 or b[1] < 0 or b[2] > W or b[3] > H:
        return "box ra ngoài ảnh"
    return None


def match(r, e):
    """Một dòng khớp kỳ vọng khi cùng status; converted thì cùng lớp, ignore và box (± TOL_PX);
    review thì cùng ignore (và box nếu là vùng bỏ qua); blocked chỉ cần cùng status."""
    if r["status"] != e["status"]:
        return False, f"status {r['status']} != {e['status']}"
    if e["status"] == "blocked":
        return True, ""
    if r["ignore"] != e["ignore"]:
        return False, f"ignore {r['ignore']} != {e['ignore']}"
    if e["status"] == "converted" and r["target_class"] != e["target_class"]:
        return False, f"lớp {r['target_class'] or '-'} != {e['target_class']}"
    need_box = e["status"] == "converted" or e["ignore"] == "true"
    if need_box and box(e) is not None:
        rb = box(r)
        if rb is None or max(abs(a - b) for a, b in zip(rb, box(e))) > TOL_PX:
            return False, f"box {rb} != {box(e)} (dung sai {TOL_PX}px)"
    return True, ""


def main():
    rows = read_csv(EVID / "annotations.csv")
    by = defaultdict(dict)
    for r in rows:
        by[r["annotation_id"]][r["method"]] = r
    share = {m["sample_id"]: m["share_allowed"] for m in read_csv(MANIFEST)}

    summary, per_tag, failures = [], [], []

    def add(metric, method, num, den):
        summary.append({"metric": metric, "method": method, "numerator": num, "denominator": den,
                        "value": f"{num / den:.3f}" if den else ""})

    real = [a for a, d in by.items() if not a.startswith("tmp")]
    for m in METHODS:
        for s in sorted(STATUSES):
            add(f"status_{s}", m, sum(by[a][m]["status"] == s for a in real), len(real))
        conv = [by[a][m] for a in real if by[a][m]["status"] == "converted" and by[a][m]["ignore"] == "false"]
        errs = [geom_error(r) for r in conv]
        add("box_error_in_converted", m, sum(e is not None for e in errs), len(conv))
        for kind in ("box ra ngoài ảnh", "box suy biến", "thiếu tọa độ"):
            add(f"box_error:{kind}", m, sum(e == kind for e in errs), len(conv))

    edge = [a for a, d in by.items() if "expected" in d and not a.startswith("tmp")]
    tamp = [a for a in by if a.startswith("tmp")]
    tags = sorted({by[a]["expected"]["case_tag"] for a in edge})
    for m in METHODS:
        ok = {a: match(by[a][m], by[a]["expected"]) for a in edge}
        add("edge_case_match", m, sum(v[0] for v in ok.values()), len(edge))
        for t in tags:
            ids = [a for a in edge if by[a]["expected"]["case_tag"] == t]
            k = sum(ok[a][0] for a in ids)
            per_tag.append({"case_tag": t, "method": m, "match": k, "total": len(ids),
                            "rate": f"{k / len(ids):.3f}"})
        for a, (good, why) in ok.items():
            if not good:
                e = by[a]["expected"]
                failures.append({"annotation_id": a, "sample_id": e["sample_id"], "case_tag": e["case_tag"],
                                 "method": m, "source_class": e["source_class"],
                                 "got": f"{by[a][m]['status']}/{by[a][m]['target_class']}",
                                 "expected": f"{e['status']}/{e['target_class']}", "why": why,
                                 "method_reason": by[a][m]["reason"]})
        leaked = sum(by[a][m]["status"] == "converted" for a in tamp)
        add("tamper_blocked", m, sum(by[a][m]["status"] == "blocked" for a in tamp), len(tamp))
        add("tamper_leaked_as_converted", m, leaked, len(tamp))

    write_csv(EVID / "summary.csv", summary, ["metric", "method", "numerator", "denominator", "value"])
    write_csv(EVID / "edge_case_by_tag.csv", per_tag, ["case_tag", "method", "match", "total", "rate"])
    write_csv(EVID / "failures.csv", failures,
              ["annotation_id", "sample_id", "case_tag", "method", "source_class", "got", "expected",
               "why", "method_reason"])

    # ảnh chồng box: chỉ ảnh share_allowed=yes, ưu tiên ảnh có ca sai của proposed
    fail_samples = [f["sample_id"] for f in failures if f["method"] == "proposed"]
    edge_samples = [by[a]["expected"]["sample_id"] for a in edge]
    picked = []
    for s in fail_samples + edge_samples:
        if share.get(s) == "yes" and s not in picked:
            picked.append(s)
    out = EVID / "overlays"
    out.mkdir(parents=True, exist_ok=True)
    attrib = []
    man = {m["sample_id"]: m for m in read_csv(MANIFEST)}
    for s in picked[:MAX_OVERLAYS]:
        iid = int(man[s]["source_item_id"])
        with Image.open(IMG_DIR / f"{iid:012d}.jpg").convert("RGB") as pil:
            d = ImageDraw.Draw(pil)
            for a, dct in by.items():
                if a.startswith("tmp"):
                    continue  # nhãn chèn red team không vẽ lên ảnh thật
                for m in ("baseline", "proposed", "expected"):
                    r = dct.get(m)
                    if not r or r["sample_id"] != s or box(r) is None:
                        continue
                    if m != "expected" and "expected" not in dct:
                        continue  # chỉ vẽ ca biên cho dễ đọc
                    b = box(r)
                    off = {"baseline": 0, "proposed": 2, "expected": 4}[m]
                    x0, x1 = sorted((b[0], b[2]))   # box hỏng (x2 < x1) vẫn vẽ được
                    y0, y1 = sorted((b[1], b[3]))
                    d.rectangle([x0 - off, y0 - off, x1 + off, y1 + off], outline=COLORS[m], width=2)
                    if m == "proposed":
                        d.text((b[0] + 3, b[1] + 3), f"{a} {r['status']} {r['target_class']}", fill=COLORS[m])
            d.text((5, pil.height - 14), f"{s} | do=baseline xanh-la=proposed xanh-duong=expected | "
                                         f"{man[s]['license_ref'][:60]}", fill=(255, 255, 255))
            pil.save(out / f"{s}.jpg", quality=88)
        attrib.append({"overlay": f"overlays/{s}.jpg", "sample_id": s, "source_url": man[s]["source_url"],
                       "license_ref": man[s]["license_ref"]})
    write_csv(out / "ATTRIBUTION.csv", attrib, ["overlay", "sample_id", "source_url", "license_ref"])

    print(f"{'metric':32s} {'baseline':>14s} {'proposed':>14s}")
    keys = dict.fromkeys(r["metric"] for r in summary)
    for k in keys:
        cells = []
        for m in METHODS:
            r = next(x for x in summary if x["metric"] == k and x["method"] == m)
            cells.append(f"{r['numerator']}/{r['denominator']}")
        print(f"{k:32s} {cells[0]:>14s} {cells[1]:>14s}")
    print("\nCa biên theo thẻ (baseline | proposed):")
    for t in tags:
        b = next(x for x in per_tag if x["case_tag"] == t and x["method"] == "baseline")
        p = next(x for x in per_tag if x["case_tag"] == t and x["method"] == "proposed")
        print(f"  {t:22s} {b['match']}/{b['total']:<4} | {p['match']}/{p['total']}")
    print(f"\nCa sai của proposed: {len(fail_samples)} -> evidence/failures.csv; overlay: {len(picked[:MAX_OVERLAYS])} ảnh")


if __name__ == "__main__":
    main()
