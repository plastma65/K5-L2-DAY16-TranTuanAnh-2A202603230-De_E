"""Sinh trang demo tĩnh demo/index.html từ các file trong evidence/ (không cần server).

Chạy: python src/build_demo.py   rồi mở demo/index.html bằng trình duyệt.
"""
import json
from collections import defaultdict
from pathlib import Path

from common import EVID, ROOT, read_csv
from evaluate import match

OUT = ROOT / "demo" / "index.html"


def summary_map(path):
    return {f"{r['metric']}|{r['method']}": f"{r['numerator']}/{r['denominator']}" for r in read_csv(path)}


def main():
    s = summary_map(EVID / "summary.csv")
    s0 = summary_map(EVID / "before_fix" / "summary.csv") if (EVID / "before_fix" / "summary.csv").exists() else {}
    tags = read_csv(EVID / "edge_case_by_tag.csv")
    rows = read_csv(EVID / "annotations.csv")
    by = defaultdict(dict)
    for r in rows:
        by[r["annotation_id"]][r["method"]] = r
    overlays = {r["sample_id"]: r for r in read_csv(EVID / "overlays" / "ATTRIBUTION.csv")}
    manifest = {m["sample_id"]: m for m in read_csv(ROOT / "data_manifest.csv")}
    share = {k: m["share_allowed"] for k, m in manifest.items()}

    def bx(r):
        return [int(r[k]) for k in ("x1", "y1", "x2", "y2")] if r["x1"] != "" else None

    cases = []
    for aid, d in by.items():
        if "expected" not in d or aid.startswith("tmp"):
            continue
        e = d["expected"]
        cases.append({
            "id": aid, "sample": e["sample_id"], "tag": e["case_tag"], "src": e["source_class"],
            "exp": f"{e['status']} {e['target_class']}".strip() + (" ignore" if e["ignore"] == "true" else ""),
            "exp_reason": e["reason"],
            "base": f"{d['baseline']['status']} {d['baseline']['target_class']}".strip(),
            "prop": f"{d['proposed']['status']} {d['proposed']['target_class']}".strip()
                    + (" ignore" if d["proposed"]["ignore"] == "true" else ""),
            "prop_reason": d["proposed"]["reason"],
            "base_ok": match(d["baseline"], e)[0], "prop_ok": match(d["proposed"], e)[0],
            "img": f"../evidence/overlays/{e['sample_id']}.jpg" if e["sample_id"] in overlays else "",
            "w": int(e["width"]), "h": int(e["height"]),
            "boxes": {m: bx(d[m]) for m in ("baseline", "proposed", "expected")},
            "url": manifest.get(e["sample_id"], {}).get("source_url", ""),
            "noimg": ("Giấy phép NoDerivs (share_allowed=no): không tạo ảnh chồng box"
                      if share.get(e["sample_id"]) != "yes" else "Chưa có overlay: chạy lại src/evaluate.py"),
        })
    cases.sort(key=lambda c: (c["tag"], c["id"]))
    tampers = [{"id": a, "tag": d["expected"]["case_tag"], "src": d["baseline"]["source_class"],
                "base": d["baseline"]["status"], "prop": d["proposed"]["status"], "why": d["proposed"]["reason"]}
               for a, d in sorted(by.items()) if a.startswith("tmp")]

    scen = json.loads((ROOT / "cvat_scenario" / "scenario.json").read_text(encoding="utf-8"))
    stories = {e["unit"]: e for e in scen["human_errors"]}
    cv_eval = read_csv(EVID / "cvat_ingest_eval.csv") if (EVID / "cvat_ingest_eval.csv").exists() else []
    cv_rep = read_csv(EVID / "cvat_ingest_report.csv") if (EVID / "cvat_ingest_report.csv").exists() else []
    cvat = []
    for r in cv_eval:
        det = [x for x in cv_rep if x["unit_id"] == r["unit_id"] and x["finding"] != "OK"] or \
              [x for x in cv_rep if x["unit_id"] == r["unit_id"]]
        st = stories.get(r["unit_id"])
        cvat.append({"unit": r["unit_id"], "inj": r["injected"], "story": st["story"] if st else "Nhập đúng (unit sạch)",
                     "base": r["baseline_flagged"] == "true", "tool": r["tool_findings"],
                     "ok": r["tool_diagnosis_correct"] == "true",
                     "detail": " · ".join(x["detail"] for x in det), "prior": " ".join(x["prior_check"] for x in det),
                     "action": det[0]["action"] if det else ""})

    data = {"sm": s, "sm0": s0, "tags": tags, "cases": cases, "tampers": tampers, "cvat": cvat}
    page = TEMPLATE.replace("/*DATA*/", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(page, encoding="utf-8")
    print("Đã ghi", OUT, f"({len(cases)} ca biên, {len(tampers)} nhãn chèn, {len(cvat)} unit CVAT)")


TEMPLATE = (Path(__file__).with_name("demo_template.html")).read_text(encoding="utf-8")


if __name__ == "__main__":
    main()
