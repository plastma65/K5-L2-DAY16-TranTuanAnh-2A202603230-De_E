"""Đối soát những gì đang có trên CVAT với manifest nhập liệu, phát hiện và chẩn đoán lỗi người.

  python cvat_scenario/ingest_check.py --host http://localhost:8080 --user <tên>

Hai cách kiểm được so sánh:
- baseline : cách người vận hành hay làm — đếm đủ 9 task và số frame mỗi task khớp manifest.
- tool     : đối soát từng task với fingerprint (từng object), rồi thử các chữ ký lỗi người đã biết
             để gọi tên lỗi; lỗi không khớp chữ ký nào -> OBJECT_DIFF để người duyệt.
Đầu ra: evidence/cvat_ingest_report.csv, evidence/cvat_ingest_eval.csv
"""
import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

from cvat_common import (EVID, FINGERPRINT, MANIFEST, SCENARIO, connect, cuboid_from_points,
                         iou2d, load_json, yaw_delta)

ACTIONS = {
    "OK": "Cho phép dùng task.",
    "MISSING": "Tải lại unit từ pack/; kiểm sha256 nhãn và dữ liệu khớp manifest; chạy lại ingest_check.",
    "DUPLICATE": "Giữ task có id nhỏ nhất nếu khớp fingerprint; đổi tên task còn lại thành *_DUP và khóa; "
                 "chỉ xóa sau khi người duyệt xác nhận; ghi sự cố.",
    "GEOMETRY_XYWH": "Khóa task; xóa nhãn; nhập lại qua bước đổi xywh -> xyxy; kiểm lại bằng ingest_check và overlay.",
    "CLASS_MAP": "Khóa task; đối chiếu obj.names với manifest (COCO-80); nhập lại với danh sách lớp đúng.",
    "CONVENTION_KITTI": "Khóa task; chạy bước đổi quy ước KITTI (camera, tâm đáy, h w l, rotation_y) -> LiDAR VF "
                        "bằng calib cam01; xóa cuboid cũ; nhập lại.",
    "DIMS_ORDER": "Khóa task; sửa ánh xạ cột kích thước (KITTI là h w l); nhập lại; kiểm chiều dài xe > chiều cao.",
    "FRAMES_MISMATCH": "Khóa task; so danh sách ảnh/frame với manifest; tạo lại task từ pack/.",
    "OBJECT_DIFF": "Không khớp lỗi đã biết: khóa task, người duyệt so từng object theo chi tiết trong báo cáo.",
    "UNEXPECTED_TASK": "Task có tiền tố dự án nhưng không có trong manifest: hỏi người tạo, cách ly.",
}
SEVERITY = {"OK": "ok", "MISSING": "cao", "DUPLICATE": "trung bình", "GEOMETRY_XYWH": "cao", "CLASS_MAP": "cao",
            "CONVENTION_KITTI": "cao", "DIMS_ORDER": "cao", "FRAMES_MISMATCH": "cao", "OBJECT_DIFF": "cao",
            "UNEXPECTED_TASK": "trung bình"}


# ----------------------------------------------------------------- so khớp

def norm(b):
    return [min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])]


def match2d(fp_frames, got, transform=None, ignore_label=False, thr=0.95):
    pairs, n_fp, n_got = [], 0, 0
    for fr in fp_frames:
        exp = fr["objects"]
        cand = list(got.get(Path(fr["name"]).stem, []))
        n_fp += len(exp)
        n_got += len(cand)
        used = set()
        for o in exp:
            box = norm(transform(o["box"]) if transform else o["box"])
            best, bi = 0.0, None
            for i, c in enumerate(cand):
                if i in used or (not ignore_label and c["label"] != o["label"]):
                    continue
                v = iou2d(box, norm(c["box"]))
                if v > best:
                    best, bi = v, i
            if bi is not None and best >= thr:
                used.add(bi)
                pairs.append((o["label"], cand[bi]["label"]))
    return pairs, n_fp, n_got


def close3d(a, b):
    return (a["label"] == b["label"] and math.dist((a["x"], a["y"], a["z"]), (b["x"], b["y"], b["z"])) <= 0.05
            and all(abs(a[k] - b[k]) <= 0.02 for k in ("length", "width", "height"))
            and yaw_delta(a["yaw"], b["yaw"]) <= 0.01)


def match3d(fp_frames, got, key):
    m, n_fp, n_got = 0, 0, 0
    for fr in fp_frames:
        cand = list(got.get(fr["name"], []))
        n_fp += len(fr["objects"])
        n_got += len(cand)
        used = set()
        for o in fr["objects"]:
            ref = raw_kitti(o) if key == "raw" else dict(o[key], label=o["label"])
            for i, c in enumerate(cand):
                if i not in used and close3d(ref, c):
                    used.add(i)
                    m += 1
                    break
    return m, n_fp, n_got


def raw_kitti(o):
    k = o["kitti"]
    return {"label": o["label"], "x": k["x"], "y": k["y"], "z": k["z"], "length": k["h"], "width": k["w"],
            "height": k["l"], "yaw": k["ry"] % (2 * math.pi)}


def full(m, n_fp, n_got):
    return n_fp == n_got and m == n_fp


def diagnose(unit_fp, got):
    """unit_fp: fingerprint của unit; got: {frame_stem: [objects]} đọc từ CVAT. Trả (finding, chi tiết)."""
    fr_exp = [Path(f["name"]).stem for f in unit_fp["frames"]]
    if sorted(got) != sorted(fr_exp):
        miss = sorted(set(fr_exp) - set(got))
        extra = sorted(set(got) - set(fr_exp))
        return "FRAMES_MISMATCH", f"thiếu frame {miss[:5]}, thừa {extra[:5]}"
    if unit_fp["kind"] == "2d":
        pairs, n_fp, n_got = match2d(unit_fp["frames"], got)
        if full(len(pairs), n_fp, n_got):
            return "OK", f"{n_got}/{n_fp} nhãn khớp"
        p2, *_ = match2d(unit_fp["frames"], got, ignore_label=True)
        if full(len(p2), n_fp, n_got):
            conf = Counter(f"{a}->{b}" for a, b in p2 if a != b)
            return "CLASS_MAP", f"hình học khớp {len(p2)}/{n_fp} nhưng lớp lệch: {dict(conf)}"
        p3, *_ = match2d(unit_fp["frames"], got, transform=lambda b: [b[0], b[1], b[2] - b[0], b[3] - b[1]])
        if full(len(p3), n_fp, n_got):
            return "GEOMETRY_XYWH", f"khớp {len(p3)}/{n_fp} khi coi (x2,y2) là (w,h): box bị đọc xywh như xyxy"
        return "OBJECT_DIFF", f"khớp {len(pairs)}/{n_fp} nhãn manifest, CVAT có {n_got} nhãn"
    m, n_fp, n_got = match3d(unit_fp["frames"], got, "canon")
    if full(m, n_fp, n_got):
        return "OK", f"{n_got}/{n_fp} cuboid khớp"
    for key, name, why in (("raw", "CONVENTION_KITTI", "giá trị KITTI (camera, tâm đáy, h w l, rotation_y) nằm nguyên trên task"),
                           ("sig_dims", "DIMS_ORDER", "kích thước bị đọc h w l như l w h")):
        mk, *_ = match3d(unit_fp["frames"], got, key)
        if full(mk, n_fp, n_got):
            return name, f"khớp {mk}/{n_fp} theo chữ ký lỗi: {why}"
    return "OBJECT_DIFF", f"khớp {m}/{n_fp} cuboid manifest, CVAT có {n_got} cuboid"


def prior_flags(got):
    """Kiểm độc lập không cần manifest: xe con dài 3-6 m và dài hơn cao."""
    cars = [o for objs in got.values() for o in objs if o.get("label") == "Car"]
    bad = sum(not (3.0 <= o["length"] <= 6.0 and o["length"] > o["height"]) for o in cars)
    return f"{bad}/{len(cars)} Car sai kích thước thường gặp" if cars else ""


# ----------------------------------------------------------------- CVAT

def read_task(task, is3d):
    labels = {l.id: l.name for l in task.get_labels()}
    names = [Path(f.name).stem.removesuffix("_pcd") for f in task.get_meta().frames]
    got = {n: [] for n in names}
    for s in task.get_annotations().shapes:
        lab = labels.get(s.label_id, "?")
        if is3d:
            got[names[s.frame]].append(cuboid_from_points(list(s.points), lab))
        else:
            got[names[s.frame]].append({"label": lab, "box": list(s.points[:4])})
    return got, len(names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://localhost:8080")
    ap.add_argument("--user", required=True)
    a = ap.parse_args()
    sc = load_json(SCENARIO)
    fp = load_json(FINGERPRINT)
    units = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    client = connect(a.host, a.user)
    tasks = [t for t in client.tasks.list() if t.name.startswith(sc["task_prefix"] + "-")]
    by_name = defaultdict(list)
    for t in sorted(tasks, key=lambda t: t.id):
        by_name[t.name].append(t)

    report, base_flag, tool_find = [], {}, {}
    total_ok = len(tasks) == len(units)
    for u in units:
        found = by_name.get(u["task_name"], [])
        is3d = u["unit_id"].startswith("VF3D")
        frames_ok = True
        if not found:
            findings = [("MISSING", "-", "không có task nào tên này trên CVAT", "")]
        else:
            findings = []
            for t in found:
                got, nfr = read_task(t, is3d)
                frames_ok &= nfr == int(u["n_frames"])
                f, detail = diagnose(fp[u["unit_id"]], got)
                findings.append((f, str(t.id), detail, prior_flags(got) if is3d else ""))
            if len(found) > 1:
                findings.insert(0, ("DUPLICATE", ",".join(str(t.id) for t in found),
                                    f"{len(found)} task cùng tên", ""))
        base_flag[u["unit_id"]] = not (total_ok and frames_ok)   # chỉ đếm: không biết task nào thiếu
        tool_find[u["unit_id"]] = [f[0] for f in findings]
        for f, tid, detail, prior in findings:
            report.append({"unit_id": u["unit_id"], "task_name": u["task_name"], "task_ids": tid, "finding": f,
                           "severity": SEVERITY[f], "detail": detail, "prior_check": prior, "action": ACTIONS[f]})
    known = {u["task_name"] for u in units}
    for t in tasks:
        if t.name not in known:
            report.append({"unit_id": "-", "task_name": t.name, "task_ids": str(t.id), "finding": "UNEXPECTED_TASK",
                           "severity": SEVERITY["UNEXPECTED_TASK"], "detail": "không có trong manifest",
                           "prior_check": "", "action": ACTIONS["UNEXPECTED_TASK"]})

    EVID.mkdir(exist_ok=True)
    fields = ["unit_id", "task_name", "task_ids", "finding", "severity", "detail", "prior_check", "action"]
    with open(EVID / "cvat_ingest_report.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(report)

    # đánh giá theo kịch bản: lỗi đã cài có bị bắt và gọi đúng tên không; unit sạch có bị báo nhầm không
    injected = {e["unit"]: e for e in sc["human_errors"]}
    ev = []
    for u in units:
        uid = u["unit_id"]
        e = injected.get(uid)
        tool_flag = any(f != "OK" for f in tool_find[uid])
        ev.append({"unit_id": uid, "injected": e["id"] if e else "", "error_type": e["type"] if e else "",
                   "expected_finding": e["expected_finding"] if e else "OK",
                   "baseline_flagged": str(base_flag[uid]).lower(), "tool_flagged": str(tool_flag).lower(),
                   "tool_findings": "|".join(tool_find[uid]),
                   "tool_diagnosis_correct": str((e["expected_finding"] if e else "OK") in tool_find[uid]
                                                 if e else not tool_flag).lower()})
    with open(EVID / "cvat_ingest_eval.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ev[0]))
        w.writeheader()
        w.writerows(ev)

    inj = [r for r in ev if r["injected"]]
    clean = [r for r in ev if not r["injected"]]
    print(f"Task trên CVAT có tiền tố {sc['task_prefix']}: {len(tasks)} (manifest: {len(units)})")
    print(f"{'unit':10s} {'cài lỗi':8s} {'baseline':9s} {'tool':s}")
    for r in ev:
        print(f"{r['unit_id']:10s} {r['injected'] or '-':8s} {('BÁO' if r['baseline_flagged'] == 'true' else 'ok'):9s} {r['tool_findings']}")
    for m, key in (("baseline", "baseline_flagged"), ("tool", "tool_flagged")):
        print(f"{m:8s}: bắt {sum(r[key] == 'true' for r in inj)}/{len(inj)} lỗi đã cài, "
              f"báo nhầm {sum(r[key] == 'true' for r in clean)}/{len(clean)} unit sạch")
    print(f"tool gọi đúng tên lỗi: {sum(r['tool_diagnosis_correct'] == 'true' for r in inj)}/{len(inj)}")
    print("Báo cáo: evidence/cvat_ingest_report.csv, evidence/cvat_ingest_eval.csv")


if __name__ == "__main__":
    main()
