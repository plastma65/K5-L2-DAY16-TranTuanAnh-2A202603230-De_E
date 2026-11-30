# Day 16 · Đề E · Chuyển nhãn từ nguồn ngoài

**Nhóm:** Trần Tuấn Anh (lead, làm một mình) · **MSHV / group_id:** 2A202603230 · **Trạng thái:** completed

Bài gồm hai phần:

1. **Lõi đề E:** chuyển nhãn COCO 2017 sang guideline dự án v1 (`person`, `cyclist`, `car`, vùng bỏ qua). So sánh **baseline** (chỉ đổi tên lớp) với **proposed** (ánh xạ theo quy tắc, kèm lớp kiểm toàn vẹn nhãn). Có thêm thử nghiệm **red team**: chèn 12 nhãn hỏng có chủ đích.
2. **Kịch bản CVAT local:** nhập 3 bộ dữ liệu có quy ước khác nhau (COCO, YOLO, cuboid 3D VinFast) thành 9 task. Kịch bản giả lập 6 lỗi người khi nhập liệu, rồi dùng tool đối soát để phát hiện và chẩn đoán từng lỗi, kèm runbook xử lý.

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `config/guideline_v1.md` | Quy tắc nhãn đích R1–R8 |
| `src/prepare.py` | Chọn 80 ảnh COCO val2017 theo nhóm ca biên (seed 16), tải ảnh, ghi manifest, danh sách ca biên |
| `src/expected_helper.py` | Thêm cột hình học hỗ trợ (box cắt, box gộp người + xe đạp) để chốt kỳ vọng |
| `src/convert.py` | Baseline, proposed, chèn 12 nhãn hỏng; khóa kỳ vọng bằng sha256 |
| `src/evaluate.py` | Chỉ số, ca sai, overlay |
| `data_manifest.csv` | 80 mẫu: nguồn, giấy phép từng ảnh, sha256, quyền chia sẻ |
| `evidence/mapping.csv`, `evidence/annotations.csv` | Bảng ánh xạ và 1.459 dòng nhãn (baseline / proposed / expected) |
| `evidence/summary.csv`, `edge_case_by_tag.csv`, `failures.csv`, `overlays/` | Kết quả lần chạy cuối |
| `evidence/before_fix/` | Kết quả lần chạy 1, trước khi sửa một kỳ vọng (xem mục Phân tích lỗi) |
| `work/edge_cases_todo.csv`, `work/integrity.json` | Kỳ vọng 51 ca biên; sha256 tập nguồn, khóa kỳ vọng, nhật ký sửa |
| `demo/index.html`, `src/build_demo.py` | Trang demo tĩnh sinh từ `evidence/` (mở trực tiếp bằng trình duyệt) |
| `cvat_scenario/` | Kịch bản CVAT: `build_pack.py`, `operator_sim.py`, `ingest_check.py`, `scenario.json`, `RUNBOOK.md`, `ingest_manifest.csv` |
| `evidence/cvat_ingest_report.csv`, `cvat_ingest_eval.csv`, `cvat_run1/` | Kết quả đối soát CVAT (lần cuối và lần 1) |

---

## Khung báo cáo nộp bài

### Vấn đề và nghiên cứu

**Phạm vi.** Dự án cần nhãn 2D theo guideline riêng gồm 3 lớp `person`, `cyclist`, `car` và vùng bỏ qua. Nguồn ngoài là COCO 2017 với 80 lớp, box `xywh`, vùng đám đông `iscrowd`.

**Giả thuyết.** Chỉ đổi tên lớp là chưa đủ:
- Ca "người đi xe đạp" cần ghép người với xe.
- Bus và truck không được gộp vào `car`.
- Vùng đám đông phải giữ làm vùng bỏ qua, không coi là một đối tượng.
- Nhãn hỏng hoặc bị chèn sẽ lọt nếu không có bước kiểm toàn vẹn.

Một bộ quy tắc có thứ tự (guideline v1, R1–R8) sẽ khớp kết quả kỳ vọng ở ca biên nhiều hơn baseline.

**Tài liệu đã đọc:**
- Lin và cộng sự, *Microsoft COCO: Common Objects in Context* (ECCV 2014), cùng tài liệu định dạng nhãn trên cocodataset.org: bbox COCO là `[x, y, width, height]`; `iscrowd=1` đánh dấu vùng nhiều đối tượng không tách được. Từ đây có quy tắc R6 và lỗi người H3.
- KITTI object devkit (Geiger và cộng sự, CVPR 2012): nhãn 3D ở hệ camera, `dimensions` theo thứ tự **h w l**, `location` là tâm đáy hộp, `rotation_y` quay quanh trục y của camera. Đây là cơ sở cho bước đổi quy ước và các lỗi H5, H6.
- Tài liệu CVAT về task 3D (point cloud + ảnh liên quan) và SDK `cvat-sdk`.
- Slide Day 16, phần 05: đổi tọa độ và đổi tên lớp là hai việc khác nhau; `DontCare`/`iscrowd` phải giữ làm vùng bỏ qua; cần kiểm tra cấu trúc, hình học, ý nghĩa và kiểm tra bằng mắt.

**Lý do chọn phương pháp.** Bài không cần huấn luyện và không cần GPU. Quy tắc minh bạch, truy vết được bằng mã lý do (R1–R8) trên từng dòng. Lớp kiểm toàn vẹn R8 là góc **AI security**: nhãn bị sửa hoặc chèn vào chuỗi cung ứng dữ liệu phải bị chặn trước khi vào tập huấn luyện.

### Dữ liệu và quyền sử dụng

**Lõi đề E:**
- **80 ảnh** COCO val2017, tổng **686 nhãn nguồn** thuộc 6 lớp: person 481, car 97, motorcycle 52, bicycle 25, truck 16, bus 15. Trong đó có 23 vùng `iscrowd`.
- Ảnh được chọn có chủ đích theo nhóm ca biên, seed 16: người–xe đạp 15, người–xe máy 15, vùng đám đông 12, xe tải/bus 12, sát mép 12, thường 14. Lý do chọn từng ảnh nằm trong `work/source_subset.json` (`selection_reason`).
- Bỏ các ảnh có hơn 25 nhãn để kiểm bằng mắt được.
- Đơn vị đánh giá là **nhãn** (`evaluation_unit = annotation`). Không có chia train/test vì bài không huấn luyện. Tất cả mẫu có `role = pool`, mỗi ảnh là một `group_id` riêng (`img-<id>`) vì COCO không có mã cảnh.

**Quyền sử dụng:**
- Ảnh COCO theo giấy phép Flickr của từng ảnh, ghi trong `license_ref`. Nhãn COCO theo CC BY 4.0.
- Mục đích dùng: lab học tập, phi thương mại.
- 54 ảnh có `share_allowed = yes`. 26 ảnh có giấy phép *NoDerivs* nên ghi `share_allowed = no`, và không tạo overlay (ảnh phái sinh) cho các ảnh này.
- Overlay trong `evidence/overlays/` giữ giấy phép ảnh gốc, ghi công trong `ATTRIBUTION.csv`.
- Người kiểm quyền: Trần Tuấn Anh, ngày 2026-11-30.

**Kịch bản CVAT:**
- **COCO:** chính 80 ảnh trên, nhãn proposed.
- **YOLO:** 30 ảnh COCO val2017 lấy lại từ lab Day 10 (YOLO txt, COCO-80).
- **VF3D:** 15 frame dữ liệu VinFast của khóa học, dùng cuboid do chính mình sửa ở Day 14 (`ref_A`, `ref_B`).
- Dữ liệu VinFast **không commit** (`cvat_scenario/pack/` nằm trong `.gitignore`) và không chia sẻ ra ngoài lớp, theo quy định của khóa. Repo chỉ chứa số đếm và checksum.

### Cài đặt và chạy lại

Python 3.11.9, `pillow==13.0.0`, `cvat-sdk==2.74.1` (CVAT local v2.74.1). Seed: chọn mẫu 16, chèn nhãn hỏng 17.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# nhãn COCO 2017 (khoảng 241 MB) giải nén vào data\annotations\
Invoke-WebRequest -Uri "http://images.cocodataset.org/annotations/annotations_trainval2017.zip" -OutFile "data\annotations_trainval2017.zip"
Expand-Archive "data\annotations_trainval2017.zip" -DestinationPath data -Force
python src\prepare.py            # chọn 80 ảnh, tải ảnh, manifest, danh sách ca biên
python src\expected_helper.py    # thêm cột hình học hỗ trợ
# -> người chốt kỳ vọng 51 ca biên trong work\edge_cases_todo.csv
python src\convert.py            # khóa kỳ vọng, chạy baseline + proposed + 12 nhãn chèn
python src\evaluate.py           # chỉ số, failures, overlay
python src\build_demo.py         # trang demo: mở demo\index.html
```

Kịch bản CVAT (cần CVAT local đang chạy; mật khẩu được hỏi khi chạy, không lưu):

```powershell
python cvat_scenario\build_pack.py --yolo-root <Day10>\data_source\coco250 --vf-data <Data-VF> --vf-ref <ref_A.json> <ref_B.json>
python cvat_scenario\operator_sim.py --host http://localhost:8080 --user <tên> --remove-existing
python cvat_scenario\ingest_check.py --host http://localhost:8080 --user <tên>
```

**Bước chạy lại khi demo:** vào CVAT, kéo lệch hoặc xóa một box ở task `D16-2A202603230-COCO-b2`, rồi chạy lại `ingest_check.py`. Unit đó chuyển từ `OK` sang `OBJECT_DIFF`.

### Đối chứng và kết quả

#### Lõi đề E — baseline và proposed

**Điều kiện so sánh:**
- Hai cách chạy trên cùng 686 nhãn nguồn đã đóng băng (sha256 trong `work/integrity.json`) và cùng 12 nhãn chèn.
- **Kỳ vọng** của 51 ca biên do Trần Tuấn Anh chốt bằng mắt theo guideline v1, **trước khi** chạy thuật toán. File kỳ vọng bị khóa bằng sha256.
- Dung sai box 2 px. Lớp đích, `ignore` và box đều phải khớp. Với `blocked` chỉ cần khớp trạng thái.

| Chỉ số (tử số/mẫu số) | Baseline (chỉ đổi tên) | Proposed (guideline v1) |
|---|---|---|
| Ca biên khớp kỳ vọng | **17/51** (33,3%) | **39/51** (76,5%) |
| Nhãn chèn có chủ đích bị chặn | 0/12 | **12/12** |
| Nhãn chèn lọt thành `converted` | 12/12 | 0/12 |
| Lỗi box (ra ngoài ảnh, suy biến, thiếu tọa độ) trong nhãn `converted` | 0/686 | 0/431 |
| Trạng thái trên 686 nhãn gốc | converted 686 | converted 431 · review 147 · blocked 108 |

Proposed hơn baseline **+22 ca biên**, tức +43,1 điểm phần trăm, gấp khoảng 2,3 lần.

**Ca biên theo thẻ** (`evidence/edge_case_by_tag.csv`):

| Thẻ | Baseline | Proposed |
|---|---|---|
| vung-bo-qua (đám đông) | 0/8 | 8/8 |
| box-nho (< 10 px) | 0/8 | 8/8 |
| xe-dap-khong-nguoi | 0/3 | 3/3 |
| sat-mep | 6/8 | 7/8 |
| nguoi-xe-dap | 6/8 | 6/8 |
| xe-tai-bus | 0/8 | 5/8 |
| nguoi-xe-may | **5/8** | **2/8** |

Các nhãn chèn gồm 4 loại, mỗi loại 3 nhãn: box nằm ngoài ảnh, cạnh âm, lớp lạ (id 999), trùng y hệt một nhãn có sẵn. Baseline cho qua cả 12 nhãn thành `converted`.

Bằng chứng nằm ở: `evidence/summary.csv`, `evidence/annotations.csv` (cột `reason` ghi mã quy tắc), `evidence/failures.csv` và `evidence/overlays/`. Màu overlay: đỏ = baseline, xanh lá = proposed, xanh dương = expected.

#### Kịch bản CVAT — phát hiện lỗi người khi nhập liệu

**Điều kiện:**
- 9 unit nhập liệu (3 bộ, mỗi bộ 3 lô), mỗi unit là một task CVAT.
- 6 lỗi người được cài theo `cvat_scenario/scenario.json`. 3 unit sạch dùng để đo báo nhầm.
- **Baseline** là cách vận hành thường gặp: đếm đủ 9 task và số frame mỗi task.
- **Tool** đối soát từng object với manifest, rồi thử các chữ ký lỗi đã biết để gọi tên lỗi.

| Unit | Lỗi người đã cài | Baseline | Tool |
|---|---|---|---|
| COCO-b1 | H2 bấm Submit 2 lần | ok | `DUPLICATE` (2 task, cả hai khớp 155/155) |
| COCO-b2 | — | ok | `OK` 178/178 |
| COCO-b3 | H3 đọc `xywh` như `xyxy` | ok | `GEOMETRY_XYWH` |
| YOLO-b1 | — | ok | `OK` 35/35 |
| YOLO-b2 | H1 sót 1 trong 9 file | ok | `MISSING` |
| YOLO-b3 | H4 `obj.names` sai thứ tự | ok | `CLASS_MAP`: hình học khớp 28/28, `person→car` 23, `car→person` 5 |
| VF3D-b1 | — | ok | `OK` 56/56 |
| VF3D-b2 | H5 quên đổi KITTI → LiDAR | ok | `CONVENTION_KITTI`; kiểm độc lập: 46/46 xe con sai kích thước |
| VF3D-b3 | H6 đọc `h w l` như `l w h` | ok | `DIMS_ORDER`; kiểm độc lập: 46/46 xe con sai kích thước |

| Chỉ số | Baseline | Tool |
|---|---|---|
| Lỗi đã cài bị phát hiện | **0/6** | **6/6** |
| Gọi đúng tên lỗi | — | **6/6** (lần 1: 5/6, xem mục Phân tích lỗi) |
| Báo nhầm trên unit sạch | 0/3 | 0/3 |

Baseline bắt 0/6 vì "sót 1 file" và "trùng 1 file" bù trừ nhau, tổng vẫn đủ 9 task. Các lỗi còn lại không đổi số frame. Nhãn chủ yếu là chữ và số, nên **đếm file không đủ**, phải đối soát nội dung. Hướng xử lý từng loại lỗi nằm trong `cvat_scenario/RUNBOOK.md`.

### Phân tích lỗi và bước tiếp theo

**1. Heuristic "người ngồi trên xe" chỉ dựa vào hình học (8/12 ca sai của proposed).**
- Proposed coi người là đang ngồi xe khi chân người nằm trong box xe và phần giao chiếm từ 20% diện tích người trở lên.
- Cách này không phân biệt được người đang ngồi xe với người đứng, dắt xe hoặc sửa xe ngay cạnh xe.
- Ví dụ: `ann-1256064` (dắt xe đạp) và `ann-205269` (đứng sửa xe trong ảnh in trên bìa sách, `overlays/coco-251140.jpg`) bị gán nhầm `cyclist`.
- Ở thẻ người–xe máy, proposed **kém baseline** (2/8 so với 5/8): 4 người đứng cạnh xe máy bị đẩy sang `review` (ví dụ `overlays/coco-455624.jpg`), 2 người đang ngồi xe máy lại bị bỏ sót.
- **Hướng sửa:** dùng tư thế (keypoint hông và gối so với yên xe) hoặc VLM để xác minh, có người duyệt. Đo lại trên một bộ ca biên mới, không dùng lại 51 ca này để chỉnh ngưỡng.

**2. Lỗ hổng guideline v1 (3 ca).**
- Xe bán tải (`ann-397680`, `ann-1371233`) và xe 9 hoặc 16 chỗ (`ann-1370411`) bị COCO gán `truck`. Proposed chặn theo R5, còn người chốt để `review` vì v1 không định nghĩa các loại xe này.
- **Hướng sửa ở v2:** định nghĩa `car` là ô tô con tối đa 9 chỗ (theo cách phân loại ở Việt Nam); xe bán tải và xe khách nhỏ cho vào `review`. Thêm quy tắc "người trong ảnh in hoặc poster → `blocked`", rút ra từ ca bìa sách ở trên.

**3. Quy tắc không kiểm được "nhận ra được hay không" (1 ca).**
- `ann-358403` có box đủ lớn (74 × 49 px), nhưng người chốt không nhận ra là xe gì. Proposed vẫn chuyển thành `car`.
- Quy tắc chỉ dựa vào kích thước box không thay được kiểm tra bằng mắt.

**4. Lỗi người ngay ở khâu chốt kỳ vọng (đã sửa có ghi nhận).**
- Ở lần chạy 1, kỳ vọng của `ann-1217950` là `cyclist`. Khi xem overlay mới thấy box đỏ là **người áo đen vừa nghe điện thoại vừa đi bộ**; lúc chốt đã nhìn nhầm sang người áo cam đứng cạnh xe đạp.
- Kỳ vọng đã được sửa sau khi khóa. Nhật ký sửa (trước và sau, lý do, sha256 và thời điểm khóa cũ) nằm trong `work/integrity.json`, kết quả lần 1 lưu ở `evidence/before_fix/`.

| | Lần 1 | Lần 2 (sau sửa) |
|---|---|---|
| Baseline | 16/51 | 17/51 |
| Proposed | 38/51 | 39/51 |

Đây cũng là minh họa cho chủ đề kịch bản CVAT: lỗi người xảy ra cả ở khâu kiểm tra.

**5. Ngưỡng R7 có thể quá chặt với người.** Người chốt nhận ra được người ở hai box rộng 6 và 8 px (cao 27 và 17 px), nhưng vẫn chọn áp R7 (`review`) để kỳ vọng bám đúng guideline. Ở v2 có thể xét ngưỡng theo chiều cao cho lớp `person`.

**6. Tool CVAT, lần chạy 1.**
- H3 được phát hiện nhưng gọi tên là `OBJECT_DIFF`. Lý do: đọc nhầm `xywh` tạo ra 1/121 box cao 0 px, hàm IoU trả 0 cho box diện tích 0 nên chữ ký lỗi chỉ khớp 120/121.
- Đã sửa bug: box suy biến được coi là khớp nếu trùng tọa độ trong sai số 0,5 px. Kết quả lần 1 lưu ở `evidence/cvat_run1/`.

**7. Giới hạn chung.**
- 51 ca biên là mẫu nhỏ, chọn có chủ đích, nên **không đại diện** cho phân phối thật.
- Kỳ vọng do một người chốt, chưa có người thứ hai kiểm chéo.
- Tool CVAT chỉ gọi tên được các lỗi có trong thư viện chữ ký; lỗi lạ sẽ rơi vào `OBJECT_DIFF` để người duyệt.
- Kiểm toàn vẹn R8 không bắt được kiểu đầu độc tinh vi như **đổi lớp trên box thật** (car → person, box giữ nguyên). Muốn bắt cần đối chiếu với dự đoán của mô hình, đó là hướng QC có mô hình hỗ trợ.

### Demo và đóng góp

**Đóng góp:** Trần Tuấn Anh làm toàn bộ: chọn đề, đặt guideline v1, chốt kỳ vọng 51 ca biên bằng mắt, chạy pipeline, dựng kịch bản và chạy trên CVAT local, phân tích kết quả. Có dùng trợ lý AI để viết mã; phương pháp và từng quyết định trong bài đều do mình nắm và giải thích được.

**Demo:**
1. Chạy `python src\evaluate.py`, mở `overlays/coco-251140.jpg`. Giải thích ca sai: người đứng sửa xe trong ảnh in trên bìa sách bị heuristic gán `cyclist`, và vì sao guideline v1 chưa có quy tắc cho trường hợp này.
2. Trên CVAT, sửa tay một box rồi chạy lại `ingest_check.py`. Unit đó chuyển sang `OBJECT_DIFF`; xử lý theo `RUNBOOK.md`.

**Thử thách bổ sung:**
- Phương pháp thứ hai: thử nghiệm red team với 12 nhãn chèn.
- Kịch bản nhập liệu CVAT 3 bộ (2D và 3D) với 6 lỗi người, so tool với baseline.
- Phân tích theo thành phần: kết quả theo từng thẻ ca biên, theo từng quy tắc R1–R8 trong cột `reason`.
- Nhiều lần chạy có lưu vết: `evidence/before_fix/` và `evidence/cvat_run1/`.
