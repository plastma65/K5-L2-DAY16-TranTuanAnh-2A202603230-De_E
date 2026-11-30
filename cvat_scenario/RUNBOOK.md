# Runbook — nhập 3 bộ dữ liệu ngoài lên CVAT local

**Bối cảnh:** dự án nhận 9 file nhãn từ 3 nguồn có quy ước khác nhau. Script chuyển đổi đã được kiểm thử, nên rủi ro nằm ở **thao tác của người vận hành**. Nhãn chủ yếu là chữ và số, nên lỗi rất khó thấy bằng mắt nếu chỉ đếm file.

| Bộ | File nguồn | Quy ước nguồn | Quy ước dự án trên CVAT |
|---|---|---|---|
| COCO (3 lô) | `labels_coco.json` | bbox `x, y, w, h` pixel | rectangle `x1, y1, x2, y2` pixel |
| YOLO (3 lô) | `obj_train_data/*.txt` + `obj.names` | `cx cy w h` chuẩn hóa 0–1, id lớp theo COCO-80 | rectangle pixel, lớp `person`/`car` |
| VF3D (3 lô) | `label_kitti/*.txt` + `calib_cam01.json` | KITTI: hệ camera, tâm **đáy**, `h w l`, `rotation_y` quanh trục y camera | LiDAR VinFast: tâm hộp, `l w h`, `yaw` quanh trục z |

Đổi hướng 3D: `yaw` lấy từ vector hướng `(cos ry, 0, −sin ry)` trong camera, quay sang LiDAR bằng `cam_to_velo` của cam01. Không cộng trừ một hằng số cố định, vì camera hơi nghiêng so với LiDAR.

## Quy trình chuẩn

1. **Trước khi nhập:** kiểm `sha256` của file nhãn và dữ liệu khớp `ingest_manifest.csv`.
2. **Nhập:** mỗi unit là một task, tên đúng `D16-<MSHV>-<unit>`.
3. **Sau khi nhập:** chạy `ingest_check.py`. Chỉ task có `finding = OK` mới được giao cho người gán nhãn.
4. **Có phát hiện:** khóa task (đổi tên thêm hậu tố `_HOLD`), làm theo bảng dưới, chạy lại `ingest_check.py`, ghi sự cố.

## Bảng xử lý

| Phát hiện | Dấu hiệu | Xử lý |
|---|---|---|
| `MISSING` | Unit trong manifest không có task (đếm tổng vẫn có thể đủ nếu có task trùng) | Tải lại từ `pack/`, kiểm sha256, chạy lại kiểm tra |
| `DUPLICATE` | Hai task cùng tên | Giữ task id nhỏ nhất nếu khớp fingerprint. Task còn lại đổi tên `_DUP` và khóa; chỉ xóa khi người duyệt xác nhận |
| `GEOMETRY_XYWH` | Box khớp khi coi `(x2, y2)` là `(w, h)` | Xóa nhãn, nhập lại qua bước đổi `xywh → xyxy` |
| `CLASS_MAP` | Hình học khớp, lớp bị hoán đổi (ví dụ person→car) | Đối chiếu `obj.names` với manifest, nhập lại |
| `CONVENTION_KITTI` | Giá trị KITTI thô nằm trên task 3D (xe "dựng đứng", lệch vị trí) | Chạy đổi quy ước KITTI → LiDAR bằng calib, nhập lại |
| `DIMS_ORDER` | Vị trí và hướng gần đúng, nhưng dài và cao bị đảo | Sửa ánh xạ cột `h w l`, nhập lại; kiểm xe con dài 3–6 m và dài hơn cao |
| `FRAMES_MISMATCH` | Danh sách ảnh hoặc frame khác manifest | Tạo lại task từ `pack/` |
| `OBJECT_DIFF` | Không khớp chữ ký lỗi đã biết (ví dụ ai đó sửa tay) | Khóa task, người duyệt so từng object |
| `UNEXPECTED_TASK` | Task mang tiền tố dự án nhưng không có trong manifest | Hỏi người tạo, cách ly |

## Mẫu ghi sự cố

```
Mã sự cố: INC-D16-xx | Ngày: | Người phát hiện:
Unit / task id:            Phát hiện (finding):
Nguyên nhân (thao tác nào):
Xử lý đã làm:              Kết quả ingest_check sau xử lý:
Cách phòng lần sau:
```
