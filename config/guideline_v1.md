# Quy tắc nhãn đích v1 — dự án "người và xe trên đường"

Áp dụng cho box 2D, tọa độ `xyxy` pixel (trái, trên, phải, dưới), số nguyên, nằm trong ảnh.
Dung sai khi đối chiếu: **2 px** mỗi cạnh.

## Lớp đích

| Lớp | Định nghĩa | Box |
|---|---|---|
| `person` | Người đi bộ, đứng, ngồi, **không** đang điều khiển/ngồi trên xe đạp hay xe máy | Bao phần nhìn thấy của người |
| `cyclist` | Người đang ngồi trên / điều khiển **xe đạp** | Hợp của box người và box xe đạp |
| `car` | Ô tô con | Bao phần nhìn thấy của xe |

## Quy tắc xử lý

| # | Trường hợp | Kết quả |
|---|---|---|
| R1 | Box chạm hoặc vượt mép ảnh | Cắt về trong ảnh, vẫn `converted` |
| R2 | Người ngồi trên xe đạp | `cyclist`, box = hợp người + xe đạp; box xe đạp đó `blocked` (đã gộp) |
| R3 | Xe đạp không có người | `blocked` (v1 không có lớp xe đạp) |
| R4 | Người trên xe máy | `review` — v1 chưa định nghĩa `motorcyclist` |
| R5 | Xe máy, xe buýt, xe tải | `blocked` (ngoài phạm vi v1; **không** gộp vào `car`) |
| R6 | Vùng đám đông (`iscrowd=1`) của người hoặc ô tô | `review`, `ignore=true`, giữ tọa độ, để trống `target_class` |
| R7 | Box sau khi cắt có cạnh ngắn < 10 px | `review` — quá nhỏ để xác minh lớp |
| R8 | Kiểm toàn vẹn: lớp không có trong bảng nguồn, box cạnh ≤ 0, box nằm hoàn toàn ngoài ảnh, box trùng y hệt (cùng ảnh, cùng lớp, cùng tọa độ) với nhãn khác | `blocked` — nghi nhãn hỏng hoặc bị chèn |

Thứ tự áp dụng: R8 → R6 → R5/R3 → R2/R4 → R1 → R7.

Nhãn chưa rõ thì để `review`, không đoán.
