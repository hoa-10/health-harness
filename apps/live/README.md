# HealthHarness live

Hai mạch ESP32 gửi tín hiệu thô → server tính 1 hàng/phút → Supabase → chat trên điện thoại (chữ tự do + biểu đồ).

## Chạy thử trên máy
```
uv venv --python 3.12 apps/live/.venv
uv pip install --python apps/live/.venv/Scripts/python.exe -r apps/live/requirements.txt
```
Đặt biến môi trường `LIVE_PROVIDER=google`, `GOOGLE_THINKING=off`, `MAX_LATE_MIN=60` rồi chạy
`apps/live/.venv/Scripts/python apps/live/server.py`. Ở cửa sổ khác:
```
.venv/Scripts/python apps/live/replay.py C:/duong-dan/file_thu.csv
```
Mở http://127.0.0.1:8765. Mỗi phút dữ liệu tính mất khoảng 2–3 giây. File thu cần dài hơn 1 phút.
File mẫu: `data_processing/make_demo_session.py s1` (người thật trong bộ PTT public, không phải người dùng).

## Đưa lên cloud miễn phí
1. **Supabase**: tạo project, chạy `supabase.sql` trong SQL Editor, lấy Project URL và **secret key** (không dùng public key).
2. **GitHub**: đẩy repo lên, kiểm tra `.env` không nằm trong đó.
3. **Render**: New → Blueprint → chọn repo (đọc `render.yaml`), điền các biến được hỏi. `DEVICE_KEY` (cho ESP32) được
   tạo sẵn trong mục Environment. Trang chat không có mã: ai có link đều xem được dữ liệu và hỏi được.
4. Gói free ngủ sau 15 phút không có truy cập: khi ESP32 không gửi, đặt một dịch vụ ping gọi `/health` mỗi 10 phút.

## Giới hạn hiện tại
- Một người dùng. Thêm người: ánh xạ mỗi `DEVICE_KEY` sang một `user_id` (bảng đã có cột này).
- Mỗi câu hỏi độc lập, chưa nhớ câu trước.
- Dữ liệu thô chỉ ở trong RAM; server khởi động lại thì mất tối đa vài phút gần nhất.
- Ngã được ghi theo phút; chưa có cảnh báo tức thời.
- Firmware hiện gửi Bluetooth; để dùng `/ingest` cần sửa sang WiFi + NTP (định dạng ở đầu `server.py`).
