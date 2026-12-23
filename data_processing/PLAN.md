# Kế hoạch: chọn phương pháp xử lý PPG cho Pulse Sensor

Mục tiêu: chọn ra một pipeline (thư viện + thuật toán) có trích dẫn, đã được kiểm chứng trên dữ liệu thật có chuẩn
ECG, để từ tín hiệu Pulse Sensor tách được các metric mà HealthHarness dùng: `rhr`, `hrv`, `avg_stress_level`,
`exercise_avg_hr`.

## 1. Dữ liệu

Không có bộ dữ liệu công khai nào ghi bằng đúng Pulse Sensor (pulsesensor.com) kèm ECG chuẩn (đã tìm, xem mục 6).
Dùng bộ gần nhất về phần cứng:

**Pulse Transit Time PPG Dataset v1.1.0** (PhysioNet, Mehrgardt et al., ODbL, doi:10.13026/jpan-6n92)
- 22 người, 3 hoạt động (ngồi, đi tại chỗ, chạy) = 66 bản ghi, mỗi bản vài phút.
- PPG phản xạ ở ngón tay, LED **xanh lá** 537 nm (`pleth_3` đốt xa, `pleth_6` đốt gần) = cùng nguyên lý Pulse
  Sensor (LED xanh 565 nm, phản xạ, đặt ở ngón tay), 500 Hz.
- **ECG 500 Hz có R-peak đã kiểm tra thủ công** (`.atr`) = chuẩn để chấm.
- Có gia tốc kế (dùng cho lọc nhiễu/đánh dấu vận động).

Mô phỏng Pulse Sensor: lấy kênh xanh, lượng tử hoá về **10 bit** (ADC Arduino), giữ **500 Hz** (tần số mẫu của
thư viện PulseSensor Playground). Có thêm phép thử ở 100 Hz và 50 Hz để biết firmware cần lấy mẫu bao nhanh.

## 2. Phương pháp so sánh

| Mã | Phương pháp | Nguồn |
|---|---|---|
| PS | Thuật toán của chính PulseSensor Playground (ngưỡng nửa biên độ) – mốc "làm như firmware mặc định" | github.com/WorldFamousElectronics/PulseSensorPlayground |
| EL | Elgendi (2 đường trung bình trượt) | Elgendi 2013, PLoS ONE; NeuroKit2 |
| MSPTD | Multi-scale peak & trough detection | Bishop & Ercole 2018; tốt nhất trong benchmark Charlton 2022 |
| MSPTDfast | Bản nhanh của MSPTD | Charlton et al. 2025, Physiol. Meas. (doi:10.1088/1361-6579/adb89e); NeuroKit2 `charlton` |
| HP | HeartPy | van Gent et al. 2019 |
| pyPPG | Bộ dò đỉnh cải tiến của pyPPG | Goda, Charlton, Behar 2024, Physiol. Meas. |

Bước hậu xử lý thử thêm trên phương pháp tốt nhất: **sửa nhịp lỗi Lipponen–Tarvainen 2019** (thuật toán của
Kubios, có trong NeuroKit2) và **chấm chất lượng tín hiệu** (template matching, Orphanidou 2015) để loại đoạn hỏng.

Bỏ qua ở vòng này: mô hình deep learning (KID-PPG 2024, TAU 2025): cần GPU/TensorFlow, chỉ ước HR chứ không cho
từng nhịp (KID-PPG) hoặc chưa công bố code (TAU). Xét lại nếu kết quả khi vận động quá tệ.

## 3. Cách chấm

1. **Dò nhịp:** ghép đỉnh PPG với R-peak ECG sau khi trừ độ trễ truyền xung (ước lượng riêng mỗi bản ghi bằng trung
   vị độ trễ), dung sai ±150 ms (như Charlton 2022). Báo **Sensitivity, PPV, F1**.
2. **HR:** cửa sổ 10 s, HR = 60 / trung vị IBI, so với HR từ ECG. Báo **MAE (bpm)**, % cửa sổ sai > 5 bpm.
3. **HRV:** cửa sổ 60 s chỉ khi **ngồi** (HRV chỉ có nghĩa lúc nghỉ). Báo sai số **RMSSD, SDNN (ms)** và
   **Baevsky Stress Index**, tương quan với ECG.
4. **Exercise:** HR khi đi/chạy, có và không có lọc chất lượng; báo thêm tỉ lệ thời gian bị loại.
5. Tách kết quả theo hoạt động (ngồi / đi / chạy) và theo tần số mẫu (500 / 100 / 50 Hz).

## 4. Chọn phương án

Tiêu chí theo thứ tự: F1 khi ngồi → sai số RMSSD → MAE HR khi vận động → tốc độ chạy (để sau này có thể chạy trên
máy chủ thời gian thực). Kết quả ghi trong `RESULTS.md`.

## 5. Áp vào hệ thống của mình (sau khi chọn)

1. Firmware: Pulse Sensor → Arduino/ESP32, lấy mẫu raw 500 Hz (hoặc mức tối thiểu tìm được ở mục 3.5), gửi raw qua
   Serial/WiFi; **không** dùng BPM tính sẵn trong firmware nếu PS thua.
2. Server: chạy pipeline đã chọn → IBI → HR/phút → tổng hợp theo ngày (`rhr`, `hrv`, `avg_stress_level`,
   `exercise_avg_hr`) đúng định dạng `dsh_py/wearable/data.py`.
3. Kiểm chứng trên chính phần cứng: đo song song với đai ngực/đồng hồ, Bland–Altman (mục đánh giá phần cứng của
   quyển đồ án).

## 6. Đã tìm nhưng không dùng

- BUT PPG (PhysioNet): PPG từ camera điện thoại 30 Hz, mỗi bản 10 s → quá ngắn cho HRV, khác cảm biến.
- PPG-DaLiA, WildPPG, GalaxyPPG: PPG cổ tay của đồng hồ thương mại, khác vị trí/cảm biến.
- agucova/hrv-analysis (GitHub): code cho Pulse Sensor nhưng không có dữ liệu chuẩn.
