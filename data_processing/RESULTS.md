# Kết quả: chọn pipeline xử lý PPG cho Pulse Sensor

Chạy lại: `.venv/Scripts/python bench.py` (≈10 phút, 6 tiến trình) → `results/*.csv`; tóm tắt: `bench.py --summary`.
Tự kiểm tra: `bench.py --check`, `pipeline.py`.

## Thiết lập

- **Dữ liệu:** PhysioNet Pulse Transit Time PPG v1.1.0 — 22 người × (ngồi, đi tại chỗ, chạy), ~8,5 phút/bản ghi,
  PPG xanh lá phản xạ ở đốt xa ngón trỏ (`pleth_3`), **chuẩn = R-peak ECG đã kiểm tra thủ công**.
  Không có bộ công khai nào ghi bằng đúng Pulse Sensor + ECG (xem PLAN.md §6).
- **Mô phỏng Pulse Sensor:** đảo dấu, lọc analog 0,5–4 Hz bậc 1 (giả định; hãng không công bố giá trị linh kiện),
  10 bit quanh 512, thử ở 500 / 100 / 50 Hz.
- **Phương pháp:** PulseSensor Playground (thuật toán của firmware hãng, viết lại từ `PulseSensor.cpp`), Elgendi
  2013, MSPTDfast (Charlton et al. 2025), HeartPy (van Gent 2019), pyPPG (Goda et al. 2024). MSPTD gốc bị bỏ: 39 s
  xử lý cho 1 phút tín hiệu ở 500 Hz; MSPTDfast là bản kế nhiệm có F1 tương đương.
- **Chấm:** ghép nhịp ±150 ms sau khi trừ độ trễ truyền xung; HR cửa sổ 10 s; HRV cửa sổ 60 s khi ngồi (176 cửa sổ).

## 1. Dò nhịp (F1 %, 500 Hz)

| Phương pháp | Ngồi | Đi | Chạy | Thời gian (66 bản ghi) |
|---|---|---|---|---|
| PulseSensor (firmware) | 93,7 | 79,8 | 85,2 | 5 s |
| **Elgendi** | **98,9** | **90,7** | **94,6** | **3 s** |
| MSPTDfast | 98,6 | 90,0 | 94,2 | 12 s |
| HeartPy | 98,6 | 89,9 | 93,9 | 30 s |
| pyPPG | 98,3 | 88,8 | 92,5 | 31 s |

## 2. Nhịp tim (MAE bpm, cửa sổ 10 s, 500 Hz)

| Phương pháp | Ngồi | Đi | Chạy | Đi/chạy, chỉ giữ cửa sổ chất lượng ≥ 0,9 |
|---|---|---|---|---|
| PulseSensor (firmware) | 2,6 | 10,7 | 8,2 | 1,2 / 1,5 (giữ 36 % / 50 %) |
| **Elgendi** | **0,8** | **2,9** | **1,9** | **1,0 / 1,2 (giữ 62 % / 78 %)** |
| MSPTDfast | 1,0 | 6,3 | 3,7 | 1,3 / 2,3 |
| HeartPy | 0,9 | 3,8 | 2,7 | 1,0 / 1,1 |
| pyPPG | 0,9 | 6,1 | 5,8 | 1,5 / 0,8 |

Elgendi tốt hơn HeartPy có ý nghĩa khi vận động (Wilcoxon cặp: đi p = 0,035, chạy p = 0,002).

## 3. HRV và stress khi ngồi (cửa sổ 60 s, 500 Hz, RMSSD chuẩn trung vị 31,3 ms)

| Pipeline | Giữ lại | RMSSD trung vị sai số (ms) | RMSSD MAE (ms) | Bland–Altman bias ± LoA (ms) | r RMSSD | r Stress index |
|---|---|---|---|---|---|---|
| PulseSensor (firmware) | 94 % | 18,2 | 232 | 232 ± 848 | 0,16 | 0,80 |
| Elgendi | 100 % | 4,2 | 25,5 | 25 ± 115 | 0,39 | 0,97 |
| HeartPy | 100 % | 3,0 | 75,0 | 74 ± 527 | 0,25 | 0,95 |
| HeartPy + Kubios + q ≥ 0,9 | 84 % | **2,1** | 6,6 | 5,9 ± 41 | 0,60 | 0,99 |
| **Elgendi + Kubios + q ≥ 0,9** | **86 %** | 3,1 | **5,6** | **5,2 ± 17** | **0,86** | **0,99** |

- HeartPy có sai số **trung vị** nhỏ nhất (p = 0,002) nhưng thỉnh thoảng sai rất lớn (LoA ±41 ms); Elgendi + Kubios +
  lọc chất lượng ổn định nhất (LoA ±17 ms) → chọn cái ổn định, vì một số HRV sai lệch 300 ms đưa vào HealthHarness sẽ
  thành một "phát hiện" sai.
- PPG cho RMSSD cao hơn ECG ~5 ms (bias dương): đúng với y văn (pulse-rate variability > HRV do dao động thời gian
  truyền xung). Nên ghi rõ metric là *PRV ước lượng từ PPG*.
- Bước sửa nhịp Kubios và bước lọc chất lượng là hai thứ quan trọng nhất: r RMSSD 0,39 → 0,86.

## 4. Tần số lấy mẫu

| | 500 Hz | 100 Hz | 50 Hz |
|---|---|---|---|
| HR ngồi, Elgendi (MAE bpm) | 0,8 | 0,8 | 1,0 |
| RMSSD Elgendi (trung vị sai số ms) | 4,2 | 5,2 | 7,6 |
| RMSSD HeartPy (trung vị sai số ms) | 3,0 | 3,7 | 6,6 |

HR đủ ở 100 Hz; HRV cần độ phân giải thời gian → **lấy mẫu 500 Hz** (ESP32/Arduino làm được dễ dàng).

## Phương án chọn

```
Pulse Sensor ──ADC 10 bit, 500 Hz, gửi RAW (không dùng BPM của firmware)──► server
  └─ pipeline.py:  NeuroKit2 ppg_clean(elgendi) → ppg_findpeaks(elgendi)
                   → signal_fixpeaks(kubios) → ppg_quality(templatematch), bỏ cửa sổ < 0,9
                   → HR, RMSSD, Baevsky stress index theo cửa sổ 60 s
```

| Metric HealthHarness | Cách lấy | Độ tin cậy (bench) |
|---|---|---|
| `rhr` | trung vị HR của phiên đo nghỉ (ví dụ 5 phút buổi sáng) | MAE 0,8 bpm |
| `hrv` | trung vị RMSSD các cửa sổ 60 s đạt chất lượng, phiên nghỉ | sai số trung vị 3 ms, r = 0,86 |
| `avg_stress_level` | Baevsky stress index (dạng Kubios), phiên nghỉ | r = 0,99 với ECG |
| `exercise_avg_hr` | HR khi tập, chỉ cửa sổ chất lượng ≥ 0,9 | MAE 1,0–1,2 bpm, giữ 62–78 % thời gian |

Lưu ý `avg_stress_level` trong WearableQA là điểm 0–100 kiểu Garmin; Baevsky SI là thang khác → ghi rõ đơn vị, không
trộn hai thang.

## Giới hạn (ghi vào quyển đồ án)

1. Dữ liệu là cảm biến MAX30101 trong kẹp ngón tay có kiểm soát lực ép, đã mô phỏng về dạng Pulse Sensor; Pulse
   Sensor thật (giữ bằng tay/dây quấn) sẽ nhiễu hơn → **bắt buộc kiểm chứng lại trên phần cứng của mình** với đai
   Polar H10 (cùng cách chấm: F1, MAE, Bland–Altman).
2. Bộ lọc analog của Pulse Sensor là giả định (0,5–4 Hz).
3. 22 người khoẻ mạnh, chưa có người bệnh tim/loạn nhịp.

## Tài liệu

- Mehrgardt et al., Pulse Transit Time PPG Dataset v1.1.0, PhysioNet 2022, doi:10.13026/jpan-6n92
- Elgendi et al., PLoS ONE 2013 (bộ dò Elgendi)
- Charlton et al., *The MSPTDfast photoplethysmography beat detection algorithm*, Physiol. Meas. 2025, doi:10.1088/1361-6579/adb89e
- Charlton et al., *Detecting beats in the photoplethysmogram: benchmarking open-source algorithms*, Physiol. Meas. 2022
- Goda, Charlton, Behar, *pyPPG*, Physiol. Meas. 2024, doi:10.1088/1361-6579/ad33a2
- van Gent et al., HeartPy, J. Open Research Software 2019
- Makowski et al., NeuroKit2, Behavior Research Methods 2021
- Lipponen & Tarvainen, J. Med. Eng. Technol. 2019 (sửa nhịp Kubios)
- Orphanidou et al., IEEE JBHI 2015 (chất lượng template matching)
- Baevsky & Chernikova, Cardiometry 2017 (stress index)
- Bland & Altman, Lancet 1986
