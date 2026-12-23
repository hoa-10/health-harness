# Kiểm chứng 16 cột mỗi phút (`session.py`)

Chạy: `.venv/Scripts/python validate_session.py` → `results/session_minutes.csv` (1.240 phút) + bảng dưới.
Tự kiểm tra công thức: `.venv/Scripts/python session.py`.

## Dữ liệu

| Bộ | Cảm biến (cùng một người, cùng lúc) | Hoạt động | Chuẩn |
|---|---|---|---|
| **Wrist PPG During Exercise** (PhysioNet, Jarchi & Casson 2017, doi:10.13026/C2PQ1X) | PPG cổ tay + **IMU 9 trục** (gia tốc, gyro, từ kế), 256 Hz | đi, chạy, đạp xe nhẹ/nặng · 8 người, 101 phút | ECG ngực, R-peak |
| **Pulse Transit Time PPG** (PhysioNet, Mehrgardt et al. 2022) | PPG ngón tay + IMU 6 trục, 500 Hz | ngồi, đi, chạy · 22 người, 529 phút | ECG, R-peak kiểm tra tay |

PPG của cả hai được chuyển về dạng Pulse Sensor (10 bit, lọc 0,5–4 Hz). Không bộ công khai nào có đủ PPG + IMU 9 trục
+ đoạn nghỉ + té ngã; bộ PTT bù phần nghỉ (HRV), té ngã cần bộ riêng.

## Kết quả từng cột

| # | Cột | Kết quả | Kết luận |
|---|---|---|---|
| 1 | `time` | — | — |
| 2 | `activity` | đầu vào từ model HAR của bạn | kiểm chứng ở model HAR |
| 3 | `hr_mean` | MAE **0,5** bpm (ngồi, đi), **0,7** (chạy); có giá trị 96 % phút ngồi, 62–80 % phút vận động | ✅ |
| 4 | `hr_min` | MAE 0,6–1,2 bpm | ✅ |
| 5 | `hr_max` | MAE 1,0–1,3 bpm | ✅ |
| 6 | `pct_hrmax` | sai do HR 0,3–0,4 điểm %; HRmax theo tuổi là ước lượng (Tanaka: SD ≈ 7–11 bpm) | ✅ phần đo / ⚠️ phần công thức |
| 7 | `rmssd` | trung vị sai 2,4 ms, **r = 0,96**, bias +2,5 ± 6,9 ms (RMSSD chuẩn 28 ms); 61 % phút ngồi qua cổng | ✅ |
| 8 | `sdnn` | trung vị sai 1,0 ms, **r = 1,00**, LoA ±3,1 ms | ✅ |
| 9 | `stress_si` | trung vị sai 0,4, **r = 1,00** | ✅ |
| 13 | `mets` | tra bảng Ainsworth 2011 theo nhãn | ⚠️ không có máy đo khí thở để kiểm chứng |
| 14 | `kcal` | MET × 3,5 × kg / 200 (ACSM) | ⚠️ như trên; y văn: sai ~15–25 % |
| 15 | `enmo` | ngồi 0,4 mg · đi 61–67 · chạy 80–243; **AUC nghỉ vs đi/chạy = 1,00** | ✅ |
| 16 | `active_seconds` | ngồi 0 s · đi 43 s · chạy 40–59 s; AUC 0,998 | ✅ |
| 17 | `acc_peak` | ngồi 1,0 g · đi 1,4–1,7 · chạy 1,7–2,3 g | ✅ đúng thứ tự; ngưỡng té ngã kiểm ở module té ngã |
| 18 | `fall` | đầu vào từ module té ngã | ⏳ cần bộ dữ liệu té ngã |
| 19 | `ppg_quality` | tương quan với sai số HR: ρ = −0,47 (PTT); cổ tay khi vận động q ≤ 0,85 → **loại 100 %** phút, đúng vì chưa lọc thì sai 11–33 bpm | ✅ |

(Số # theo bảng chốt; cột 10 `resp_rate`, 11 `steps`, 12 `distance_m` đã bỏ.)

## Phát hiện quan trọng

1. **PPG cổ tay khi vận động không dùng được**: bộ dò bắt nhầm nhịp bước chân (ECG 57 bpm → PPG ~100 bpm). Cổng
   chất lượng loại hết các phút này → HR để trống thay vì sai. Với Pulse Sensor: **đặt ở ngón tay**, giữ tay yên khi
   cần số HR lúc vận động.
2. **IMU cổ tay không thấy đạp xe**: `active_seconds` gần 0 khi đạp xe (tay đặt trên ghi-đông). `mets`/`kcal` vẫn
   đúng nhờ lấy theo nhãn HAR, nhưng `enmo` sẽ báo "ít vận động" → ghi chú cho agent.
3. HRV theo phút qua cổng chất lượng **tốt hơn** benchmark trước (r 0,96 so với 0,86) vì cổng xét cả phút (`min`),
   đổi lại chỉ 61 % phút nghỉ có giá trị → phiên đo nên có ≥ 5 phút ngồi yên.
4. Gyro và từ kế không cần cho 16 cột; chúng phục vụ model HAR và té ngã.

## Còn lại trước khi dùng dữ liệu thật

- `fall`: kiểm trên bộ té ngã (ví dụ SisFall / UP-Fall) bằng module của bạn.
- Đo song song Pulse Sensor + đai Polar H10 trên chính thiết bị (5–10 phiên) và chạy lại phần 1–2 của script này.

## Tần số lấy mẫu PPG và đỉnh bị cắt (`interp_test.py`)

RMSSD theo phút so với ECG, 22 bản ghi ngồi PTT, cùng cổng chất lượng. "hybrid" = nội suy lên 500 Hz trước khi bắt
đỉnh + đỉnh chạm trần ADC lấy giữa đoạn phẳng (nay là mặc định trong `session.ppg_beats`).

| Tín hiệu | Tần số | Không nội suy | Hybrid (trung vị sai / LoA / r) | Phút giữ lại |
|---|---|---|---|---|
| sạch | 500 Hz | 2,4 ms / ±6,9 / 0,96 | 2,4 / ±6,9 / 0,96 | 61 % |
| sạch | 100 Hz | 3,1 / ±7,0 / 0,96 | 2,4 / ±6,7 / 0,96 | 61 % |
| sạch | **50 Hz** | 4,9 / ±7,3 / 0,95 | **2,3 / ±5,4 / 0,97** | 62 % |
| đỉnh cắt 9 % | 100 Hz | 6,0 / ±9,4 / 0,94 | 2,4 / ±5,9 / 0,97 | 35 % |
| đỉnh cắt 9 % | **50 Hz** | 7,8 / ±9,4 / 0,93 | **3,1 / ±6,2 / 0,97** | 35 % |

→ **Mạch tay giữ 50 Hz được**, không cần nạp lại vì HRV. Đỉnh bị cắt không làm sai số tăng nhiều nữa nhưng làm
**mất gần nửa số phút** (cổng chất lượng loại) → cần chỉnh lực ép để hết chạm trần.

## Bản 5 phút (đã thay bằng bản dưới)

Các mục per-minute ở trên là phiên bản cũ. Nay `session.window_rows` ra 17 cột mỗi 5 phút: time, activity
(nhãn nhiều nhất từ model HAR), hr_mean/min/max, pct_hrmax, rmssd, sdnn, stress_si, hrv_minutes, mets, kcal
(Keytel 2005, sàn = BMR), enmo, active_seconds, acc_peak, fall (=1 nếu model ngã báo trong 5 phút), ppg_quality.
HRV chỉ dùng RR sạch (q ≥ 0,9) và đứng yên (ENMO ≤ 45 mg), cần ≥ 3 phút như vậy trong cửa sổ.
Kiểm chứng: mỗi người PTT nối sit + walk + run thành 1 phiên ~24 phút → 90 cửa sổ, gồm cả cửa sổ lẫn nghỉ/vận động.

| Cột | Kết quả so với ECG |
|---|---|
| hr_mean | MAE 0,8 (ngồi) · 1,1 (đi) · 0,9–1,4 (chạy) · 2,0 (cửa sổ lẫn) bpm; có giá trị 78–100 % cửa sổ |
| rmssd | 39/90 cửa sổ có giá trị; trung vị sai 2,9 ms, LoA ±9,4, r 0,92 |
| sdnn / stress_si | trung vị sai 1,2 ms / 0,21; r 0,93 / 0,97 |
| mets / kcal | không kiểm chứng được (không có calorimetry) |
| wrist dataset | HR 0 % (PPG cổ tay khi vận động bị cổng chất lượng loại, như trước) |

Ngưỡng 3 phút: với ≥ 1 phút yên thì RMSSD sai trung vị 4,8 ms (LoA ±14); các đoạn yên 1–2 phút chen giữa
vận động sai ~10 ms.

## Bản hiện hành: 1 hàng / phút, HRV nhìn lại 5 phút (`session.minute_rows`, `validate_session.py`)

Mỗi phút: time, activity (nhãn nhiều nhất), `<nhãn>_s` (số giây mỗi nhãn, tự tạo theo nhãn có trong file),
hr_mean/min/max, pct_hrmax, rmssd/sdnn/stress_si (5 phút gần nhất, cần ≥ 3 phút RR sạch + yên), hrv_minutes,
mets, kcal (Keytel 2005, sàn BMR), enmo, active_seconds, acc_peak, fall (số lần ngã bắt đầu trong phút), ppg_quality.
Không phép tính nào dùng nhãn. Kiểm chứng: PTT mỗi người sit + walk + run nối thành 1 phiên ~24 phút, 530 phút.

| Cột | Kết quả so với ECG |
|---|---|
| hr_mean | MAE 0,4 (ngồi) · 0,6 (đi, chạy) · 1,4–2,0 (phút chuyển hoạt động) bpm; có giá trị 92 % (ngồi), 60–82 % (vận động) |
| rmssd | 152/530 phút có giá trị; trung vị sai 3,6 ms, LoA ±10,7, r 0,90 |
| sdnn / stress_si | trung vị sai 1,2 ms / 0,26; r 0,95 / 0,95 |
| mets / kcal | không kiểm chứng được (không có calorimetry) |

## Chạy thật: 50 Hz, mỗi phút chỉ tính từ 5 phút gần nhất (`rolling_check.py`)

8 người PTT (s1, s10–s16), ngồi + đi + chạy, 192 phút, PPG và IMU đều hạ xuống 50 Hz như thiết bị. Bảng trên là ở 500 Hz.

| Cột | Tính cả phiên | Cuốn chiếu 5 phút |
|---|---|---|
| hr_mean | MAE 0,52 bpm, 121 phút | MAE 0,58 bpm, 129 phút |
| rmssd | trung vị sai 5,2 ms, LoA ±15,5, r 0,39, 54 phút | trung vị sai 5,5 ms, LoA ±21,5, r 0,55, 58 phút |
| stress_si | trung vị sai 0,34, r 0,83 | trung vị sai 0,40, r 0,88 |

- Cuốn chiếu không làm kém đi đáng kể. Trên đúng 8 người này, 500 Hz cũng chỉ đạt r 0,52 (trung vị sai 5,1 ms): HRV của họ
  nằm trong khoảng hẹp 16–39 ms nên r thấp hơn con số 0,90 của 22 người.
- RMSSD có thể sai lớn ở một số người: s11 ra ~80 ms trong khi ECG ~38 ms; phút đang đi bộ sai trung vị 14,5 ms (ngồi 5,1).
  Chỉ báo HRV khi phút đó yên (active_seconds ≤ 5) không cải thiện rõ (5,4 ms) nên không thêm.
- Nên dùng RMSSD để xem xu hướng của cùng một người, không coi chênh lệch dưới ~10 ms là thay đổi thật.
