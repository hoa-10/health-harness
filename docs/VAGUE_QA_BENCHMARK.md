# Vague-QA: bộ câu hỏi mơ hồ dựng trên dữ liệu WearableQA

Tài liệu bàn giao: giới thiệu dữ liệu gốc, bài toán, mục tiêu của bộ câu hỏi, và **quy trình soạn từng câu** đủ chi tiết để một agent khác làm tiếp đúng cách.

Trạng thái hiện tại: **xong user 1–7 (140 câu)**. Việc tiếp theo là user 8.

---

## 1. Dữ liệu gốc: WearableQA

- Paper: *WearableQA: A Benchmark for Health Reasoning over Real-World Wearable Data* (Meta, arXiv 2609.05405). Dữ liệu: `data/wearableqa_test.parquet`.
- **4.084 câu trắc nghiệm, mỗi câu 10 lựa chọn (A–J)**, chia 16 loại câu, theo 2 trục: data / health và single / cross.
- **200 user thật.** Mỗi câu **nhúng sẵn dữ liệu của một user** dưới dạng văn bản:
  ```
  === USER PROFILE ===            Age, Sex, BMI, Ethnicity
  === SENSOR DATA (row: one line per day) ===
  2025-05-29: Active Cal=10.0, Stress=64.0, ..., RHR=64.0      (tối đa ~500 ngày, mỗi dòng 1 ngày)
  === BLOOD BIOMARKER PANEL ===   hgba1c, glu, hdl, ...          (một số câu)
  === COHORT REFERENCE ===        phân vị quần thể cho 5 chỉ số   (một số câu)
  === QUESTION ===  /  === OPTIONS ===
  ```
- 16 chỉ số theo ngày (tên cột chuẩn trong dự án): `steps, active_burn, bmr_burn, exercise_count, exercise_hours, exercise_mets, exercise_avg_hr, sleep_duration, sleep_efficiency, deep_percentage, rem_percentage, bed_time_std, rhr, hrv, avg_stress_level, vo2max`. Không có dữ liệu trong ngày; đơn vị nhỏ nhất là **1 giá trị/ngày**.
- Câu hỏi của WearableQA **luôn nói sẵn** chỉ số và khoảng thời gian, ví dụ *"Across this user's most recent 28-day window, what does the avg_stress_level trajectory look like?"*. "Window" là 28 ngày cuối của phần dữ liệu đưa vào câu.

## 2. Bài toán

Ứng dụng của tác giả: dữ liệu từ thiết bị đeo (ESP32) được gộp thành bảng theo ngày giống WearableQA, và một **agent** trả lời câu hỏi của người dùng. Người dùng thật **không hỏi như WearableQA**. Họ hỏi mơ hồ: *"Dạo này tim tôi có ổn không?"*, *"Tuần trước tôi ngủ có tệ không?"*, *"Hôm Valentine tôi đi bao nhiêu bước?"*. Agent phải **tự suy ra truy vấn**, gồm chỉ số nào, khoảng ngày nào, phép tính gì, rồi **tự lấy đúng đoạn dữ liệu** bằng tool và trả lời.

WearableQA không đo được khả năng này, vì dữ liệu và khoảng thời gian đã được đưa sẵn trong câu.

## 3. Mục tiêu: bộ câu hỏi con "Vague-QA"

- **Khoảng 200 câu, khoảng 20 câu/user** (user 1, 2, 3, … đến khi đủ). Câu trắc nghiệm theo kiểu WearableQA.
- **Một câu chỉ gồm `user_id`, `today`, câu hỏi và các lựa chọn. KHÔNG kèm dữ liệu.** Agent phải tự lấy dữ liệu của user đó từ kho `data/wearable_users/`, và chỉ thấy các ngày `<= today`.
- **5 loại câu hỏi**, mỗi user 20 câu, chia gần đều: **5 giá trị, 4 thời điểm, 4 đếm, 4 so sánh, 3 xu hướng**.

| Loại | Người dùng muốn biết | Ví dụ |
|---|---|---|
| `value` | Bao nhiêu? | "Hôm qua tôi đi được bao nhiêu bước?" |
| `when` | Hôm nào? | "Tháng trước đêm nào tôi ngủ ít nhất?" |
| `count` | Có không / mấy hôm? | "Tháng này có mấy hôm tôi đi chưa được 4.000 bước?" |
| `compare` | So với khoảng khác của chính mình (**không** so với người khác) | "Tháng này tôi đi bộ nhiều hơn hay ít hơn tháng trước?" |
| `trend` | Đang tăng hay giảm? | "Từ tháng 12 tới giờ tôi đi bộ nhiều lên hay ít đi?" |

- Mục đích đo: (1) agent có lấy **đúng chỉ số và đúng khoảng ngày** không, chấm bằng `gold_query`: Metric F1 và Time IoU giữa tham số lệnh gọi tool của agent và truy vấn đúng; (2) đáp án có đúng không.
- Ngôn ngữ: câu hỏi tiếng Việt (`question`), kèm bản tiếng Anh (`question_en`).

## 4. Bước 1 (đã xong): tách dữ liệu của 200 user

Script: `scripts/build_user_timelines.py`. Output: `data/wearable_users/`.

| File | Nội dung |
|---|---|
| `daily.parquet` | **File chính.** `user_id, date` + 16 cột chỉ số (trống = ngày đó không đo) |
| `users.jsonl` | Mỗi user: profile, các lần lấy máu theo thời gian, ngày đầu và cuối, số ngày có dữ liệu theo từng chỉ số |
| `daily_csv/user_NNN.csv` | Cùng nội dung với parquet, mỗi user một file (dùng để xem và để kiểm tra độc lập) |
| `cohort_reference.json`, `README.md` | Phân vị quần thể; mô tả và các kiểm tra |

Đã kiểm chứng: `pop_user_k` và `Lit_user_k` là **cùng một người**. Gộp các câu của một user lại **không có xung đột giá trị nào**. Dựng lại dữ liệu của từng câu trong số 4.084 câu từ bảng đã gộp thì khớp 100%. Script kiểm tra độc lập (1.357.136 giá trị) đạt toàn bộ.

**Đặc điểm dữ liệu cần nhớ khi soạn câu:**
- Mỗi user là **vài đoạn dữ liệu rời nhau**, có thể từ 2021 tới 2025, giữa các đoạn có khoảng trống lớn. Chỉ soạn câu trong **đoạn dày** (thường là ~500 ngày cuối).
- NaN nghĩa là không câu nào có giá trị đó. Lý do có thể là thiết bị không đo (HRV chỉ có ở 14% số ngày), hôm đó không đeo, **hoặc câu gốc không đưa chỉ số đó vào**.
- Dữ liệu gốc có điểm lạ, giữ nguyên, nhưng **tránh hỏi vào**:
  - `bed_time_std = 0` vào những đêm không có dữ liệu ngủ;
  - `exercise_count = 0` có mặt gần như mọi ngày;
  - giá trị phi lý (ngủ 0h hoặc 23h, METs 252, hàng chục nghìn kcal);
  - ngày cuối của user chỉ có một phần dữ liệu (ví dụ BMR rất thấp);
  - `exercise_hours` để trống vào những ngày không tập, nên tỉ lệ có dữ liệu thấp.
- **Giấc ngủ được ghi theo ngày thức dậy:** đêm 23 rạng sáng 24 được ghi là ngày 24.
- Có user mà dữ liệu **đổi hẳn từ một ngày nào đó** (user 1: từ 14/03/2025 RHR nhảy từ 37 lên 82–110, mất dữ liệu ngủ). Coi như dữ liệu lỗi và không hỏi vào giai đoạn đó.

## 5. Bước 2: quy trình soạn câu cho một user

Script: `scripts/build_vague_qa.py`. Câu hỏi **viết tay** trong danh sách `QUESTIONS`; đáp án do **code tính**. Chạy:
```
uv run --no-project --python 3.13 --with pyarrow --with pandas python scripts/build_vague_qa.py
```
Script tự kiểm tra **toàn bộ** câu của mọi user. Câu nào không đạt thì script dừng và in lý do (`questions to rewrite: ...`). Output gồm `data/vague_qa/user_NNN.jsonl` (từng user, cho máy), `user_NNN.md` (bản dễ đọc), và `data/vague_qa/all_users.jsonl` chứa toàn bộ câu hỏi của tất cả user trong một file.

### 5.1. Phân tích dữ liệu của user trước khi viết

Với user N:
```python
import pandas as pd, json
N = 4
d = pd.read_parquet("data/wearable_users/daily.parquet")
meta = [json.loads(l) for l in open("data/wearable_users/users.jsonl", encoding="utf-8")][N - 1]
u = d[d.user_id == N].set_index("date").drop(columns="user_id"); u.index = pd.to_datetime(u.index)
# 1) các đoạn liền mạch: chọn đoạn dày dài nhất
seg = (u.index.to_series().diff().dt.days.fillna(1) > 1).cumsum()
# 2) theo tháng: số ngày có dữ liệu / trung bình của từng chỉ số -> thấy mùa, thay đổi lớn, chỉ số thiếu
m = u.resample("MS").agg(["count", "mean"])
# 3) min / p5 / median / p95 / max + ngày của từng chỉ số -> các giá trị lạ cần tránh
```
Ghi lại: profile (tuổi, giới, BMI); chỉ số có / không có; đoạn dày; những thay đổi lớn theo tháng (là nguồn câu so sánh và xu hướng tốt); giá trị lạ và ngày của chúng; khoảng trống dữ liệu.

### 5.2. Chọn ngày "hôm nay" (`today`)
- 2 mốc cho mỗi user, khoảng **11–12 câu + 8–9 câu**:
  - mốc A ở gần cuối đoạn dày (tránh ngày cuối nếu ngày đó chỉ có một phần dữ liệu);
  - mốc B ở một giai đoạn có thay đổi rõ, ví dụ mùa đông ít vận động rồi mùa xuân tăng.
- Mốc phải có đủ dữ liệu trước nó cho mọi khoảng được hỏi. Nên ghi lại thứ trong tuần của mốc, vì "tuần này" và "tuần trước" phụ thuộc vào thứ.

### 5.3. Viết một câu = một dict trong `QUESTIONS`
```python
dict(qid="u004_q01", user=4, today="2025-08-20", type="value", metric="steps",
     time="yesterday", op="value", options="exact",
     vi="Hôm qua tôi đi được bao nhiêu bước?", en="How many steps did I take yesterday?"),
```
- `qid`: `uNNN_qMM`, đánh số 01–20 theo thứ tự trong user.
- `time` là cụm thời gian. Code tự sinh **mọi cách hiểu hợp lý** của nó (hàm `readings`):

| `time` | Các cách hiểu (hôm nay = T) |
|---|---|
| `yesterday` | T−1 |
| `this_week` | thứ 2 … T; thứ 2 … T−1 (không tính hôm nay) |
| `last_week` | thứ 2–CN tuần trước; 7 ngày kết thúc T−1; 7 ngày kết thúc T |
| `this_month` | ngày 1 … T; ngày 1 … T−1 |
| `last_month` | tháng lịch trước |
| `lately` ("dạo này", "gần đây") | 7, 14, 28 ngày kết thúc T |
| `past_months` ("mấy tháng gần đây") | 90 ngày; từ đầu tháng của 2 tháng trước |
| `day:YYYY-MM-DD`, `month:YYYY-MM` | đúng ngày / đúng tháng |
| `range:a..b\|c..d` | tự liệt kê các cách hiểu: "hai tuần nay", "từ mùa xuân" (01/03 hoặc 20/03), "mùa hè", "từ đầu năm" (01/01 hoặc 06/01), … |

- `op`, phép tính trên mỗi cách hiểu:
  - `value`: giá trị một ngày;
  - `mean`;
  - `argmax`, `argmin`: hôm nào lớn / nhỏ nhất;
  - `count`: số ngày thoả `cmp` (`<` hoặc `>`) so với `thr`;
  - `compare`: % thay đổi của trung bình `time` so với `base`;
  - `diff`: chênh lệch tuyệt đối của trung bình, theo đơn vị của chỉ số;
  - `trend`: % thay đổi từ đầu tới cuối khoảng, tính bằng **3 phương pháp** (quý đầu so với quý cuối; 30 ngày đầu so với 30 ngày cuối; hồi quy tuyến tính).
- `options`, cách tạo lựa chọn:
  - `exact`: dãy 10 giá trị cách đều, đáp án ở vị trí ngẫu nhiên;
  - `bins` (`w` = độ rộng khoảng): 10 khoảng liên tiếp nằm trong thang hợp lệ;
  - `signed` (`w`): "cao hơn / thấp hơn khoảng a–b";
  - `dates`: ngày đáp án cùng 9 ngày **sát nút nhất** trong cùng khoảng;
  - `counts`: mọi số đếm có thể có nếu khoảng ≤ 9 ngày, ngược lại là 10 số liên tiếp;
  - `pct`: 7 mức cố định (giảm nhiều / rõ / nhẹ, gần như không đổi, tăng nhẹ / rõ / nhiều).

### 5.4. Tiêu chí "câu nào chắc câu đấy" (code tự kiểm tra)
Một câu chỉ được giữ khi:
1. **Mọi cách hiểu** của cụm thời gian (× mọi cách hiểu của `base`, × 5 cách tính với `trend` (3 theo trung bình, 2 theo trung vị), × **trung bình và trung vị** với `mean`/`compare`/`diff`) cho **cùng một đáp án**. Với `when`, không có hai ngày bằng nhau. Lý do có trung vị: các tool của harness (`baseline_compare`, `compare_periods`) so sánh bằng trung vị. Nếu đáp án chỉ đúng khi tính trung bình thì agent làm đúng quy trình vẫn bị chấm sai. Lần rà soát này đã phải thay 14 câu vì lý do đó.
2. Mỗi khoảng được hỏi có **≥ 70% số ngày có dữ liệu** cho chỉ số đó.
3. Đáp án cách ranh giới giữa các lựa chọn đủ xa: **≥ 20% độ rộng khoảng** với `bins`/`signed`, **≥ 1 điểm %** với `pct`.
4. Lựa chọn không để lộ đáp án: vị trí ngẫu nhiên trong dãy; không vượt thang hợp lệ (`MAX_VALUE`: stress và % tối đa 100, giờ tối đa 24); đếm dùng dãy liên tục.
5. **Chữ cái đáp án cân bằng trên toàn bộ dữ liệu** (script tự làm): câu 7 lựa chọn (%) chỉ dùng được A–G, câu 8 lựa chọn chỉ dùng được A–H, nên mỗi câu nhận chữ cái đang được dùng ít nhất trong số các chữ nó cho phép. Với 80 câu hiện tại, A–J mỗi chữ đúng 8 câu. Thêm user mới vào **cuối** `QUESTIONS` thì đáp án của các user cũ không đổi.

Nếu câu không đạt, **viết lại câu**: đổi khoảng thời gian, đổi chỉ số, dùng `bins` rộng hơn, hoặc đổi `compare` (%) thành `diff` (đơn vị). **Không bao giờ nới tiêu chí** để câu qua được.

### 5.5. Cách làm hiệu quả: thử ứng viên trước khi đưa vào
Viết khoảng 22–25 ứng viên cho user, chạy thử qua chính hàm của script, rồi chỉ đưa vào `QUESTIONS` những câu đạt:
```python
import sys; sys.path.insert(0, "scripts")
import build_vague_qa as b, pandas as pd
from datetime import date
daily = pd.read_parquet(b.DAILY); daily["date"] = pd.to_datetime(daily["date"]).dt.date
UID = 4
for q in CANDIDATES:                                   # list các dict như ở 5.3 (qid, today, metric, time, op, options, ...)
    t = date.fromisoformat(q["today"]); s = b.series(daily, UID, q["metric"], t)
    rs = b.readings(q["time"], t); bs = b.readings(q["base"], t) if "base" in q else [None]
    try:
        ans = []
        for r in rs:
            for x in bs:
                a = b.compute(q, s, r, x); ans += a if isinstance(a, list) else [a]
        texts, gold, _ = b.build_options(q, ans, s, rs)
        print("PASS", q["qid"], texts[gold], ans)
    except ValueError as e:
        print("fail", q["qid"], e)
```
Với `argmax`/`argmin`, in thêm giá trị của ngày đáp án, ngày đứng thứ hai và trung vị của khoảng, để chắc đáp án **không phải giá trị lạ** và **không quá sát ngày đứng thứ hai** (nên cách nhau ≥ ~3%; ví dụ 1.835 so với 1.829 kcal thì bỏ). Nếu ngày đáp án là giá trị cực đoan, mở CSV xem các chỉ số khác của ngày đó có khớp không. Nếu chỉ số mới chưa có trong `UNIT`, thêm vào `UNIT` (và vào `MAX_VALUE` nếu có thang giới hạn).

### 5.6. Sau khi build: kiểm tra độc lập
```
uv run --no-project --python 3.13 --with pandas --with numpy python scripts/verify_vague_qa.py N
```
`scripts/verify_vague_qa.py` **không import** script build. Nó tính lại mọi đáp án từ `daily_csv/user_NNN.csv` theo mọi cách hiểu trong `gold_query`, **đọc nội dung chữ của các lựa chọn**, rồi yêu cầu: lựa chọn đúng chứa mọi giá trị tính được, và không lựa chọn sai nào chứa giá trị đó. Kết quả phải là `ALL CORRECT`.

Script còn liệt kê **giá trị cực đoan** (ngoài phân vị 0.5–99.5 của chính user đó) nằm trong các khoảng được hỏi, và tính lại khi **bỏ các ngày đó đi**:
- `FRAGILE`: đáp án đổi khi bỏ giá trị cực đoan, nên **phải thay câu**. Từ user 13, **câu đếm có tính một ngày cực đoan cũng là lỗi** (trước đây chỉ ghi NOTE); u004_q06, u007_q17, u010_q16 đã được thay vì lý do này. Ví dụ u004 cũ: HRV tháng 7 có một ngày 153ms làm đảo chiều phép so sánh.
- `NOTE ... count includes the extreme days`: ngày cực đoan chính là ngày được đếm. Mở CSV xem ngày đó có thật không (ví dụ 1.000 bước của người ít vận động là thật). Nếu nghi là lỗi thiết bị thì thay câu.
- `NOTE ... answer day itself is an extreme value`: đáp án `when` rơi vào ngày cực đoan. Kiểm tra các chỉ số khác của ngày đó có khớp không (ví dụ 39.000 bước kèm 5h tập là thật; RHR 91 rồi 52, HRV 153 trong 3 ngày là lỗi).
- `BORDER`: câu đếm có giá trị **bằng hoặc cách ngưỡng ≤ 1%** (ví dụ RHR = 77 với câu "trên 77"; ngủ 7.99h với câu "hơn 8 tiếng"). "Trên 77" có thể hiểu là > hoặc ≥, và agent có thể làm tròn, nên đáp án không chắc. Phải **đổi sang một ngưỡng tròn tự nhiên khác**, nằm trong khoảng trống của dữ liệu (lần rà user 1–7 đã phải đổi 11 câu). Đây là lỗi, script trả mã thoát 1.
- `SUSPECT` (thêm sau user 9): bỏ **ngày đeo dở** (dưới 2.500 bước, hoặc không có bước và dưới 100 kcal vận động) và **đêm ghi dở** (dưới 5h hoặc hiệu suất dưới 0.8) rồi tính lại. Từ lần soát lại user 14, **HRV của đêm ghi dở cũng bị coi là nghi ngờ** (HRV đo trong lúc ngủ); luật này bắt thêm u004_q08, u007_q05, u014_q07 (đều là câu đếm HRV), đã thay. Lỗi nếu: đáp án `when` rơi đúng vào ngày/đêm đó; câu đếm có đếm ngày/đêm đó; hoặc đáp án `mean`/`compare`/`diff`/`trend` đổi khi bỏ chúng. Lần chạy đầu trên user 1–9 bắt **12 câu** (u002_q07, u002_q13, u003_q10, u003_q12, u004_q05, u004_q07, u004_q08, u004_q16, u005_q15, u005_q17, u006_q12, u007_q07), đã thay hết. Để tìm câu (mới hoặc thay), dùng `scripts/search_vague_qa.py uid@today@type`: nó chạy cùng các kiểm tra của build trên **cả dữ liệu gốc lẫn dữ liệu đã lọc**, chỉ nhận câu có cùng đáp án ở cả hai.
- `THIN` (thêm khi soát lại user 10): đáp án dạng % (`compare`/`trend`) phải nằm **sâu ≥ 2 điểm** trong lựa chọn đúng (≥ 1 điểm với lựa chọn hẹp "gần như không đổi" −2…2), xét cả số liệu gốc lẫn số liệu đã bỏ ngày/đêm dở. Lần chạy đầu bắt 6 câu: u010_q18 (sau khi lọc chỉ còn cách ngưỡng 1.4 điểm), u004_q13, u005_q08, u007_q11 (0.5 điểm), u008_q18, u008_q20. Cả 6 đã được thay. u004_q13 đổi thành câu so sánh vì xu hướng HRV duy nhất còn lại lên xuống thất thường theo tháng, nên **user 4, 6, 9 có 2 câu xu hướng và 5 câu so sánh**. `scripts/search_vague_qa.py` cũng áp dụng luật này.
- `COVERAGE` (thêm khi soát lại user 12): câu đếm và câu "hôm nào" cần **≥ 80% số ngày** trong khoảng hỏi có dữ liệu (trừ `exercise_hours`, vốn chỉ có ở ngày tập). Tháng thiếu nhiều ngày thì "có mấy ngày…" và "hôm nào… nhất" không chắc, vì ngày thiếu có thể là đáp án. Lần chạy đầu bắt u001_q08, u007_q06 và 4 câu của user 12, đã thay hết. `scripts/search_vague_qa.py` cũng áp dụng luật này.

Kiểm tra tay, vì script chưa làm: các **đêm hoặc ngày được đếm** và **đêm hoặc ngày là đáp án** phải là dữ liệu thật. Đêm ngủ cần có hiệu suất và các pha ngủ hợp lý. **Ngưỡng nhận ra đêm ghi dở phụ thuộc thiết bị**: với user 6, hiệu suất 1.000 là bất thường; với user 7 thì gần như đêm nào cũng ~1.0, nên đêm ghi dở chỉ nhận ra qua thời lượng phi lý (1–2h). Đêm có hiệu suất rất thấp kèm % ngủ sâu gần 0 (user 5, 16/03/2025: 9.78h, hiệu suất 0.652, ngủ sâu 1.3%) cũng không nên để đáp án phụ thuộc vào.

**Bắt buộc: soát thủ công từng câu, không chỉ tin script.** In mỗi câu (lời câu hỏi, 10 lựa chọn, đáp án) cạnh **dữ liệu thô** của đúng khoảng được hỏi (từng ngày nếu ≤ 31 ngày; trung bình và trung vị theo tháng nếu dài hơn), rồi **tự đếm hoặc tự tính lại bằng mắt**. Ngoài việc đáp án có khớp không, phải tự hỏi: các lựa chọn có tự để lộ đáp án không; đơn vị có đúng không; nếu người làm bài dùng trung vị, bỏ hôm nay, hay bỏ ngày bất thường thì đáp án còn đứng không. Lần soát thủ công user 7 đã phát hiện 3 lỗi hệ thống mà script không bắt được (xem mục 7).

Cuối cùng đọc `user_NNN.md` bằng mắt: lời câu hỏi tự nhiên chưa, lựa chọn có vô lý không, đơn vị có đúng không. Với chỉ số để trống vào ngày không có hoạt động (`exercise_hours`), kiểm tra thêm cách hiểu "ô trống = 0".

### 5.7. Quy ước viết câu
- Viết tự nhiên như người dùng thật; đa dạng cách nói ("từ đầu tháng tới giờ", "hồi tháng 6", "hôm Valentine", "mấy tháng gần đây"). Có thể có câu "bẫy" gợi ý sai hướng ("tháng này tôi có đi bộ **ít hơn** không?" trong khi thực tế tăng) để kiểm tra agent đọc dữ liệu thật.
- Câu về giấc ngủ dùng chữ **"đêm"** ở cả câu hỏi lẫn lựa chọn (code tự dùng "đêm" cho `SLEEP_METRICS`).
- Không hỏi so với người khác (cohort); không hỏi về chỉ số user không có.
- Đa dạng chỉ số giữa các câu của một user. **Tối đa 2 câu cho cùng một (chỉ số, khoảng thời gian)**, và 2 câu đó phải khác phép tính. Ba câu cùng hỏi "số bước tháng này" là thừa với một benchmark đo truy xuất.
- Ghi chú ngắn trên mỗi nhóm câu của user: profile, mốc `today`, giá trị lạ cần tránh (xem user 1–3 trong `QUESTIONS`).

## 6. Định dạng một câu (`user_NNN.jsonl`)
```json
{"id": "u002_q09", "user_id": 2, "today": "2025-10-24", "type": "compare",
 "question": "Tháng này tôi có đi bộ ít hơn tháng trước không?", "question_en": "...",
 "options": {"A": "giảm nhẹ (khoảng 2–5%)", "...": "...", "D": "tăng nhiều (hơn 15%)"}, "answer": "D",
 "gold_query": {"metric": "steps", "op": "compare", "ranges": [["2025-10-01","2025-10-24"],["2025-10-01","2025-10-23"]],
                "base": [["2025-09-01","2025-09-30"]]},
 "gold_values": [21.65, 21.94], "distractors": "mutually exclusive % change bins"}
```
**Agent chỉ được thấy** `user_id`, `today` (kèm thứ trong tuần) và `question` / `options`. Các trường `gold_*` dùng để chấm.

## 7. Những lỗi đã gặp và đã chặn (đừng lặp lại)
- Câu "dạo này / tuần trước / mùa xuân" mà các cách hiểu cho đáp án khác nhau, ví dụ "tuần trước hôm nào đi nhiều nhất" ra 15/10 hay 19/10.
- Quên cách hiểu "**không tính hôm nay**" của "tuần này / tháng này": đáp án có thể đổi.
- Mốc thời gian đặt theo dữ liệu thay vì theo ngôn ngữ: "từ năm ngoái" phải bắt đầu 01/01, không phải ngày đầu của đoạn dữ liệu.
- Lựa chọn **lộ đáp án**: đáp án luôn ở giữa dãy, đếm theo dãy cố định rồi chèn đáp án vào, lựa chọn vượt thang ("110–120 điểm stress").
- Xu hướng nhỏ (dưới ~5%) hoặc nhiễu: các phương pháp tính không cùng mức, nên bỏ.
- Đáp án sát ranh giới; khoảng thời gian có ít dữ liệu; `argmax`/`argmin` có hai ngày bằng nhau (RHR là số nguyên nên dễ bằng nhau).
- Đáp án phụ thuộc vào **một ngày lỗi thiết bị** (bắt bằng `FRAGILE` của script kiểm tra). Có các **cụm ngày nghi lỗi** (ví dụ user 4, 10–12/07/2025): không hỏi RHR/HRV vào giai đoạn đó.
- Đáp án `argmax` của HRV rơi vào giá trị phi lý (134ms khi trung vị là 49): bỏ, dù câu đạt kiểm tra.
- **Lựa chọn ± chỉ có một chiều** (cả 10 lựa chọn đều là "thấp hơn…" cho câu "cao hơn hay thấp hơn?") thì lộ đáp án. Giờ dãy lựa chọn ± luôn có cả hai phía của 0.
- **Câu xu hướng chỉ đúng khi tính bằng trung bình**: một vài ngày rất lớn kéo trung bình (số bước tháng 7 của user 7: trung bình 7.497, trung vị 4.560 → theo trung bình là −33%, theo trung vị là −12.5%). Giờ xu hướng phải đúng với 5 cách tính, gồm 2 cách theo trung vị. Lần đổi này phải thay 7 câu xu hướng; một câu còn **ngược chiều** (+44% theo trung bình, −18% theo trung vị).
- Chênh lệch của chỉ số phần trăm (ngủ sâu, REM) phải ghi là **"điểm %"**, không ghi "%".
- **Đêm ghi nhận dở dang** bị coi là đêm ngủ ngắn: hiệu suất ngủ = 1.000 kèm % ngủ sâu cực đoan, vào ngày không đeo thiết bị ban ngày (user 6, 09/07/2025: 4.03h, deep 33.5%). Câu "đêm nào ngủ ít nhất" có đáp án là đêm như vậy thì phải thay.
- **Ngày không đeo thiết bị** vẫn có calo vận động (0–50 kcal, không có số bước). User 6 có 192/662 ngày như vậy. Câu về calo vận động phải đứng vững cả khi bỏ các ngày này (kiểm tra tay; `verify_vague_qa.py` không tự làm việc này).
- Đáp án chỉ đúng khi tính **trung bình** mà sai khi tính **trung vị** (ví dụ RHR trung bình 76.96 thuộc "76–78", trung vị 78.0 thì không; HRV tháng 6 so với tháng 1 tính trung bình ra "thấp hơn", tính trung vị ra "cao hơn"). Giờ build và `verify_vague_qa.py` đều kiểm tra cả hai.

- **Xu hướng chỉ vừa qua ngưỡng ở mọi cách tính, trong khi số theo tháng nhìn bằng mắt lên xuống** (user 5, `bed_time_std` 09→12/2025: 63.7 → 67.2 → 62.6 → 74.4, cả 5 cách đều ~+17.5%, chỉ cách ngưỡng 15% có 2.5 điểm): đạt script nhưng không "chắc". Nới khoảng thời gian để xu hướng rõ hẳn (từ 03/2025: +48…+61%).

- **Ngày đeo dở / đêm ghi dở không nằm ngoài p0.5–p99.5 nên `FRAGILE` không bắt được.** Phải tự lọc (bước < 2.500 hoặc calo vận động rất thấp; đêm < 5.5h hoặc hiệu suất < 0.8) rồi tính lại. User 9: xu hướng calo vận động 02→06/2025 ra "tăng nhiều" (+36…+65%), nhưng bỏ 6 ngày đeo dở của tháng 2 thì một cách tính còn +13.6% ("tăng rõ") → bỏ câu. Tiêu chí: sau khi lọc, mọi cách tính vẫn cùng đáp án và cách ngưỡng ≥ 2 điểm.

- **Lựa chọn ± lệch một phía** (phát hiện khi soát lại user 11): dãy 10 lựa chọn tuy có cả hai phía của 0 nhưng chỉ có **1** lựa chọn "cao hơn" so với 9 lựa chọn "thấp hơn" (u011_q19), nên lựa chọn đúng là cái lạc loài. Giờ `build_options` đặt **≥ 3 lựa chọn ở mỗi phía** (chỉ nới ra khi chênh lệch quá xa 0). Cả 13 câu ± đã được dựng lại.

- **Thang giá trị chính xác có nấc phi lý** (soát lại user 11 lần 2): bước của thang số bước tối thiểu 500, nên khi đáp án nằm ở nấc trên cùng thì thang chạy xuống tới "200 bước" (u011_q11, đáp án 4.700), một lựa chọn loại được ngay. Giờ bước của thang = ~6% đáp án (tối thiểu 200), nên thang chỉ trải ±55% quanh đáp án. Tương tự, thang số giờ ngủ trước đây bước 1 giờ (u014_q02 có "0.12 giờ" cạnh đáp án 6.12); giờ bước 0.25 giờ.

## 8. Tiến độ
| User | Profile | Mốc `today` | Số câu |
|---|---|---|---|
| 1 | Nữ 25, BMI 18.5; tập luyện rất nhiều, RHR ~35; dữ liệu lỗi từ 14/03/2025 | 2025-01-31, 2025-08-18 | 20 |
| 2 | Nữ 50, BMI 36; không có HRV / stress / VO2max | 2025-10-24, 2025-03-31 | 20 |
| 3 | Nữ 46, BMI 25; rất năng động, đủ 15 chỉ số | 2025-08-20, 2025-03-31 | 20 |
| 4 | Nam 31, BMI 30; ít vận động, có HRV; tăng vọt vận động 9–10/2024 rồi sụt; gần như mất dữ liệu ngủ từ 12/2024; nghi lỗi thiết bị 10–12/07/2025 | 2024-11-30, 2025-07-25 | 20 |
| 5 | Nữ 25, BMI 23; ~8–10k bước, RHR ~77, đủ chỉ số ngủ; gần như không có dữ liệu 4–6/2025; dùng `bed_time_std` (không có giá trị 0 giả) cho câu "giờ đi ngủ có đều không" | 2025-12-31, 2025-03-31 | 20 |
| 6 | (q12 thay bằng câu so sánh ngủ sâu, nên user này có 2 câu xu hướng) Nữ 58, BMI 22; thể trạng tốt (RHR ~56, stress ~21); 662 ngày liền mạch nhưng số bước chỉ có ở 68% số ngày nên không hỏi số bước; 20–21/08/2025 là ngày chỉ có một phần dữ liệu | 2025-07-31, 2024-12-31 | 20 |
| 7 | Nam 25, BMI 20; ~5k bước, RHR ~53, HRV đủ; 348 ngày liền mạch; thiết bị ghi hiệu suất ngủ ~1.0 gần như mọi đêm (đêm ghi dở nhận ra qua thời lượng phi lý 1–2h); tháng 3/2025 dở dang | 2025-02-28, 2024-10-31 | 20 |
| 8 | Nữ 41, BMI 37; không có stress, HRV gần như không có; ~11k bước suốt 2024 rồi sụt còn ~5–6k (6/2025), ngủ giảm từ ~8.3h xuống ~7.5h, RHR tăng 65 → 71 cuối 2024; 05/05/2025 RHR=59 bất thường (q02 dùng khoảng 4 bpm để không phụ thuộc); 30/06/2025 và 22/06/2025 không đeo; 07–10/09/2024 `bed_time_std` ~290 lỗi (không hỏi) | 2025-06-30, 2024-12-31 | 20 |
| 9 | Nữ 27, BMI 34; dữ liệu 6–8/2023 rồi từ 8/2024; không có HRV/stress; tháng 11/2025 không có bước, 10–11/2025 không có RHR; calo vận động đổi thang từ 08/10/2025 (đổi thiết bị: ~900 → ~300) và 02–10/09/2024 lỗi ~10.000 kcal, nên chỉ hỏi calo vận động trong 02–05/2025; `bed_time_std` hỏng (giá trị 0 khi không có giấc ngủ, 393) nên không dùng; 06/06/2025 đêm 1.75h. **Chỉ có 2 câu xu hướng** (5 value / 4 when / 4 count / 5 compare / 2 trend) vì không tìm được xu hướng thứ ba đứng vững sau khi lọc ngày dở | 2025-06-30, 2025-12-31 | 20 |
| 10 | Nam 33, BMI 26; ít vận động (~5k bước, 15% số ngày dưới 2.500 bước), không có HRV/stress; thiết bị ghi hiệu suất ngủ thấp (~0.8), nên nhiều đêm bị lọc là "ghi dở"; số bước giảm từ ~6–7k (8–9/2024) còn ~2.5–3.5k (12/2024–1/2025) rồi tăng lại; RHR lên ~62–64 (3–4/2025) rồi về ~55 (7/2025); xu hướng RHR từ tháng 2 bị bỏ vì chỉ cách ngưỡng 5% có 1.35 điểm; 12/2024 có 52% số ngày dưới 2.500 bước, nên hỏi tháng 11 thay vì tháng 12; q02 (RHR trung bình tháng 5, 60.5 sát cạnh 60) đổi thành số bước ngày 4/7 | 2025-07-31, 2025-01-31 | 20 |
| 11 | Nữ 48, BMI 25; **chỉ dùng được số bước và RHR**: HRV có giá trị lỗi 200–364 ms (25 ngày > 80 trong khi trung vị 33), giấc ngủ thưa và hiệu suất luôn 1.0 (không lọc được đêm ghi dở), không có calo vận động; không có dữ liệu 2–3/2024 và 11–12/2024; 5–7/2023 số bước ~2.5k rồi nhảy lên ~10k (nghi đổi thiết bị); tháng 10/2024 chỉ có tới 23/10 nên không hỏi đếm/so sánh tháng đó; q03 (RHR tháng 9, trung vị 66.5 sát cạnh 66) dùng khoảng 4 bpm. Cơ cấu 6 value / 4 when / 4 count / 5 compare / **1 trend** vì không có xu hướng thứ hai đứng vững | 2024-09-30, 2025-02-28 | 20 |
| 12 | Nữ 58, BMI 25; không có HRV/stress; ~6k bước (tăng từ ~5k tháng 6–7/2024 lên ~8k tháng 10–12/2024 rồi giảm còn ~4k tháng 5/2025), RHR ~74 với nhiều ngày vọt 85–94 (2025) và một ngày 104 (21/10/2025); thiết bị ghi hiệu suất ngủ thấp (~0.8) nên 193/474 đêm bị lọc là "ghi dở", vì vậy không hỏi về giấc ngủ; không có dữ liệu sau 25/05/2025 nên mốc thứ hai là 26/05; q06 đổi vì đếm "tháng 10 trên 10.000 bước" có tính ngày cực đoan 19.065; soát lại: bỏ câu đếm "RHR trên 80" (đếm các ngày RHR vọt, phần lớn sau đêm ghi kém) và 4 câu đếm/"hôm nào" trên tháng 12/2024 và 3/2025 (chỉ 71–77% số ngày có dữ liệu) | 2024-12-31, 2025-05-26 | 20 |
| 13 | Nữ 56, BMI 31; dữ liệu 10/2022–13/01/2024, số bước chỉ từ 5/2023, giấc ngủ không có pha (hiệu suất ~1.0), không có calo vận động; nhiều tháng thiếu ngày (8/2023 chỉ 17 ngày bước, 10/2023 bắt đầu từ 07/10); số bước giảm từ ~6.2k (6/2023) còn ~4.3k; RHR ~70, HRV thấp ~13 ms. **Chỉ 18 câu** (5 value / 4 when / 4 count / 4 compare / 1 trend): không đủ dữ liệu chắc chắn cho 20 câu; 30–31/07/2023 và 14/01/2024 không có dữ liệu | 2024-01-14, 2023-07-31 | 18 |
| 14 | Nam 42, BMI 25; dữ liệu 1–5/2024 và 10/2024–13/01/2025; không có RHR, không có pha ngủ, không có calo vận động; số bước dưới 2.500 ở 37% số ngày (nghi chỉ đeo một phần) nên hầu như không hỏi số bước; HRV chỉ từ 5/2024 và dao động mạnh từng ngày (20–133 ms). **Chỉ 14 câu** (5 value / 3 when / 4 count / 2 compare / 0 trend): không có xu hướng nào đứng vững | 2025-01-14, 2024-04-30 | 14 |
| 15 | Nam 25, BMI 24; rất năng động (~9k bước tháng 7–8/2023, ~16k tháng 11/2023, ~14k tháng 8/2024); dữ liệu 6/2023–2/2024 và 5–9/2024, 1/2025; từ 5/2024 có pha ngủ (nghi đổi thiết bị: RHR ~58 → ~65) nên không so sánh RHR/HRV/giấc ngủ qua hai giai đoạn; HRV dao động rất mạnh từng ngày (16–128 ms); 02/07/2024 là đêm ngắn 5.1h với ngủ sâu 23.9% (gần max) nên không hỏi "đêm ngủ sâu nhất" tháng 7; q01 dùng khoảng 2.000 bước vì tháng 9/2023 có ngày 27.528 bước | 2023-11-30, 2024-08-31 | 20 |
| 16 | Nam 31, BMI 31; **đổi thiết bị ngày 21/04/2025** (bắt đầu có giấc ngủ, mất HRV, số bước nhảy từ ~6k lên ~10–12k) nên không so sánh/xu hướng nào bắc qua mốc này; giai đoạn mới (5–11/2025) đủ bước, ngủ, RHR; giai đoạn cũ (10/2024–4/2025) có bước, RHR, HRV nhưng không có giấc ngủ nên không hỏi HRV (không kiểm tra được đêm ghi dở). **18 câu** (5 value / 5 when / 4 count / 4 compare / 0 trend): xu hướng RHR 6–11/2025 (+6.9…+7.9%) chỉ cách ngưỡng 1.9 điểm nên bỏ | 2025-11-30, 2025-01-31 | 18 |
| 17 | Nữ 31, BMI 20; RHR rất thấp (~39–43), stress ~20–24; ngủ ghi ~9–10h/đêm với hiệu suất ~1.0; **chỉ dùng giai đoạn 10/2023–9/2024**: 1–6/2025 RHR nhảy lên ~55 và ngủ sâu dao động 3–36% (nghi đổi thiết bị/thuật toán), 7/2025 RHR lại về ~42; tỉ lệ ngủ sâu/REM thất thường suốt nên không hỏi | 2024-08-31, 2024-02-29 | 20 |
| 18 | Nam 62, BMI 21; rất năng động: số bước tăng từ ~9k (3/2024) lên ~21–22k (11–12/2024) rồi giảm còn ~10.5k (5/2025); RHR ~49–54, HRV ~23–33; pha ngủ có từ 7/2024; dữ liệu liền mạch 2/2024–11/06/2025, hiệu suất ngủ cao nên hầu như không có đêm ghi dở | 2024-11-30, 2025-05-31 | 20 |
| 19 | Nữ 56, BMI 37; ngủ rất ngắn (~5h/đêm) nên gần một nửa số đêm bị luật "đêm dưới 5h" coi là ghi dở, vì vậy không hỏi giấc ngủ; số bước có từ 12/2022: ~4.7k (12/2022–2/2023) lên ~8.5k (4–6/2023), rồi ~6k (1–3/2024) giảm còn ~4k (5/2024); RHR từ ~70 xuống ~61 (5/2023) rồi về ~67; q02 đổi sang RHR tháng 4 vì RHR tháng 6 (64.47) sát cạnh 64 | 2023-06-30, 2024-05-31 | 20 |
| 20 | Nữ 33, BMI 24; thể thao (RHR ~37–46, stress ~24–30); dữ liệu 9/2021–6/2022 (không có bước) và 10/2023–8/2025 (đủ chỉ số); số bước ~15k (11/2023–2/2024), tụt ~8k (3/2024), ~10–11k mùa hè, ~8k cuối 2024, lên ~12k (6/2025); RHR tăng dần 39.7 → ~45 trong 2024; calo vận động giảm đều 2024 | 2024-12-31, 2025-06-30 | 20 |
| 21 → | chưa làm | | |

User 1–10 đã soát thủ công từng câu bằng `review_vague_qa.py` và đều qua kiểm tra `SUSPECT` (lần soát cuối thay u001_q07, u001_q17, u005_q11, u008_q10).

## 9. Chạy harness trên bộ câu (đã làm)
1. **Dữ liệu cho agent:** `scripts/run_vague_qa.py` lấy các ngày ≤ `today` của user từ `data/wearable_users/daily.parquet`, ghép thành input dạng WearableQA rồi gọi `run_task`. Số liệu thô không vào prompt; agent đọc qua tool. Agent chỉ thấy `id, user_id, today, question, options`; `answer, gold_query, gold_values, question_en` không bao giờ vào input. Mô tả dữ liệu dùng bản **không có cửa sổ 28 ngày** (`run_task(data_window=False)`): chỉ nói dữ liệu có từ ngày nào đến ngày nào.
2. **3 tool có tham số ngày** (dữ liệu đã cắt tại `today`, không lộ tương lai):
   - `query_metric` (nhóm A): một chỉ số trên khoảng ngày bất kỳ: giá trị từng ngày, summary, mean/median/sum, min/max kèm ngày, đếm ngày vượt ngưỡng, có thể theo tháng/tuần;
   - `compare_ranges` (nhóm B): trung bình, trung vị của hai khoảng, chênh lệch và % thay đổi;
   - `trend_range` (nhóm B): % thay đổi quý đầu so với quý cuối, 30 ngày đầu so với 30 ngày cuối (trung bình và trung vị), theo đường thẳng khớp dữ liệu; kèm bảng theo tháng.
   Các tool chỉ trả số liệu, không trả nhãn đáp án. Gọi với đúng `gold_query` thì tái tạo đúng `gold_values` của **cả 390 câu**.
3. **Đồng hồ:** `run_task(now=...)`; runner đặt `now = today 09:00`.
4. **Hợp đồng đầu ra** (`run_task(output_format=...)`, chỉ dùng cho bộ này; prompt chung không đổi): câu trả lời cuối kết thúc bằng
   ```
   METRIC: <chỉ số dùng để tính>
   DATE_RANGE: <YYYY-MM-DD> to <YYYY-MM-DD>[; <kỳ gốc khi so sánh>]
   Answer: <chữ cái>
   ```
   Mức easy: mục này vào prompt của general_agent; mức medium/hard: vào bước quyết định (`planned.py`), và hai dòng METRIC/DATE_RANGE không bị kiểm tra "số không có trong kết luận".
5. **Chấm** (`eval/vague_qa/score.py`): đúng đáp án; đúng chỉ số (dòng METRIC); time IoU (dòng DATE_RANGE so với cách hiểu khớp nhất, câu so sánh tính cả kỳ gốc theo đúng thứ tự); **ALL** = cả ba cùng đúng với khoảng ngày khớp hoàn toàn. Từ log tool: khớp phép tính, độ nhất quán (khoảng khai báo có đúng là khoảng đã truy vấn không), F1 chỉ số đã truy vấn. Thêm bảng hiểu đúng/sai × đáp án đúng/sai. Đã thử với agent giả: hoàn hảo cho 100%, chọn bừa cho 10% đáp án và 0% ALL.

```
uv run --no-project --python 3.13 --with pydantic --with httpx --with pyarrow python scripts/run_vague_qa.py
```
Không có tham số: sửa khối `settings` đầu `scripts/run_vague_qa.py` (USERS, PROVIDER, TIER, USE_JEV, OUT). Chạy xong tự in điểm và lưu `eval/vague_qa/results_score.txt`. Chạy dở thì chạy lại đúng lệnh đó: câu đã có trong `results.jsonl` được bỏ qua. Chấm lại một file khác: `uv run --no-project --python 3.13 --with pydantic python eval/vague_qa/score.py <file>`.
