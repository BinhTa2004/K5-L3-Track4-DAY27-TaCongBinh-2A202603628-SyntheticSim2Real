# Phần mở rộng (Stretch ST1 & ST2) · Lab Day 27

- **MSHV:** 2A202603628
- **Họ và tên:** Tạ Công Bình
- **Lớp (L3/L4):** L3

## 1. ST1 (+5đ) · Hiệu chỉnh ngưỡng lọc Label Trust từ tập kiểm tay

- **Script:** `stretch/tune_trust.py` (xuất kết quả ra `stretch/st1_tune_trust.json`).
- **Cách làm:** Quét lưới `min_iou` và `min_score` trong `[0.30, 0.85]` bước `0.05` (144 cặp) trên tập kiểm tay 60 mẫu (`audit_mask`, `audit_is_clean`), lọc các cặp đạt `clean_precision_kept >= 0.98`, sau đó chọn cặp giữ được nhiều mẫu nhất (`kept_in_audit` trên tập kiểm tay rồi `kept` toàn `gen_pool`), ưu tiên ngưỡng chặt hơn khi bằng số mẫu giữ.

| Cấu hình ngưỡng `(min_iou, min_score)` | `kept_in_audit` | `clean_precision_kept` | Số mẫu `gen` qua lọc / qua dedup | `α*` chọn | `night_rain` Recall (`th=0.50`) | `night_rain` Recall (`th=0.65`) | `day_clear` F1 (`th=0.50`) |
|---|---|---|---|---|---|---|---|
| Mặc định `(0.60, 0.55)` | 42 | 1.0 | 445 / 313 | 0.2 | 0.916667 | 0.866667 | 0.936288 |
| Hiệu chỉnh `(0.60, 0.70)` | 42 | 1.0 | 445 / 313 | 0.2 | 0.916667 | 0.866667 | 0.936288 |
| Chênh lệch (Hiệu chỉnh - Mặc định) | 0 | 0.0 | 0 / 0 | 0.0 | +0.000000 | +0.000000 | +0.000000 |

- **Nhận xét:** Trên dữ liệu `2A202603628`, tập mẫu sạch và mẫu lỗi trong 60 mẫu kiểm tay tách nhau khá xa (mẫu sạch có `IoU >= 0.7603` và `score >= 0.7275`, còn mẫu bẩn rơi vào `IoU = 0.0`, `score < 0.30` hoặc `ghost >= 1`). Khi siết vượt `(0.60, 0.70)` như `(0.65, 0.70)` hoặc `(0.60, 0.75)`, số mẫu giữ trên `gen_pool` giảm xuống `444` và `403`, nên `(0.60, 0.70)` là cặp ngưỡng chặt nhất giữ trọn 445 mẫu sạch (313 sau dedup). Vì tập dữ liệu thu được trùng khớp nên Recall `night_rain` ở CP5 không đổi (`0.916667` ở ngưỡng `0.50`, `0.866667` ở ngưỡng `0.65`), chứng tỏ ngưỡng mặc định `(0.60, 0.55)` đã nằm trong vùng tối ưu cho gói dữ liệu này.

## 2. ST2 (+5đ) · Tuyển chọn 50 % mẫu khó bằng độ bất định của `det-v1`

- **Script:** `stretch/hard_mining.py` (xuất `stretch/st2_hard_mining.json` và biểu đồ `stretch/fig_st2_hard_mining.png`).
- **Cách làm:** Dùng `det-v1` (train trên `honest_split`) chấm xác suất `p` cho toàn bộ 720 mẫu trong kho dữ liệu tổng hợp đã làm sạch (313 mẫu AI sinh sạch + 407 mẫu simulator thích ứng), giữ 360 mẫu (50 %) có `|p - 0.5|` nhỏ nhất (`hard_mining_50`), rồi quét tỷ lệ trộn `α` ở cùng ngân sách huấn luyện để so với `random_50` (trung bình ± độ lệch chuẩn qua 10 seed `0..9`) và `full_100` (100 % kho sạch).

- **Thống kê 2 tập con 50 % (360/720 mẫu):**
  - Kho đầy đủ (`full_100`): tỷ lệ nhãn dương = `0.509722`, `|p - 0.5|` trung bình = `0.299734`.
  - `hard_mining_50`: tỷ lệ nhãn dương = `0.566667`, `|p - 0.5|` trung bình = `0.175179`.
  - `random_50` (TB 10 seed): tỷ lệ nhãn dương = `0.513611`, `|p - 0.5|` trung bình = `0.298854`.

| `α` | `hard_mining_50` NR Recall | `random_50` NR Recall (TB ± std) | `full_100` NR Recall | `hard_mining_50` DC F1 | `random_50` DC F1 (TB ± std) | `full_100` DC F1 |
|---|---|---|---|---|---|---|
| 0.00 | 0.683333 | 0.683333 ± 0.000000 | 0.683333 | 0.972067 | 0.972067 ± 0.000000 | 0.972067 |
| 0.10 | 0.883333 | 0.870000 ± 0.010000 | 0.866667 | 0.944444 | 0.945000 ± 0.001667 | 0.944444 |
| 0.20 | 0.900000 | 0.910000 ± 0.008165 | 0.916667 | 0.933333 | 0.937140 ± 0.003211 | 0.936288 |
| 0.30 | 0.916667 | 0.916667 ± 0.000000 | 0.916667 | 0.925208 | 0.922731 ± 0.003486 | 0.919668 |
| 0.45 | 0.950000 | 0.951667 ± 0.008975 | 0.950000 | 0.916667 | 0.901106 ± 0.003173 | 0.901408 |
| 0.65 | 0.950000 | 0.981667 ± 0.008975 | 0.983333 | 0.877095 | 0.869696 ± 0.005823 | 0.874652 |
| 0.85 | 1.000000 | 0.995000 ± 0.007638 | 1.000000 | 0.832861 | 0.785457 ± 0.009263 | 0.784091 |

![So sánh hard-mining 50% và random 50%](../stretch/fig_st2_hard_mining.png)

- **Nhận xét:**
  - Tại `α = 0.10`, `hard_mining_50` đạt `night_rain` Recall `0.883333` và `ECE = 0.032514`, nhỉnh hơn cả `random_50` (`0.870000`, `ECE = 0.039147`) lẫn `full_100` (`0.866667`, `ECE = 0.041133`).
  - Tại `α* = 0.20` (cả 3 nhánh đều chọn `α* = 0.20` khi giữ sàn `day_clear F1 >= 0.932067`), `random_50` nhỉnh hơn nhẹ về `night_rain` Recall (`0.910` so với `0.900`) và `day_clear` F1 (`0.93714` so với `0.933333`), nhưng `hard_mining_50` có sai số hiệu chuẩn `ECE` thấp hơn rõ (`0.032608` so với `0.039367` của `random_50` và `0.040238` của `full_100`).
  - Ở vùng `α >= 0.30`, `hard_mining_50` giữ `day_clear F1` cao hơn hẳn `random_50` và `full_100` (đến `α = 0.85` vẫn còn `0.832861` so với `0.785457` và `0.784091`) vì chỉ giữ các mẫu sát biên quyết định nên ít kéo lệch khối phân phối ban ngày hơn, đổi lại ở `α = 0.65` Recall đêm mưa lên chậm hơn (`0.950` so với `0.981667`).

## 3. Lệnh chạy lại

```bash
python stretch/tune_trust.py
python stretch/hard_mining.py
```
