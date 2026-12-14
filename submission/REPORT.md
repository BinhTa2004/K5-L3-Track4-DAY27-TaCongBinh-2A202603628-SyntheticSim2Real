# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603628
- **Họ và tên:** Tạ Công Bình
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall đêm mưa trên tập val sẽ bị tăng ảo (`optimism_gap` dương) vì các khung cùng `scene_id` có nền và nhiễu giống nhau lọt sang cả train và val, nên mô hình nhớ cảnh thay vì học tổng quát. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa và F1/Recall ban ngày đều dễ giảm vì dữ liệu AI sinh chưa lọc có nhiều mẫu sai nhãn (thiếu vật, lệch hộp, vật ma) làm lệch ranh giới phân loại. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không, vì lặp lại 24 khung lên 15 lần không tạo thêm dữ liệu mới độc lập; cỡ mẫu hiệu dụng `ESS` sẽ nhỏ hơn 360 khá nhiều và dễ bị overfit vào 24 khung đó. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Cách thêm nhiễu khớp thống kê từ log đêm mưa thật chưa gán nhãn (`targeted_dr`) sẽ tốt hơn vì bám sát phân phối thực tế, còn nhiễu quá rộng (`wide_dr`) dễ phá hỏng đặc trưng vật thể. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | `day_clear_f1` (và `day_clear_recall`) trên tập val thật sẽ tụt mạnh vượt ngưỡng `max_day_drop`, báo hiệu mô hình bắt đầu quên nhóm ban ngày. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = `0.966667` (360 mẫu), đêm mưa `night_rain` = `0.683333` (120 mẫu), `macro_recall` = `0.8875`.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = `0.772727` (44 mẫu), độ thổi phồng `optimism_gap` = `+0.089394`.
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): Điểm tổng `overall recall = 0.908497` bị kéo lên bởi nhóm ban ngày chiếm đa số (`day_clear` 360/612 mẫu đạt `0.966667`, `day_occluded` 72 mẫu đạt `1.0`), nên nhìn vào điểm tổng sẽ không thấy `night_rain` đang thấp (`0.683333`). Còn `leaky_split` làm cả `432/432` khung val bị rò rỉ cảnh (`shared_scene_count = 216`, `leaked_val_ratio = 1.0`), kéo `night_rain` lên ảo thành `0.772727` (`overall recall = 0.949074`, `macro_recall = 0.932765`).

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 mẫu | Dữ liệu AI sinh thô trước khi chạy verifier lọc nhãn. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Loại 195 (`65` thiếu vật, `65` lệch hộp/IoU thấp, `65` vật ma), còn 445 (`retention_rate = 0.695312`) | Precision mẫu sạch trên tập kiểm tay = `1.0` (`kept_in_audit = 42`, `dirty_rejection_recall = 1.0`, `residual_noise_rate = 0.0`). |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Loại 132 (`24` rò rỉ val, `108` gần trùng), còn 313 (chọn 140 mẫu thông tin nhất theo ngân sách) | Loại sạch mẫu giống tập val và mẫu dư thừa trước khi chọn theo độ bất định `u_i`. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | `215.274021` | So với số lượt danh nghĩa = `852.0` (`fresh_equal_count_ess = 852.0`), thấp hơn gần 4 lần nên nhân bản không thay được mẫu mới độc lập. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = `0.214286`, khoảng cách chuẩn L2 `mean_l2_gap` = `10.544048` (sau khi lọc 420 mẫu simulator: bỏ 9 mẫu non-finite, 4 outlier, giữ 407 mẫu).
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`):
  - `real_only`: `night_rain_recall = 0.683333`, `day_clear_recall = 0.966667`, `day_clear_f1 = 0.972067`, `macro_recall = 0.8875`.
  - `raw_sim`: `night_rain_recall = 0.683333`, `day_clear_recall = 0.322222`, `day_clear_f1 = 0.395904`, `macro_recall = 0.719444` (trộn thẳng sim chưa chỉnh làm hỏng nặng nhóm ban ngày).
  - `wide_dr`: `night_rain_recall = 0.800000`, `day_clear_recall = 0.950000`, `day_clear_f1 = 0.963380`, `macro_recall = 0.920833` (cải thiện đêm mưa nhưng chưa cao bằng targeted).
  - `targeted_dr`: `night_rain_recall = 0.916667`, `day_clear_recall = 0.916667`, `day_clear_f1 = 0.919220`, `macro_recall = 0.925000` (cho `night_rain_recall` và `macro_recall` cao nhất vì bám đúng phân phối từng kênh và `dropout_p` từ log thật).

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = `0.2`; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`, sàn `0.932067` từ baseline `0.972067`): `0.3`, `0.45`, `0.65`, `0.85` (ở `0.3` `day_clear_f1` còn `0.919668`, đến `0.85` tụt còn `0.784091`).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = `0.65` (FPR ban ngày = `0.044444`), sai số hiệu chuẩn `ECE` = `0.040238`.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json` & `candidate_v2.json`):
  - `v1` (`α = 0`): đêm mưa = `0.683333`, F1 ban ngày = `0.972067`.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = `0.533333`, F1 ban ngày = `0.646526` (thấp hơn cả `v1`).
  - `det-v2` đã lọc + Targeted DR tại `α* = 0,2`: ở ngưỡng mặc định trong bảng quét `α`, đêm mưa recall = `0.916667`, F1 ban ngày = `0.936288`; sau hiệu chuẩn với `threshold = 0.65` trong `candidate_v2.json` (`313` mẫu gen + `407` mẫu sim), đêm mưa đạt `recall = 0.866667`, `precision = 1.0`, `F1 = 0.928571`, còn ban ngày đạt `precision = 0.951807`, `recall = 0.877778`, `F1 = 0.913295`.
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Vì khi tăng `α`, điểm trên tập test có lẫn ảnh sinh cứ tăng cao (từ `0.694805` ở `α = 0` lên `0.948052` ở `α = 0.3`, `0.954545` ở `α = 0.65`, `0.948052` ở `α = 0.85`) do trùng kiểu phân phối với dữ liệu tổng hợp lúc train. Nếu tin đường này sẽ chọn nhầm `α` quá cao trong khi `day_clear_f1` trên dữ liệu thật đang tụt xuống `0.784091`.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  - `B1` (`starter/audit.py`, `optimism_gap`): bị đảo dấu `honest_recall - leaky_recall` thay vì `leaky_recall - honest_recall`, làm độ thổi phồng ra số âm và dễ hiểu nhầm là không bị ảo điểm.
  - `B2` (`starter/label_trust.py`, `box_area`): không chặn `max(0.0, ...)` cho chiều rộng và chiều cao, nên hộp lỗi ngược tọa độ (`x2 < x1` và `y2 < y1`) vẫn ra diện tích dương, làm lọt mẫu lỗi qua bước lọc và sai `IoU`.
  - `B3` (`starter/sim_adapt.py`, `channel_mean_std`): tính trung bình và độ lệch chuẩn gộp toàn mảng thay vì theo từng kênh (`axis=0`), làm sai `mean_l2_gap` và chuẩn hóa sai khi chạy `apply_targeted_dr`.
  - `B4` (`starter/mixing.py`, `expected_calibration_error`): lấy trung bình cộng đều các bin không rỗng thay vì nhân trọng số `cnt / n`, khiến bin ít mẫu làm lệch kết quả `ECE`.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn):
  1. Dự đoán 1 đúng: `leaky_split` rò rỉ hết `432` khung val (`leaked_val_ratio = 1.0`), làm recall đêm mưa tăng ảo lên `0.772727` so với `0.683333` (`optimism_gap = +0.089394`).
  2. Dự đoán 2 đúng: trộn thẳng lô AI sinh chưa lọc ở `α = 0.30` làm recall đêm mưa giảm còn `0.533333` và F1 ban ngày tụt còn `0.646526`, thấp hơn `v1`.
  3. Dự đoán 3 đúng: oversample ×15 có số lượt danh nghĩa `852.0` nhưng `ESS` chỉ còn `215.274021` (thấp hơn gần 4 lần so với `852.0` mẫu mới độc lập).
  4. Dự đoán 4 đúng: `targeted_dr` đạt `night_rain_recall = 0.916667`, `macro_recall = 0.925000`, tốt hơn `wide_dr` (`0.800000`, `0.920833`) và không bị sụp ban ngày như `raw_sim` (`day_clear_f1 = 0.395904`).
  5. Dự đoán 5 đúng về chiều giảm, nhưng thực tế `day_clear_f1` đã tụt qua ngưỡng `max_day_drop = 0.04` (sàn `0.932067`) ngay từ `α = 0.30` (`0.919668`) chứ không đợi đến `α = 0.85` (`0.784091`).
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`:
  - Đánh giá lại `det-v2` trên một tập holdout thật hoàn toàn mới (tách riêng theo `scene_id` và chưa từng dùng để chọn `α*` hay `threshold = 0.65`), kiểm tra lại cả 4 lát cắt, xác nhận `day_clear_fpr <= 0.05`, `day_clear_f1` và `ECE` ổn định trước khi triển khai thử nghiệm (canary).
