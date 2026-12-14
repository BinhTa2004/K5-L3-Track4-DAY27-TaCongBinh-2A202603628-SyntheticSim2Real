# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Antigravity (AI assistant).
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Giải thích yêu cầu từng checkpoint, tra cứu cú pháp NumPy cho các hàm trong `starter/`, rà lỗi test và tổng hợp lại số liệu vào báo cáo.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện):
  - Tự chạy lại toàn bộ `pytest` (`25 passed`), `run.py check CP0..CP5`, `run.py all`, `evaluate.py` (`70.0/70.0`) và `run.py submit-check`.
  - Tự kiểm tra lại các ca biên của 4 lỗi `B1`–`B4` (như `box_area` với hộp lỗi trả `0.0`, `expected_calibration_error` nhân đúng trọng số `cnt / n`) và đối chiếu trực tiếp toàn bộ số liệu trong `submission/REPORT.md` với các file `results/*.json` sinh theo `MSHV = 2A202603628`.
