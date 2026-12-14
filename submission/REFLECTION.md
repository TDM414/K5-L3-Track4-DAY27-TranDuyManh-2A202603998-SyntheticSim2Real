# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Antigravity IDE (trợ lý lập trình AI) hỗ trợ triển khai mã NumPy theo đặc tả `docs/CONTRACTS.md`, rà lỗi checkpoint và biên tập báo cáo.
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Gợi ý cấu trúc cài đặt các hàm trong `starter/*.py`, thiết kế chiến lược quét siêu tham số cho thử thách mở `build_v2_recipe` và kiểm tra tính nhất quán số liệu giữa `results/*.json` với `submission/REPORT.md`.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện): Khi viết thử thách mở `build_v2_recipe` trong `starter/mixing.py`, lần chạy đầu đặt phạt `day_clear_f1` quá gắt ở biên `0.015` cùng hệ số phạt `alpha` `0.01` nên `python evaluate.py` trên fixture P1 chỉ đạt `NR_F1 = 0.92` (14.9/15.0 điểm, báo `TRƯỢT` ở mục `R5.open_challenge_release`). Sau khi đối chiếu trực tiếp kết quả từng fixture P1/P2 và nới biên an toàn về `0.020` với `l2_reg` trong `{2.0, 3.5, 6.0}`, điểm public tăng lên trọn `70.0/70.0`, đồng thời chạy đủ `python run.py all` và `python run.py submit-check` để đối chiếu từng con số trong `results/*.json` trước khi ghi báo cáo.
