# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603998
- **Họ và tên:** Trần Duy Mạnh
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall `night_rain` sẽ bị đội lên cao giả tạo vì các khung hình kế tiếp nhau trong cùng một video gần như giống hệt về nền, ánh sáng và góc nhìn. Khi chia ngẫu nhiên theo khung, mô hình chỉ cần nhớ lại đặc trưng riêng của từng cảnh đã gặp ở tập train chứ không thực sự học nhận diện người đi bộ trong điều kiện mưa tối. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Cả Recall `night_rain` lẫn chất lượng nhận diện `day_clear` đều có nguy cơ đi xuống hoặc dao động thất thường. Dữ liệu AI sinh chưa lọc chứa các lỗi vẽ thiếu đối tượng, lệch khung hộp và vật thể ma không có nhãn, khiến bộ phân loại học sai ranh giới quyết định và kéo tụt độ tin cậy chung. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không thể tương đương được vì sao chép nguyên bản 24 khung hình không hề bổ sung thêm góc chụp, thời tiết hay chuyển động mới nào. Mô hình chỉ lặp đi lặp lại đúng tập mẫu cũ nên cỡ mẫu hiệu dụng `ESS` vẫn bị kìm chặt quanh 24 và dễ học vẹt vào các cảnh đó. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Thêm nhiễu bám sát thống kê từ log đêm mưa thật chưa gán nhãn sẽ hiệu quả hơn hẳn. Nếu ép nhiễu quá rộng như rớt 78 % tín hiệu hay lệch biên độ ±340 %, đặc trưng mô phỏng bị phá nát khỏi phân phối thực tế, làm mô hình mất luôn khả năng phân biệt đối tượng ban đầu. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Chỉ số `day_clear_f1` và `day_clear_recall` trên tập kiểm định thật sẽ giảm rõ rệt để báo động. Do mẫu đêm mưa chiếm phần lớn ngân sách huấn luyện cố định, mô hình dồn trọng số về phân phối đêm mưa và bắt đầu báo nhầm hoặc bỏ sót các đối tượng ban ngày quang đãng. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = `0.9722` (97.22 %), đêm mưa `night_rain` = `0.7333` (73.33 %), `macro_recall` = `0.8847` (88.47 %).
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = `0.8636` (86.36 %), độ thổi phồng `optimism_gap` = `+0.1303` (+13.03 điểm %).
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): Ở bản chia đúng `honest_split`, nhóm `day_clear` chiếm tới 360/612 khung nên kéo `overall` recall lên `0.9150` dù `night_rain` (120 khung) chỉ đạt `0.7333`. Khi chia sai theo khung `leaky_split`, toàn bộ 432 khung kiểm định đều trùng `scene_id` với tập huấn luyện (216 cảnh bị xẻ đôi, tỷ lệ rò rỉ 100 %). Mô hình chỉ việc nhận lại khung cảnh cũ ở các khung liền kề, làm Recall `night_rain` tăng vống lên `0.8636` và `macro_recall` vọt lên `0.9624`, che lấp hoàn toàn điểm yếu ngoài thực tế.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | `640` mẫu | Tập AI sinh chứa lẫn nhiều mẫu ảo giác và trùng lặp nên chưa thể đưa thẳng vào huấn luyện. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Loại `230` (`76` thiếu vật, `76` lệch IoU < 0.60, `78` vật ma), còn `410` | Tỷ lệ giữ `64.06 %`. Precision mẫu sạch trên tập kiểm tay = `1.00` (42/42 mẫu giữ đều sạch, `dirty_rejection_recall = 1.00`, nhiễu dư = `0.0`). |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Loại `115` (`22` rò rỉ tập kiểm định, `93` gần trùng lặp), còn `295`; lọc ngân sách còn `140` | Khử rò rỉ chặn các khung AI sinh giống ≥ 0.95 với tập `val`, rồi gom về `140` mẫu có độ bất định cao và cân bằng lớp. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | `ESS = 215.27` | So với số lượt danh nghĩa = `852.0` lượt, lượng thông tin hiệu dụng chỉ tương đương khoảng một phần tư mẫu độc lập do phần lớn trọng số dồn vào các bản sao lặp lại. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = `0.1821` (18.21 %), khoảng cách chuẩn L2 `mean_l2_gap` = `8.9055`.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`): Sau khi loại `9` mẫu chứa `NaN/Inf` và `4` mẫu gai nhiễu (`|x| > 20`) khỏi `420` mẫu `sim_pool`, cấu hình `raw_sim` đưa thẳng `407` mẫu sạch vào lại kéo tụt `night_rain` Recall từ `0.7333` (`real_only`) xuống `0.5167` và đánh sập `day_clear` Recall từ `0.9722` xuống `0.5111` (F1 ban ngày còn `0.5935`). Ép nhiễu rộng `wide_dr` cứu được `night_rain` Recall lên `0.8667` (`day_clear` Recall = `0.9500`), nhưng `targeted_dr` căn chỉnh đúng phân phối active theo kênh rồi mới rắc dropout 18.21 % đẩy `night_rain` Recall đạt `0.9667` và `macro_recall` cao nhất `0.9194` trong khi giữ `day_clear` Recall ở mức `0.9444`.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = `0.30`; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %` từ mức gốc `0.9831`, ngưỡng sàn `0.9431`): `0.45` (`0.9282`), `0.65` (`0.8877`) và `0.85` (`0.8065`).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = `0.50` (FPR ban ngày = `0.05` / 5.0 %), sai số hiệu chuẩn `ECE` = `0.0376`.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = `0.7333` (73.33 %), F1 ban ngày = `0.9831` (98.31 %).
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = `0.4167` (41.67 %), F1 ban ngày = `0.7600` (76.00 %).
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = `0.9667` (96.67 %, F1 = `0.9831`), F1 ban ngày = `0.9471` (94.71 %).
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Khi đẩy `α` lên `0.85`, đường chấm này leo tới `0.9815` vì mô hình đang khớp sát chính phân phối dữ liệu sinh nằm lẫn trong tập kiểm tra bị nhiễm. Trong khi đó trên dữ liệu thật, `day_clear_f1` đã rơi xuống `0.8065` và `macro_recall` tụt còn `0.8458`, chứng tỏ dựa vào tập test lẫn ảnh sinh sẽ duyệt nhầm một mô hình bị suy giảm nặng ở miền ban ngày.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa? `B1` nằm ở `optimism_gap` (`starter/audit.py`) tính ngược dấu `honest - leaky`, làm độ thổi phồng hiện thành số âm (`-0.1303`) và che giấu rò rỉ cảnh. `B2` ở `box_area` (`starter/label_trust.py`) không chặn kích thước âm ở hộp suy biến (`x2 < x1` và `y2 < y1` nhân nhau ra dương), khiến hộp lỗi vẫn qua cổng IoU và lọt nhãn ảo giác vào tập train. `B3` ở `channel_mean_std` (`starter/sim_adapt.py`) gộp toàn bộ 32 chiều về một giá trị scalar chung, làm hỏng bước căn chỉnh từng kênh trong `estimate_real_gap` và `apply_targeted_dr`. `B4` ở `expected_calibration_error` (`starter/mixing.py`) tính trung bình đều qua các bin thay vì nhân trọng số `n_b / N`, khiến sai số ở vài mẫu lẻ tại bin thưa bị phóng đại thành cảnh báo hiệu chuẩn giả.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn): Cả 5 dự đoán ban đầu đều khớp chiều hướng thực nghiệm trên gói dữ liệu `2A202603998`, nhưng số đo cụ thể cho thấy mức độ nghiêm trọng rõ hơn dự tính. Ở câu 1, `leaky_split` đẩy `night_rain` Recall từ `0.7333` lên `0.8636` (`+0.1303`). Sang câu 2, trộn bừa `α = 0.30` làm `night_rain` Recall tụt từ `0.7333` xuống `0.4167` và `day_clear_f1` rơi từ `0.9831` xuống `0.7600`. Đúng như nhận định ở câu 3, oversample ×15 nâng lượt danh nghĩa lên `852.0` nhưng `ESS` thực chỉ đạt `215.27`, kéo `night_rain` Recall lên `0.8667` chứ chưa chạm ngưỡng `0.9667` như nguồn sinh đã lọc cộng `targeted_dr`. Hai nhận định cuối đều khớp số đo: `targeted_dr` bỏ xa `wide_dr` ở `night_rain` Recall (`0.9667` so với `0.8667`), còn tại `α = 0.85` thì `day_clear_f1` sập về `0.8065` khiến `select_mix_ratio` tự động loại ngay từ ngưỡng `0.45`.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`: Cần nạp `results/candidate_v2.json` vào vòng kiểm thử phát lại nhật ký (log replay) theo chuỗi thời gian liên tục thay vì từng khung rời, để kiểm tra xem ngưỡng `0.50` với FPR ban ngày `0.05` có gây báo động giả kéo dài qua nhiều khung kề nhau hay không. Song song, nên chạy đánh giá áp lực trên các cảnh giao mùa (chạng vạng, đèn pha chói ngược, mưa phùn nhẹ) và theo dõi `day_clear` Precision dưới điều kiện camera thực tế trước khi ký phát hành.
