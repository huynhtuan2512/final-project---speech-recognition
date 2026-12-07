# Yêu cầu BT4
Nguồn chuẩn: K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói.docx, trang 8 (BT4), trang 6 (BT3 được kế thừa), trang 1 (nộp bài, cập nhật 05/12).
| ID | Yêu cầu | Evidence |
|---|---|---|
| R01 | Train 20 speaker A–T, 52 lớp, nhãn TextLabels | manifest, audit |
| R02 | MFCC cố định 39 chiều | shape, cấu hình, heatmap |
| R03 | GMM-HMM mỗi từ; khảo sát nStates trong dải phù hợp và nMixes=1,2,3 | bảng validation |
| R04 | Validation hoặc k-fold CV để chọn mô hình, dùng tập train để hiệu chỉnh | split manifest, scores |
| R05 | Huấn luyện lại mô hình tối ưu trên toàn train (kế thừa BT3) | 52 models, metadata |
| R06 | Dự đoán nhãn từng file test, đối chiếu nhãn tên file | predictions.csv |
| R07 | Accuracy tổng hợp, confusion matrix của mô hình tối ưu | metrics.json, matrix CSV/PNG |
| R08 | EM log-likelihood qua vòng lặp (kế thừa BT3) | em_history.csv, plots |
| R09 | Viterbi tối ưu của 5 mẫu test ngẫu nhiên (cập nhật 03/12) | 5 plots + CSV |
| R10 | Test chính thức do GV cấp đầu buổi, chạy tại chỗ | evaluate CLI, test bundle |
| R11 | Báo cáo step-by-step + hình ảnh, số liệu cụ thể, không báo cáo lý thuyết | report PDF, slide PDF |
| R12 | GitHub có README, dataset, toàn bộ source và dấu vết tiến độ | repo + link TXT |
## Khuyến khích theo cập nhật 05/12
Trực quan hóa EM, GMM state, phân biệt từ trong 2D; diagonal covariance giảm tham số. Dashboard, PCA, top-k, cache, CLI và cross-validation theo speaker là thiết kế đề xuất để phục vụ yêu cầu, không phải tất cả đều bắt buộc.
## Ngoài phạm vi
BT1–3, ASR câu tự do, microphone realtime (tùy chọn sau khi xong), database, deep learning. BT4 là closed-set 52 lớp; VC052 gồm hai tiếng nhưng vẫn là một lớp.
## Mốc nộp của nhóm
11/12/2026 07:00–17:00 chia sẻ GitHub tới ??a ch? gi?ng vi?n theo th?ng b?o l?p; không share không thi. Nộp PDF báo cáo ≤20 trang toàn nhóm, PDF slide, TXT link GitHub vào 20:00–20:05. Bản in bìa mềm đầu buổi thi. Nếu nhóm làm đủ 4 bài, trình bày tối đa 15 phút; đây không phải 15 phút riêng BT4. Không demo thường lệ nhưng phải sẵn sàng nếu GV yêu cầu; BT4 phải chạy test chính thức tại chỗ.
