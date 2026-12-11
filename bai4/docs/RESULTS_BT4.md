# Bằng chứng thực nghiệm BT4

## Nghiệm thu theo milestone

| Mốc | Bước đã chạy | Kết quả và bằng chứng |
| --- | --- | --- |
| M0 · R01 | `audit` trên WAV gốc với Python 3.14 trong venv | 1.040 WAV khác hash, 20 người nói A–T, 52 lớp, 20 mẫu/lớp. Tất cả mono PCM16 16 kHz, dài 0,5625–3,1375 s. Nhãn khớp DOCX. N15 có 5 mẫu chạm biên PCM16. [Audit](../results/features-final/audit.json) · [Manifest](../results/features-final/manifest.csv) |
| M1 · R02 | `features` trên toàn bộ train | 1.040/1.040 chuỗi hữu hạn T×39, 17–203 khung/bản ghi, tổng 53.589 khung. Kiểm thử vùng vô thanh, khoảng ngắt, âm thanh ngắn/lặng, WAV hỏng hoặc thiếu byte và cache. [Tổng hợp](../results/features-final/feature_summary.json) · [MFCC mẫu](../results/features-final/figures/T52.png) |
| M2 · R03, R05, R08, R09 | `smoke` với 2 lớp rồi 52 lớp, S=3 M=1 | Subset 8/8 mẫu validation. Smoke 52 lớp đúng 183/208. Hệ thống so sánh toàn bộ điểm trước và sau khi nạp bundle, đồng thời kiểm tra đường Viterbi. [Smoke 52 lớp](../results/smoke-final-full/smoke.json) |
| M3 · R03–R05, R08 | `search --protocol holdout` rồi `retrain` | 15 cấu hình × 52 mô hình hợp lệ, 832 WAV từ E–T cho train và 208 WAV từ A–D cho validation. S6M1 hạng nhất với 197/208 đúng (94,71%). Retrain 52 mô hình trên đủ 1.040 WAV. [Bảng chọn mô hình](../results/bt4-validation/summary.csv) · [Bundle](../artifacts/models/bt4-final/manifest.json) · [EM CSV](../artifacts/models/bt4-final/em_history.csv) |
| M4 · R06–R10 | `evaluate --split validation` với bundle riêng học từ E–T | 208 WAV, 10.816 điểm Forward, ma trận 52×52 có tổng 208 và đường chéo 197. Năm Viterbi seed 42, mỗi đường dài đúng số khung. [Metrics](../results/bt4-rehearsal-final/metrics.json) · [Ma trận](../results/bt4-rehearsal-final/confusion_matrix.png) · [Viterbi](../results/bt4-rehearsal-final/viterbi.json) |
| M5 · Bằng chứng R11, hướng dẫn R12 | `analyze`, `export` và `pytest` | Biểu đồ EM cho 52 lớp, PCA trên 1.040 bản ghi, 52 hình GMM/trạng thái, giao diện HTML ngoại tuyến. 13 kiểm thử đạt. [Báo cáo ZIP](../results/bt4-rehearsal-final.zip) · [Kiểm thử](../artifacts/logs/final-pytest.log) |

## Quyết định triển khai

- Lưới validation dùng đầy đủ 3–7 state và 1–3 mixture. Chọn holdout 16/4 để hoàn thành thực nghiệm trong cửa sổ chạy. CLI vẫn có chế độ 5-fold theo speaker và dùng cùng quy tắc fit scaler theo partition.
- Tham chiếu mã HMM mẫu cho cách tổ chức một mô hình mỗi lớp, cách ghép chuỗi với `lengths` và cách chọn argmax. Tiền xử lý MFCC, topology, GMM, cách chia dữ liệu và persistence được triển khai cho BT4.
- Mỗi model final đạt ngưỡng dừng EM trong 14–85 vòng. Tổ hợp hmmlearn 0.3.3 và NumPy 2.5.5 phát cảnh báo API cũ khi huấn luyện. Log EM lưu nguyên cảnh báo. Các bước kiểm tra likelihood, covariance, xác suất chuyển và nạp bundle đều đạt.
- Hai PC của PCA theo bản ghi giải thích 34,78% biến thiên. Biểu đồ GMM dùng PCA theo khung train, trong đó hai PC giải thích 14,06%. Hai phép chiếu phục vụ trực quan hóa.
- Tập kiểm thử chính thức chưa có. Kết quả 94,71% thuộc validation A–D. Báo cáo kết quả ngoại tuyến và Git đã có trong workspace. Báo cáo và slide nộp chung của nhóm cùng bước chia sẻ GitHub nằm ở khâu nộp bài.
