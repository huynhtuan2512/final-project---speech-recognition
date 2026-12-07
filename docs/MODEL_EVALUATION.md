# M6 · Đánh giá mô hình

Baseline A–D validation, E–T train giữ nguyên ở **197/208 (94,71%)**. Grid baseline gồm đủ 15 cấu hình. Theo speaker A/B/C/D, số mẫu đúng lần lượt là **52/48/49/48**, mỗi người có 52 mẫu. [Lưới baseline](../results/bt4-audit/baseline-grid.csv) · [Heatmap](../results/bt4-audit/baseline-grid.png) · [Từng lớp](../results/bt4-audit/accuracy-class_id.csv).

## Cross-validation 5-fold

Dùng bốn người validation mỗi fold, 832 WAV train và 208 WAV validation. Chạy 75 lượt với năm worker, giới hạn một luồng BLAS/OpenMP mỗi worker. Cache MFCC dùng chung; các fold lưu JSON ngay khi hoàn tất. Đã chạy lại `--resume` và tái lập lựa chọn từ checkpoint. Tổng thời lượng ghi theo task là **1.092,88 giây**, các task có chạy đồng thời.

| Validation | Đúng / tổng | Accuracy S6M1 |
| --- | --- | --- |
| A–D | 197/208 | 94,71% |
| E–H | 185/208 | 88,94% |
| I–L | 128/208 | 61,54% |
| M–P | 135/208 | 64,90% |
| Q–T | 145/208 | 69,71% |
| OOF | 790/1.040 | 75,96% |

Mean **75,96%**, độ lệch chuẩn tổng thể **13,34 điểm phần trăm**. Không có fold lỗi hoặc mẫu OOF lặp. Có 43 model chạm 100 vòng, gồm 3 model thuộc S6M1. Quy tắc xếp hạng giữ model hữu hạn, hợp lệ ở trần EM và công khai trạng thái. S6M1 tiếp tục thắng nên giữ bundle final đã huấn luyện trên 1.040 WAV. Chênh lệch **18,75 điểm phần trăm** giữa A–D và CV cho thấy A–D đánh giá lạc quan hơn trên bộ dữ liệu này. Các fold thay đổi cả người train lẫn validation, nên chưa quy nguyên nhân cho chất giọng hoặc chất lượng thu.

[Bảng 75 lượt](../results/bt4-audit/cv-folds.csv) · [Xếp hạng 15 cấu hình](../results/bt4-audit/cv-summary.csv) · [Heatmap CV](../results/bt4-audit/cv-grid.png) · [OOF](../results/bt4-audit/cv-oof.csv) · [Confusion OOF](../results/bt4-audit/cv-confusion.png) · [EM và fold lỗi](../results/bt4-audit/cv-verification.json).

## Phân biệt các kết quả

| Loại | Kết quả | Bundle và phạm vi |
| --- | --- | --- |
| Validation holdout | 197/208 · **94,71%** | S6M1 học từ 16 người E–T (832 WAV), chấm trên A–D (208 WAV) |
| Rehearsal | 197/208 · **94,71%** | `bt4-rehearsal` chạy CLI trên cùng A–D. Đây là lần tái lập kết quả holdout để thử quy trình tại chỗ |
| Cross-validation | 790/1.040 · **75,96%** | S6M1, gộp dự đoán của năm bank theo fold. Mỗi WAV được chấm đúng một lần bởi bank loại người nói đó khỏi train |
| Training-set accuracy | 958/1.040 · **92,12%** | `bt4-final` học và được chấm trên cùng A–T. Chỉ số khớp dữ liệu huấn luyện |
| Official test | Chưa có | Tập do GV cấp sẽ chạy bằng `bt4-final` |

Đã đối chiếu đủ 15 bảng dự đoán OOF và định danh mẫu trong từng fold. Bảng mới gộp accuracy baseline, từng fold, mean, độ lệch chuẩn tổng thể và OOF. [Bảng so sánh 15 cấu hình](../results/bt4-post-refactor/accuracy-grid-comparison.csv) · [OOF mọi cấu hình](../results/bt4-post-refactor/oof-all-configs.csv) · [Dự đoán trên train](../results/bt4-post-refactor/training-predictions.csv) · [Kết quả xác minh](../results/bt4-post-refactor/verification.json)
