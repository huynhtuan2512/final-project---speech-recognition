# Chương 15 · Đánh giá

Accuracy = số đoán đúng / số mẫu có nhãn hợp lệ. Confusion matrix: hàng true class, cột predicted class, đường chéo là đúng. `count_matrix` bỏ mẫu lỗi và unlabelled; evaluator xác minh tổng ma trận và số điểm 52/class cho mỗi WAV thành công.

| Chỉ số | Giá trị | Ý nghĩa |
|---|---:|---|
| Holdout baseline | 197/208 · 94,71% | Train E–T, validation A–D |
| Baseline CV | 790/1040 · 75,96%, SD 13,34 | 5-fold speaker OOF |
| Training accuracy | 958/1040 · 92,12% | Chấm lại mẫu đã train |
| Candidate selection CV | 839/1040 · 80,67%, SD 13,28 | Dùng cùng fold chọn pipeline/model |
| Candidate rehearsal | 204/208 · 98,08% | Rehearsal holdout A–D |
| Official test | Chưa có | Chờ dữ liệu giảng viên |

Theo speaker/class và cặp nhầm chỉ là mô tả kết quả; không suy nguyên nhân từ accuracy. Speaker I 10/52 vẫn là điểm cần nghe lại. Dấu hiệu segment ngắn là tương quan quan sát, chưa chứng minh nguyên nhân. Phân tích lỗi phải xem WAV/feature/Viterbi thực.

Code: [evaluation.py:40](../../src/speechlab/evaluation.py#L40), [evaluation.py:96](../../src/speechlab/evaluation.py#L96). Báo cáo: [MODEL_EVALUATION](../MODEL_EVALUATION.md), [ERROR_ANALYSIS](../ERROR_ANALYSIS.md).

**Câu hỏi:** Hàng/cột confusion matrix là gì? Vì sao training accuracy không thay CV? Có thể kết luận nguyên nhân vấn đề speaker I chưa?
