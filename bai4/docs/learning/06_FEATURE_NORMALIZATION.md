# Chương 6 · Chuẩn hóa đặc trưng

Với mỗi dimension d, StandardScaler áp dụng `z=(x−μ_d)/s_d`; `fit` ước lượng μ, s còn `transform` dùng thống kê đã fit. Trong [`train_bank`](../../src/speechlab/training.py#L21), scaler fit trên toàn bộ frames của partition train rồi transform các utterance train. Validation/test chỉ transform. Fit trên validation cho phép thông tin holdout ảnh hưởng pipeline.

CMN/CMVN trong M6.1 khác global scaler: E1 trừ mean từng chiều cho mỗi utterance; E2 còn chia SD per utterance với floor 0,05. E3 là thay segmentation, không phải normalization.

Kết quả năm fold S6M1: E0 75,96%; E1 75,38%; E2 71,63%; E3 77,88%; E4 C0 74,90%. Vì vậy normalization không mặc định có lợi. Thống kê kết quả: [ABLATION_STUDY](../ABLATION_STUDY.md).

Cache raw trước scaler và có key theo hash nội dung WAV + preprocessing/features/code fingerprint. Cache làm giảm tính toán nhưng không tự ngăn leakage nếu split/scaler dùng sai. Xem [features.py:82](../../src/speechlab/features.py#L82), [robust_features.py:47](../../src/speechlab/robust_features.py#L47).

**Câu hỏi:** fit/transform khác gì? Vì sao scaler fit trên toàn corpus trước CV gây leakage? CMN per utterance khác global scaler thế nào?
