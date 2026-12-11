# Chương 10 · Validation, cross-validation và chọn model

Hyperparameters gồm n_states/n_mixes, feature mode và segmentation; model parameters là π/A/GMM weights, means, variances được học. Grid mặc định S=3…7, M=1…3 = 15 cấu hình.

5-fold theo speaker: giữ 4 speaker validation/16 train mỗi fold. `split_by_speaker` xác minh speaker/hash không giao nhau. Checkpoint mỗi fold có JSON; protocol ghi data/config/code hashes và `--resume` yêu cầu fingerprint giống hệt.

OOF gộp dự đoán mỗi sample một lần khi speaker của sample không nằm trong train. Baseline S6M1 fold đúng 197,185,128,135,145/208; OOF 790/1.040=75,96%; SD population 13,34 điểm %. Holdout 94,71% là split khác; training accuracy 92,12% là đánh giá trên dữ liệu đã fit.

Các fold M6.1 dùng để lựa chọn cả pipeline và S/M, nên 80,67% không independent test. Chưa chạy nested CV; official set chưa có. Tham khảo [MODEL_EVALUATION](../MODEL_EVALUATION.md), [MODEL_SELECTION_FINAL](../MODEL_SELECTION_FINAL.md), [experiments.py:131](../../src/speechlab/experiments.py#L131).

**Câu hỏi:** Vì sao split theo speaker? OOF nghĩa gì? Vì sao kết quả CV sau selection có thể lạc quan? 94,71% khác 75,96% thế nào?
