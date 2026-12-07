# Chương 17 · Câu hỏi bảo vệ

## DSP và features

**Vì sao frame 25 ms/hop 10 ms?** Cấu hình phân tích ngắn hạn; tại 16 kHz là 400/160 samples. Không phải giá trị phổ quát.

**C0 hay log-energy?** Static mặc định C1–C12 + log-energy; ablation riêng dùng C0…C12. Cả hai thêm delta/acceleration để đủ 39.

**STE/ZCR có đảm bảo không cắt phụ âm?** Không. Là heuristic; project không có onset/offset hoặc phoneme label để chứng minh.

## Model

**Có tự cài Baum–Welch?** Không toàn bộ. Dùng hmmlearn GMMHMM; subclass tùy biến mixture statistics/M-step và variance floor.

**Vì sao covariance diagonal?** Ít tham số hơn nhưng bỏ qua covariance giữa chiều.

**Forward hay Viterbi chọn từ?** Forward log-likelihood xếp hạng class; Viterbi giải mã path cho model đã chọn.

## Số liệu

**94,71%?** Baseline holdout A–D, train E–T.

**75,96%?** Baseline 5-fold speaker CV, 790/1040 OOF.

**80,67%?** E3+S5M2 trên fold đã dùng model selection; chưa độc lập.

**98,08%?** Candidate rehearsal A–D với bundle rehearsal train E–T.

**Official accuracy?** Chưa có tập official trong workspace.

**Vì sao không tối ưu speaker I riêng?** Tiêu chí là tổng quát hóa toàn speaker. I vẫn được báo cáo, không loại bỏ; ứng viên cuối vẫn 10/52.

**Giới hạn?** Nested CV chưa chạy, official test chưa có, state không có alignment phoneme, latency được đo một rehearsal nên chưa đủ kết luận tốc độ phổ quát. Trả lời dựa [MODEL_EVALUATION](../MODEL_EVALUATION.md) và [MODEL_SELECTION_FINAL](../MODEL_SELECTION_FINAL.md).
