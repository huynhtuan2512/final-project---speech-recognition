# Chương 4 · Phân đoạn tiếng nói E3

## Baseline và E3

Baseline [`segment`](../../src/speechlab/preprocessing.py#L37) loại DC, chia frame, tính STE/ZCR, ước lượng noise từ hai đầu, chọn threshold có chặn theo peak, lấy anchors và mở rộng biên theo dấu hiệu yếu cùng padding 30 ms.

M6.1 E3 (`adaptive_region`, [robust_features.py:21](../../src/speechlab/robust_features.py#L21)) median-smooth STE ba frame; tìm vùng mạnh quanh peak năng lượng; nối anchor cách nhau tối đa 14 frame; mở rộng qua threshold thấp/hysteresis tối đa 8 frame mỗi phía; padding 50 ms. ZCR hỗ trợ tìm vùng âm vô thanh, không có nghĩa mọi frame ZCR cao đều là speech.

`STE=(1/N)Σx[n]²`; code đổi thành `10 log10(max(STE,1e−12))`. `ZCR=(1/(N−1))Σ 1[sign đổi]`. Voiced vowel thường tuần hoàn; fricative vô thanh có thể năng lượng thấp, ZCR cao. Đây là chỉ dấu, không phải nhãn âm vị.

Ngưỡng cao xác định lõi, ngưỡng thấp mở rộng vùng (hysteresis) để tránh cắt ngắn phần yếu. Padding giữ thêm bối cảnh. Không có ground-truth onset/offset nên không thể khẳng định mọi phụ âm được bảo toàn.

## Kết quả thật

Trên năm fold cố định, S6M1: E0 790/1040 (75,96%), E3 810/1040 (77,88%). Grid E3 chọn S5M2 đạt 839/1040 (80,67%) trên folds dùng model selection. C23 bị thu hẹp từ 0,100–1,855s xuống 0,730–1,235s; ví dụ này cần nghe lại, không tự nó chứng minh cải thiện. Xem [dataset audit](../DATASET_QUALITY_AUDIT.md) và [speaker robustness](../SPEAKER_ROBUSTNESS.md).

**Câu hỏi:** STE và ZCR bổ trợ nhau thế nào? Hysteresis/padding giải quyết vấn đề gì? Vì sao 80,67% không chứng minh chất lượng onset phoneme?
