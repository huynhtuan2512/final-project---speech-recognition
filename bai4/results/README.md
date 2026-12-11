# Kết quả thực nghiệm Bài 4

Hai phương pháp cùng dùng MFCC 39 chiều trên bộ dữ liệu 52 từ. Phương pháp cơ sở dùng phân đoạn ban đầu và GMM-HMM 6 trạng thái, 1 Gaussian mỗi trạng thái. Phương pháp cải tiến dùng phân đoạn thích nghi dựa trên STE/ZCR và GMM-HMM 5 trạng thái, 2 Gaussian mỗi trạng thái.

| Phép đánh giá | Cơ sở | Cải tiến |
|---|---:|---:|
| Kiểm định chéo 5 lượt theo người nói | 790/1.040 · **75,96%** | 839/1.040 · **80,67%** |
| Diễn tập A–D | 197/208 · **94,71%** | 204/208 · **98,08%** |

Kiểm định chéo dùng để chọn cấu hình. Phương pháp cải tiến dự đoán đúng thêm **49 bản ghi**, tăng **4,71 điểm phần trăm**. Diễn tập giữ riêng 4 người nói A–D và huấn luyện trên 16 người nói E–T. Kết quả kiểm thử chính thức sẽ được ghi sau khi chạy bộ WAV do giảng viên cung cấp.

## Xem bằng chứng theo phương pháp

| Nội dung | Cơ sở | Cải tiến |
|---|---|---|
| Khảo sát số trạng thái và Gaussian | [Bảng 15 cấu hình](bt4-audit/cv-summary.csv) | [Bảng 15 cấu hình](bt4-optimization/grid_results.csv) |
| Dự đoán ngoài lượt huấn luyện của 1.040 WAV | [Bảng dự đoán](bt4-optimization/baseline-oof.csv) | [Bảng dự đoán](bt4-optimization/selected-oof.csv) |
| Ma trận nhầm lẫn kiểm định chéo | [Ma trận cơ sở](bt4-optimization/baseline-confusion.png) | [Ma trận cải tiến](bt4-optimization/selected-confusion.png) |
| Diễn tập A–D | [Kết quả](bt4-m61-rehearsal-baseline/metrics.json) · [Viterbi](bt4-m61-rehearsal-baseline/viterbi.json) | [Kết quả](bt4-m61-rehearsal/metrics.json) · [Viterbi](bt4-m61-rehearsal/viterbi.json) |

[So sánh theo từng nhóm người nói](bt4-optimization/fold_comparison.csv) · [Biểu đồ độ chính xác theo người nói](bt4-optimization/speaker_accuracy_comparison.png) · [Phân tích lựa chọn cấu hình](../docs/MODEL_SELECTION_FINAL.md)

[Quay lại hướng dẫn chọn mô hình và chạy Bài 4](../README.md).
