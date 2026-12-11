# M6.1 · Ablation MFCC–GMM-HMM

Giữ S6M1 và năm tập speaker cố định. Mỗi fold fit StandardScaler toàn cục chỉ trên 832 WAV train. Chuẩn hóa utterance chỉ dùng frame của chính WAV. Cache raw trước scaler phân tách bằng hash WAV, cấu hình và fingerprint trích đặc trưng. E0 đọc checkpoint M6 đã kiểm chứng cùng dữ liệu và cấu hình.

| Arm | Biến đổi | OOF | SD fold (điểm %) |
| --- | --- | ---: | ---: |
| E0 | C1–C12 + log-energy, segmentation baseline | 790/1.040 · 75,96% | 13,34 |
| E1 | Trừ mean từng chiều trên T×39 | 784/1.040 · 75,38% | 12,48 |
| E2 | E1 và chia SD theo chiều với floor 0,05 | 745/1.040 · 71,63% | 13,54 |
| E3 | Phân đoạn thích nghi STE/ZCR | 810/1.040 · 77,88% | 14,30 |
| E4 | C0–C12, thêm delta và delta-delta, tổng 39 chiều | 779/1.040 · 74,90% | 14,22 |
| E5 | Chia thời gian đều đã có trong baseline, k-means theo state khi M > 1 | Kiểm tra mã, giữ giống nhau giữa các arm | — |
| E6 | Kết hợp thay đổi có lợi qua sàng lọc | Chỉ E3 vượt E0, không có cặp đủ điều kiện | — |

E3 làm mượt STE qua median ba khung, neo quanh vùng năng lượng lớn nhất, nối các anchor cách tối đa 14 khung, mở rộng theo ngưỡng STE thấp và ZCR tối đa tám khung mỗi biên, rồi đệm 50 ms. Đây là một công thức đối chứng với E0. Biện pháp bảo toàn biên là hysteresis, ZCR và padding; chưa có nhãn âm vị để định lượng recall phụ âm. CITA 2017 dùng 12 MFCC + năng lượng + delta + acceleration. Tài liệu Chapter 6 và time-domain lab dùng STE/ZCR để phân tích phân đoạn voiced/unvoiced. [Tài liệu gốc](REFERENCES.md)

E1 chỉ tốt hơn cho một số người nói và kém E0 tổng thể. E2 giảm 4,33 điểm phần trăm; có thể chuẩn hóa phương sai từng utterance làm giảm thông tin phân biệt, chưa có phân tích nhân quả. E4 không cải thiện và vẫn giữ đúng 39 chiều. E1-F3 từng lỗi chia sẻ tệp cache Windows khi ghi đồng thời. Đã giữ checkpoint lỗi riêng, sửa retry giới hạn cho thao tác atomic replace của Windows, và chạy lại đúng fold đó; F3 đạt 131/208. [Lỗi hạ tầng](../results/bt4-optimization/infrastructure-failures/E1-F3.json)

[Bảng ablation](../results/bt4-optimization/ablation_results.csv) · [Từng fold](../results/bt4-optimization/ablation-folds.csv) · [Theo speaker](../results/bt4-optimization/ablation-per-speaker.csv) · [Biểu đồ](../results/bt4-optimization/ablation_accuracy.png).
