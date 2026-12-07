# M6.1 · Độ ổn định theo người nói

Giữ nguyên các fold A–D, E–H, I–L, M–P và Q–T. Mỗi người nói có 52 dự đoán OOF trong mỗi cấu hình đủ 5 fold. Chọn pipeline bằng accuracy trung bình của cả năm fold, rồi dùng độ lệch chuẩn nhỏ hơn và độ phức tạp thấp hơn để phá hòa. Không có điều chỉnh riêng theo speaker I.

| Arm S6M1 | Đúng của I | Đúng trên tất cả speaker |
| --- | ---: | ---: |
| E0 | 10/52 | 790/1.040 |
| E1 | 13/52 | 784/1.040 |
| E2 | 8/52 | 745/1.040 |
| E3 | 10/52 | 810/1.040 |
| E4 | 10/52 | 779/1.040 |

Ở S6M1, I–L tăng từ 128/208 lên 129/208 với E3. M–P tăng từ 135/208 lên 139/208. Q–T tăng từ 145/208 lên 147/208. Kết quả này cho thấy lợi ích của E3 khác nhau giữa các nhóm. E1 cải thiện ở I nhưng không đứng đầu trên toàn tập. [Kiểm tra WAV theo speaker](DATASET_QUALITY_AUDIT.md) · [Theo speaker và arm](../results/bt4-optimization/ablation-per-speaker.csv) · [Từng fold](../results/bt4-optimization/ablation-folds.csv)

Kết quả OOF được dùng cho lựa chọn cả pipeline lẫn S/M. Chưa chạy nested speaker-wise CV; chênh lệch này mô tả các split M6, chưa xác minh trên tập độc lập. Official test vẫn chờ giảng viên cung cấp.

## Ứng viên E3 + S5M2

So với E0 + S6M1, 14 speaker tăng, 4 giữ nguyên và 2 giảm. O tăng 9 mẫu đúng, R tăng 8, K tăng 7. S giảm 3 và J giảm 2. I vẫn đúng 10/52, nên đây vẫn là ca cần nghe lại.

Trong 52 lớp, 31 lớp tăng, 9 giữ nguyên và 12 giảm. Trước, Tiếp, Lặp, Bài và Tám mỗi lớp đúng thêm bốn WAV. Nhầm A → O giảm từ 4 xuống 1, Lưu → Mục giảm từ 3 xuống 0, trong khi Về → Ngày tăng từ 0 lên 2. Đây là so sánh trên cùng WAV với xác nhận speaker không nằm trong train của fold đã chấm WAV đó. [Theo speaker](../results/bt4-optimization/per_speaker_comparison.csv) · [Theo lớp](../results/bt4-optimization/per_class_comparison.csv) · [Cặp nhầm](../results/bt4-optimization/confusion_changes.csv)
