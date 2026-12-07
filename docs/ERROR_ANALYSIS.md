# M6 · Phân tích 11 lỗi baseline A–D

Bảng lỗi có nhãn đúng, nhãn dự đoán, top 5 điểm Forward, điểm lớp đúng, biên top 1 trừ top 2 và biên phân đoạn. Biên điểm thô phụ thuộc độ dài chuỗi. [Bảng 11 lỗi](../results/bt4-audit/errors.csv) · [Các cặp từ](../results/bt4-audit/confusions.png).

Mỗi cặp đúng → sai xuất hiện một lần. Theo nhãn dự đoán, Sai nhận 3 lỗi từ E, Năm, Tám. Kế, Lại và Mục mỗi nhãn nhận 2 lỗi.

## Lỗi out-of-fold của S6M1

Trong 1.040 dự đoán có 250 lỗi. Các cặp có nhiều lượt nhầm nhất là Tươi → Lui (5), Lặp → Đọc (4) và A → O (4). Lớp Tám đúng 10/20; Bài và Tiếp cùng đúng 11/20. Speaker I đúng 10/52, thấp nhất trong 20 speaker. Các tần suất này giúp chọn mẫu để kiểm tra lại âm thanh và nhãn; chúng chưa giải thích được nguyên nhân nhầm. Điểm top 5 đầy đủ được lưu cho baseline A–D. Checkpoint CV lưu điểm của lớp thắng và dự đoán, nên bảng lỗi OOF dùng đúng dữ liệu đó. [Lỗi OOF](../results/bt4-post-refactor/oof-errors.csv) · [Các cặp nhầm](../results/bt4-post-refactor/oof-confusions.csv) · [Theo người nói](../results/bt4-post-refactor/oof-accuracy-speaker_id.csv) · [Theo lớp](../results/bt4-post-refactor/oof-accuracy-true_id.csv)

## Ví dụ baseline

- **B12 Tiếp → Kế** có biên 2,93, nhỏ nhất trong 11 lỗi. Vùng giữ 0,700–1,575 s gồm đuôi nền sau phần năng lượng mạnh. Viterbi của Kế đến state cuối vào đoạn đuôi. Quan sát này chưa xác định biên âm /p/. [Tín hiệu và MFCC](../results/bt4-audit/errors/B12-features.png) · [Viterbi](../results/bt4-audit/errors/B12-viterbi.png)
- **C23 Lưu → Mục** có biên 472,22. Vùng giữ 0,100–1,855 s chứa một đoạn năng lượng thấp dài trước và sau cụm tiếng nói. Viterbi nán lâu ở state đầu và cuối. Đây là ca nên đánh giá lại độ nhạy của phân đoạn nếu có dữ liệu validation mới. [Tín hiệu và MFCC](../results/bt4-audit/errors/C23-features.png) · [Viterbi](../results/bt4-audit/errors/C23-viterbi.png)
- **C36 Mục → Một** có biên 15,74. Vùng giữ 0,720–1,095 s tập trung hơn C23. MFCC có đoạn đuôi năng lượng thấp và Viterbi đi đến state cuối. Chưa có bằng chứng để kết luận âm cuối bị cắt. [Tín hiệu và MFCC](../results/bt4-audit/errors/C36-features.png) · [Viterbi](../results/bt4-audit/errors/C36-viterbi.png)
