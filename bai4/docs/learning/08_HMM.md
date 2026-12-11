# Chương 8 · HMM và GMM-HMM

HMM có state ẩn `z₁…z_T`, observation `x₁…x_T`, start distribution π, transition A và emission `b_j(x)` (ở đây là GMM). Giả thiết state kế tiếp phụ thuộc state hiện tại; observation phát ra theo state hiện tại. State là latent, không mặc nhiên là phoneme.

`topology(S)` khởi đầu chắc chắn ở state 0. Mỗi state không cuối có 0,5 self-loop và 0,5 tiến state tiếp theo; state cuối absorbing. Đây là left-to-right monotonic topology, không có skip state. Mỗi class có mô hình riêng; Forward tính tổng xác suất các state paths, còn Viterbi tìm một path tốt nhất.

[`validate_model`](../../src/speechlab/model.py#L114) kiểm tra arrays finite/shape, start state, row sums, topology mask, variance floor, positive weights và tổng weight. [`decode`](../../src/speechlab/model.py#L187) kiểm tra path legal.

**Câu hỏi:** state/observation khác gì? Self-loop mô hình hóa điều gì? Forward khác Viterbi thế nào? Có thể gọi state thứ hai là âm vị thứ hai không?
