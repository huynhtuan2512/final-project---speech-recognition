# Chương 7 · Gaussian Mixture Model

Gaussian chéo D chiều có mean `μ∈R^D` và variance `v_d>0`; không mô hình hóa covariance chéo. State j có emission `b_j(x)=Σ_m w_jm N(x;μ_jm,diag(v_jm))`, với weights không âm và tổng bằng một.

Project D=39. Tham số có shape `weights[S,M]`, `means[S,M,39]`, `covars[S,M,39]`. S5M2 có 10 Gaussian components cho mỗi từ. Mỗi mixture mô tả một cụm trong phân phối state; không nhất thiết là phoneme.

[`initialize_emissions`](../../src/speechlab/model.py#L93) chia từng utterance đều theo thời gian thành S đoạn, gom frame cùng state; nếu M>1 chạy KMeans trong các frame đó. Weights theo tỷ lệ frame, means/variance theo cụm; variance floor 0,01.

`WordHMM` tùy biến emission likelihood và M-step; hmmlearn vẫn cung cấp cơ chế HMM/EM. PCA 2D chỉ là phép chiếu: ellipse covariance là covariance chiếu của mô hình 39D, không phải phân phối đầy đủ. Xem [model.py](../../src/speechlab/model.py#L24), [analysis.py](../../src/speechlab/analysis.py#L56).

**Câu hỏi:** diagonal covariance giả định gì? S5M2 có shapes nào? Vì sao ellipse PCA không thể thay thế covariance 39 chiều?
