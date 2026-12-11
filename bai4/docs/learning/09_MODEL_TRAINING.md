# Chương 9 · Huấn luyện 52 mô hình

`load_sequences` nạp MFCC theo sample_id. `train_bank` fit scaler train-only, transform từng sequence rồi nhóm theo class. Với một từ, các matrix T×39 được nối bằng `vstack`; vector `lengths` ghi độ dài từng utterance để HMM không nối cuối file này vào đầu file khác.

`new_model` khởi tạo `WordHMM` kế thừa hmmlearn `GMMHMM`, covariance `diag`, log implementation và topology trái-sang-phải. `initialize_emissions` chia thời gian đều theo state, chạy KMeans trong state khi có nhiều mixture. `.fit(X,lengths)` thực hiện EM/Baum–Welch bằng thư viện; subclass xử lý mixture likelihood/statistics, variance floor và component rỗng. Nhóm không tự viết toàn bộ forward-backward.

Monitor lưu likelihood mỗi vòng. Dừng do tolerance khác dừng do `max_iter`; report `stop=max_iter` không nên gọi là đã hội tụ theo tolerance. Mỗi model được kiểm tra finite, covariance và transition; warning được ghi. Retry seed cấu hình chỉ với lỗi ValueError; nếu class thiếu thì fold thất bại thay vì chấm 51 class.

Code: [training.py:12](../../src/speechlab/training.py#L12), [model.py:74](../../src/speechlab/model.py#L74), [fit_model](../../src/speechlab/model.py#L140).

**Câu hỏi:** `lengths` bảo vệ điều gì? Phần nào dùng hmmlearn? Max iteration có đồng nghĩa hội tụ không? Xử lý thế nào khi model class lỗi?
