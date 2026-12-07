# Chương 14 · Viterbi

Forward cộng xác suất của mọi state path sinh observation; Viterbi tìm một chuỗi state có joint probability lớn nhất. Model dùng Forward để xếp hạng class; sau đó Viterbi decode path cho model dự đoán.

Dynamic programming giữ score tốt nhất tới từng state/frame, cập nhật từ predecessor bằng transition log-probability cộng emission likelihood, rồi backtrack qua backpointer. Project gọi `model.decode(sequence, algorithm='viterbi')`, không tự cài recurrence. [`decode`](../../src/speechlab/model.py#L187) xác thực score finite, path dài T, start state 0, state range và transition hợp lệ.

Evaluation lấy tối đa 5 mẫu với seed 42 bằng `random.Random(seed).sample`. CSV lưu sample/frame/time/state/true/pred/path score; PNG overlay state với waveform. State là latent temporal partition, không được gọi là phoneme khi không có nhãn âm vị. Nguồn: [evaluation.py:64](../../src/speechlab/evaluation.py#L64), [visualization.py:100](../../src/speechlab/visualization.py#L100).

**Câu hỏi:** Forward khác Viterbi? Backpointer làm gì? Path dài bao nhiêu? Vì sao không gán state thành âm vị?
