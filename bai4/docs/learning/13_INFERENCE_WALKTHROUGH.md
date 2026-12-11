# Chương 13 · Nhận dạng một WAV

Lệnh `python -m speechlab.cli predict --model BUNDLE --wav FILE --top 5` đi theo call graph: `cli.main` → `predict_file` → `load_bundle` → `recognize` → `transform_recording` → preprocess/E3 nếu bundle cần → MFCC → scaler.transform → `ranked_scores`.

Input model là path WAV + bundle, không gồm filename label. Output JSON có model ID, số frame, predicted label và top-k class/log-likelihood. Ground truth từ manifest chỉ phục vụ evaluation.

Với mỗi lớp c, Forward tính `L_c=log P(X|model_c)` bằng tổng xác suất của các state path. Chọn `argmax_c L_c`. Log-likelihood có thể âm vì là log density tích lũy qua nhiều frame; không phải confidence đã hiệu chuẩn. `L/T` dễ so sánh độ dài, ranking trên cùng utterance không đổi vì mọi lớp dùng cùng T.

```python
audio, features = transform_recording(path, config)
x = scaler.transform(features)       # (T, 39)
ranked = ranked_scores(x, models)    # 52 Forward scores
prediction = ranked[0][0]
```

Đây là tóm tắt logic, không phải output mẫu giả. Để thấy số thật, chạy CLI trên WAV workspace. Tham chiếu [cli.py:46](../../src/speechlab/cli.py#L46), [evaluation.py:23](../../src/speechlab/evaluation.py#L23), [model.py:180](../../src/speechlab/model.py#L180).

**Câu hỏi:** Ground truth tham gia scoring không? Vì sao likelihood âm? Top score có phải xác suất phần trăm?
