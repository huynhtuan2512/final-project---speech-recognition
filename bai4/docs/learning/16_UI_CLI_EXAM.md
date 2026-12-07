# Chương 16 · UI, CLI và quy trình thi

## CLI

`python -m speechlab.cli` có `audit`, `features`, `smoke`, `search`, `retrain`, `predict`, `evaluate`, `analyze`, `export`; xem [cli.py:18](../../src/speechlab/cli.py#L18). Predict/evaluate nạp bundle đóng băng, không train.

## Streamlit đang có

[app.py:21](../../app.py#L21) có tám màn hình thật:

1. Dataset Explorer: manifest filter theo speaker, nghe WAV.
2. Signal Processing: preprocessing và biểu đồ tín hiệu/feature.
3. MFCC Analysis: matrix T×39 và visualization.
4. Experiments: xem các run holdout/CV đã lưu.
5. Model Analysis: EM/PCA/GMM state artifacts.
6. Word Recognition: upload WAV, predict bằng `bt4-final`, xem score.
7. Evaluation: chạy validation/official với bundle tương ứng, xem metrics/matrix/Viterbi.
8. Export: tạo ZIP từ evaluation hiện chọn.

Một số trang dựa artifact path cố định. `docs/PROJECT_STATUS.md` cảnh báo trang Evaluation có thể hiện run cũ nếu chưa có run mới; ô thư mục mặc định validation có thể gây nhầm khi chuyển official. Vì vậy đây không phải UI quản trị mọi run.

## Tại buổi thi

Cài dependency và mang đủ bundle/env offline từ trước. Lệnh trong [EXAM_RUNBOOK](../EXAM_RUNBOOK.md):

```powershell
python -m speechlab.cli evaluate --model artifacts/models/bt4-final --test-dir data/test_official --run-id exam01
python -m speechlab.cli export --run-id exam01
```

Tên file chuẩn cho ground truth; nếu khác dùng manifest explicit; nếu chưa có nhãn thì `--unlabelled` và không công bố accuracy. Official mode yêu cầu bundle purpose=final. WAV lỗi được ghi status/error; không báo accuracy nếu run không đủ hợp lệ. Official dataset chưa có trong workspace.

**Câu hỏi:** Predict có train không? Khi dùng unlabelled? Vì sao bundle rehearsal không dùng làm official?
