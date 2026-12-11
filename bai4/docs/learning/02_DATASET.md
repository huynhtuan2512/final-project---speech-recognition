# Chương 2 · Dataset, nhãn và chia tập

## Bằng chứng dataset

[docs/DATASET.md](../DATASET.md) ghi audit 1.040 WAV: 20 thư mục speaker A–T, 52 file mỗi speaker; 20 mẫu mỗi class. WAV mono PCM16 16 kHz, dài 0,5625–3,1375 giây. Nhãn được đối chiếu `TextLabels.docx` với `configs/labels.csv`. N15 có năm sample chạm biên PCM16; đây là dấu hiệu clipping, chưa phải kết luận lỗi thu.

Tên chuẩn `A01.wav`: prefix là speaker A, `01` map VC001; label hiển thị đọc từ bảng labels. Parser ở [dataset.py:35](../../src/speechlab/dataset.py#L35); loader/audit ở [dataset.py:72](../../src/speechlab/dataset.py#L72) và [dataset.py:142](../../src/speechlab/dataset.py#L142).

Manifest lưu sample/path/speaker/class/label, format, duration, hash, status. Audit kiểm tra counts, format, corruption, duplicates và hash. Hash phát hiện nội dung WAV trùng giữa partitions; không thể chứng minh hai bản thu khác nhau không phải bản sao đã biến đổi.

```mermaid
flowchart LR
 T[TextLabels.docx] --> L[configs/labels.csv]
 W[WAV] --> M[load_manifest]
 L --> M
 M --> A[audit: counts, WAV, hash]
 A --> O[manifest.csv + audit.json]
```

## Split và ngăn leakage

Holdout baseline: E–T (16 speaker, 832 WAV) train; A–D (4 speaker, 208 WAV) validation. 5-fold: A–D, E–H, I–L, M–P, Q–T luân phiên validation; mỗi fold 832/208. `split_by_speaker` xác nhận speaker và WAV hash không giao nhau ([experiments.py:18](../../src/speechlab/experiments.py#L18)).

`train_bank` chỉ fit StandardScaler trên frames của partition train; validation chỉ transform. Cache lưu raw feature trước scaler; cache key có hash WAV, feature code fingerprint và preprocessing/config ([features.py:82](../../src/speechlab/features.py#L82)). Dự đoán chỉ nhận tín hiệu; filename/manifest label chỉ dùng đánh giá.

## Hỏi đáp

1. Vì sao chia ngẫu nhiên từng file có thể làm CV lạc quan?
2. Scaler fit ở đâu và transform ở đâu?
3. Filename label có được truyền vào `ranked_scores` không?
4. Hash trùng giữa split gợi ý rủi ro gì?
