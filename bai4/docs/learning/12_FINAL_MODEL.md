# Chương 12 · Model bundle đã huấn luyện

Bundle inference lưu 52 NPZ model, scaler NPZ, labels CSV, config/manifest/version JSON và EM history JSON/CSV. Arrays số được nạp `allow_pickle=False`. `save_bundle` validate, ghi staging rồi rename, từ chối ghi đè đích tồn tại. `load_bundle` kiểm tra format/fingerprint, đủ class IDs, scaler shape/range và từng model.

- `artifacts/models/bt4-final`: baseline S6M1, train 1040 WAV.
- `artifacts/models/bt4-optimized`: E3+S5M2, retrain 52 model trên 1040 WAV sau model selection.
- Rehearsal bundles: train E–T, thử trên A–D; không phải final.

Manifest có train hash/speakers, validation run và preprocessing metadata. Mang nguyên bundle và môi trường dependency offline đến buổi thi; không cần retrain/Internet. Không nạp pickle không tin cậy.

Code: [persistence.py:29](../../src/speechlab/persistence.py#L29), [load_bundle](../../src/speechlab/persistence.py#L69), [experiments.retrain](../../src/speechlab/experiments.py#L199).

**Câu hỏi:** Bundle lưu gì ngoài weights? Vì sao baseline được giữ? Final được train trên tập nào?
