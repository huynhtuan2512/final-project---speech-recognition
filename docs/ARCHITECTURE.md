# Kiến trúc và hợp đồng triển khai
Python modular monolith, CLI là nguồn sự thật, Streamlit chỉ gọi service và đọc artifact. Không phụ thuộc UI trong core. Layout đề xuất:
```
src/speechlab/{dataset,preprocessing,features,model,training,experiments,evaluation,visualization,persistence,cli}.py
app.py
configs/bt4.yaml
configs/labels.csv
data/Dataset_NhanDangTuRoiRac/
data/test_official/
artifacts/models/<model_id>/
artifacts/cache/
artifacts/logs/
results/<run_id>/
tests/
references/
```
Interfaces: load_manifest(root, labels)->records; preprocess(wav, cfg)->audio, segmentation metadata; extract_features(audio,cfg)->T×39; fit_model(sequences,cfg)->model,history; train_bank(records,cfg)->bank,scaler; predict(features,bank)->ranked scores; decode(features,model)->path; evaluate(records,bundle)->predictions,metrics; plot_* consumes actual arrays/artifacts. BT3 có thể dùng preprocess/extract_features/fit_model/predict nhưng không cần dependency code BT3; nếu tích hợp sau, thông nhất signature và config; không sửa phần đồng đội.
## CLI
```
python -m speechlab.cli audit --config configs/bt4.yaml
python -m speechlab.cli smoke --config configs/bt4.yaml
python -m speechlab.cli search --config configs/bt4.yaml --run-id cv01
python -m speechlab.cli retrain --search-run cv01 --model-id final01
python -m speechlab.cli predict --model artifacts/models/final01 --wav sample.wav
python -m speechlab.cli evaluate --model artifacts/models/final01 --test-dir data/test_official --run-id exam01
python -m speechlab.cli export --run-id exam01
```
Cài package editable bằng pyproject.toml để CLI chạy từ root. Hỗ trợ --help, exit nonzero khi lỗi, progress từng config/fold, resume, logs. Bundle triển khai dùng `manifest.json`, `config.json`, `labels.csv`, `scaler.npz`, `models/VC001.npz` đến `models/VC052.npz`, hash manifest train, phiên bản và lịch sử EM. Runner xác minh 52 model, số chiều và thứ tự lớp. Mở giao diện báo cáo bằng `index.html` từ gói ZIP của lệnh `export`. Xem [README](../README.md) để chạy các lệnh đã triển khai.
