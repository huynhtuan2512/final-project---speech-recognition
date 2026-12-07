# SpeechLab-BT4

Trong repo nhóm, chạy từ thư mục `bai4/`. Bốn bundle và hồ sơ compatibility có sẵn. Nhận dạng một WAV mới dùng bundle đóng băng với môi trường đã cài. Dataset ghi âm, TextLabels gốc và tài liệu tham khảo phân phối riêng khi được phép. Đặt dataset tại `data/Dataset_NhanDangTuRoiRac/` để dùng Dataset Explorer và toàn bộ kiểm thử. Xem [kiểm tra tích hợp Git](docs/GIT_INTEGRATION.md).

Nhận dạng từ rời rạc độc lập người nói bằng MFCC 39 chiều và một mô hình GMM-HMM cho mỗi lớp. Class order cố định từ VC001 đến VC052. CLI chạy trên Windows và dùng được ngoại tuyến sau khi cài dependencies.

## Môi trường và dữ liệu

Chạy lệnh từ thư mục chứa `pyproject.toml`. Môi trường đã xác minh dùng Python 3.14.0 trên Windows x64.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-win-py314.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest
```

Cài xong trước buổi thi. Khi môi trường hiện hành không có wheel tương thích cho hmmlearn 0.3.3, pip cần công cụ build C++ tương ứng để cài package. Môi trường được kiểm tra trong workspace này dùng bản hmmlearn 0.3.3 cp314 đã có trên máy và không cần tải gói khi chạy CLI.

WAV train và `TextLabels.docx` nằm trong `data/Dataset_NhanDangTuRoiRac/`. `configs/bt4.yaml` đặt thông số trích đặc trưng, lưới siêu tham số và cách chia speaker.

## Audit, validation và huấn luyện lại

```powershell
$pythonBt4 = ".\.venv\Scripts\python.exe"
& $pythonBt4 -m speechlab.cli audit --output results/audit
& $pythonBt4 -m speechlab.cli features --output results/features
& $pythonBt4 -m speechlab.cli smoke --subset --output results/smoke-subset
& $pythonBt4 -m speechlab.cli smoke --output results/smoke-full
& $pythonBt4 -m speechlab.cli search --protocol holdout --run-id validation01
& $pythonBt4 -m speechlab.cli retrain --search-run validation01 --model-id final02
```

`--protocol holdout` giữ A–D để validation và dùng E–T để fit scaler và mô hình trong quá trình tìm kiếm. `--protocol cv` chạy đủ năm fold theo config. Dùng `--resume` với cùng `--run-id`, protocol, cấu hình và dữ liệu để dùng lại các fold đã hoàn tất. Chọn ID mới cho run mới.

Kết quả thực nghiệm đã chạy trên workspace được ghi tại [docs/RESULTS_BT4.md](docs/RESULTS_BT4.md). Bundle `artifacts/models/bt4-final/` chứa 52 mô hình, scaler, nhãn, cấu hình đã cố định và lịch sử EM. Giữ nguyên cả thư mục bundle khi chuyển máy. Mô hình dùng file NPZ số, nạp với `allow_pickle=False`.

## Kiểm thử tại buổi thi

Đặt WAV mới của giảng viên trong `data/test_official/` rồi chạy các lệnh dưới đây từ môi trường đã cài. Runner đọc bundle và sử dụng cùng preprocessing, MFCC và scaler của train.

```powershell
& $pythonBt4 -m speechlab.cli predict --model artifacts/models/bt4-final --wav "data/test_official/X/X01.wav" --top 5
& $pythonBt4 -m speechlab.cli evaluate --model artifacts/models/bt4-final --test-dir data/test_official --run-id exam01
& $pythonBt4 -m speechlab.cli export --run-id exam01
```

Tên tệp chuẩn như `X01.wav` cung cấp nhãn đúng cho phép đánh giá. Với tên khác chuẩn, thêm `--manifest labels-test.csv` có cột `relative_path,speaker_id,class_id` và một hàng cho mỗi WAV. Dùng `--unlabelled` khi chưa có nhãn đúng. Khi tệp lỗi hoặc hash trùng với WAV train, runner ghi lỗi cạnh dự đoán và trả mã thoát khác 0. Mã speaker trùng được ghi riêng vì mã có thể được dùng lại cho người khác.

CLI xuất `predictions.csv`, `scores.csv`, `metrics.json`, ma trận nhầm lẫn 52×52 và tối đa năm cặp CSV/PNG Viterbi với seed cố định 42. Điểm nhận dạng là log-likelihood Forward. Giải nén ZIP kết quả và mở `index.html` để xem báo cáo ngoại tuyến.

## Phân tích và diễn tập

```powershell
& $pythonBt4 -m speechlab.cli analyze --model artifacts/models/bt4-final --run-id analysis01
& $pythonBt4 -m speechlab.cli evaluate --model artifacts/models/bt4-rehearsal --test-dir data/validation-A-D --split validation --run-id rehearsal02
& $pythonBt4 -m speechlab.cli export --run-id bt4-rehearsal-final --analysis-run bt4-inspection --search-run bt4-validation --features-run features-final --archive results/rehearsal-review.zip
```

Bundle diễn tập `bt4-rehearsal` dùng 832 WAV của E–T. Để tạo lại, dùng `retrain --rehearsal` với run đã chọn và sao chép bốn thư mục A–D vào thư mục validation riêng. Gói báo cáo đã tạo là `results/bt4-rehearsal-final.zip`. Nó có bảng chọn mô hình, MFCC, EM, PCA, bộ chọn biểu đồ GMM theo lớp, ma trận nhầm lẫn và bảng dự đoán có bộ lọc.

## Đặc tả

[Cây thư mục, bản đồ di chuyển và kiểm tra sau refactor](docs/PROJECT_LAYOUT.md).

M6 bổ sung [audit kỹ thuật](docs/TECHNICAL_AUDIT.md), [kết quả 5-fold](docs/MODEL_EVALUATION.md), [phân tích lỗi](docs/ERROR_ANALYSIS.md) và [hướng dẫn diễn tập, Streamlit và chạy thi](docs/EXAM_RUNBOOK.md).

[Đề và tài liệu gốc](references/README.md) · [Yêu cầu](docs/REQUIREMENTS.md) · [Thuật toán](docs/ALGORITHM.md) · [Kế hoạch](docs/PLAN.md) · [Nghiệm thu](docs/ACCEPTANCE.md).
