# BÀI TẬP LỚN – NHẬN DẠNG TIẾNG NÓI

| Thông tin | Nội dung |
|---|---|
| Học phần | Xử lý tiếng nói |
| Phạm vi | Bài 4 – nhận dạng tiếng nói rời rạc |
| Người thực hiện | Phạm Bá Thành |
| GitHub | [Thanhpham0715](https://github.com/Thanhpham0715) |

## 1. Kết quả chính

| Phương pháp | GMM-HMM | Kiểm định chéo theo người nói | Diễn tập A–D |
|---|---|---:|---:|
| Cơ sở (Baseline) | 6 trạng thái, 1 Gaussian mỗi trạng thái | 790/1.040 · **75,96%** | 197/208 · **94,71%** |
| Cải tiến (Optimized) | 5 trạng thái, 2 Gaussian mỗi trạng thái | 839/1.040 · **80,67%** | 204/208 · **98,08%** |

Phương pháp cải tiến dùng phân đoạn thích nghi dựa trên STE và ZCR. Kết quả kiểm định chéo tăng **4,71 điểm phần trăm** so với phương pháp cơ sở. Kiểm định chéo được dùng để chọn cấu hình. Hiện chưa có kết quả trên tập kiểm thử chính thức.

[Xem kết quả theo từng nhóm người nói, ma trận nhầm lẫn và Viterbi](results/README.md).

## 2. Phương pháp

SpeechLab-BT4 nhận dạng 52 từ tiếng Việt rời rạc từ bản ghi của những người nói khác nhau.

- Dữ liệu huấn luyện được tổ chức theo 20 speaker A–T và 52 lớp từ, đối chiếu nhãn với `TextLabels`.
- Đặc trưng gồm 12 MFCC tĩnh cùng log-energy, delta và delta-delta; mỗi frame có 39 chiều.
- Mỗi lớp có một GMM-HMM left-to-right với diagonal covariance. Điểm nhận dạng là log-likelihood Forward; Viterbi dùng để truy vết chuỗi trạng thái.
- Số trạng thái và số mixture được chọn bằng validation/CV theo speaker. Scaler được fit riêng trên phần train của từng fold.
- Mô hình tối ưu được huấn luyện lại trên tập train và lưu trong bundle để dùng khi suy luận.

Đặc tả chi tiết nằm trong [yêu cầu](docs/REQUIREMENTS.md), [mô tả thuật toán](docs/ALGORITHM.md) và [sơ đồ kiến trúc](docs/ARCHITECTURE.md).

## 3. Chọn mô hình để chạy

| Lựa chọn trong ứng dụng | Bộ mô hình cho tập kiểm thử mới |
|---|---|
| **Baseline** | [bt4-final](artifacts/models/bt4-final/) |
| **Optimized** (mặc định) | [bt4-optimized](artifacts/models/bt4-optimized/) |

Mỗi bộ gồm 52 mô hình từ, đã huấn luyện trên toàn bộ 1.040 WAV. Có thể nạp để nhận dạng ngay sau khi cài môi trường.

<details>
<summary>Hai bộ dùng để tái lập kết quả diễn tập A–D</summary>

Ứng dụng dùng `bt4-rehearsal` cho phương pháp cơ sở và `bt4-optimized-rehearsal` cho phương pháp cải tiến. Hai bộ này học trên 832 WAV của người nói E–T để có thể đánh giá riêng 208 WAV của A–D. Số trạng thái và số Gaussian của mỗi phương pháp giữ như bảng kết quả ở trên.

</details>

## 4. Cấu trúc project

```text
SpeechLab-BT4/
├── app.py
├── configs/                 # Cấu hình, nhãn và compatibility profile
├── artifacts/models/        # Mô hình cơ sở và cải tiến, gồm bộ chạy thi và diễn tập
├── data/                    # Dataset huấn luyện BT4 và bảng nhãn gốc
├── docs/                    # Đặc tả, hướng dẫn và báo cáo kỹ thuật
├── references/              # Danh mục tài liệu tham khảo
├── results/                 # Bằng chứng thực nghiệm và biểu đồ đã tạo
├── src/speechlab/           # Audio, đặc trưng, mô hình, CLI và giao diện
└── tests/                   # Kiểm thử project
```

Bộ huấn luyện gồm 1.040 WAV và `TextLabels.docx` gốc nằm tại [data/Dataset_NhanDangTuRoiRac/](data/Dataset_NhanDangTuRoiRac/). Tập kiểm thử chính thức được nạp riêng theo hướng dẫn ở mục 6.

## 5. Cài đặt

Môi trường đã xác minh của project là Python 3.14.0 trên Windows x64. Cài các gói trước khi cần chạy ngoại tuyến:

```powershell
$env:PYTHONUTF8 = "1"
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-win-py314.txt -r requirements-ui.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
.\.venv\Scripts\python.exe -m pip check
```

Các lệnh sau chạy từ thư mục có `pyproject.toml`:

```powershell
$pythonBt4 = ".\.venv\Scripts\python.exe"
& $pythonBt4 -m pytest
& $pythonBt4 -m speechlab.cli predict --model artifacts/models/bt4-optimized --wav "path\to\sample.wav" --top 5
& $pythonBt4 -m streamlit run app.py --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false
```

`predict` chỉ trả dự đoán từ tín hiệu WAV; nhãn trong tên file chỉ được dùng bởi lệnh đánh giá. Bundle và runtime compatibility phải còn nguyên để dùng chế độ thi.

## 6. Đánh giá bộ WAV mới

Đặt dữ liệu tại `data/test_official/`, hoặc truyền đường dẫn thư mục phù hợp. Khi tên file không theo quy ước nhãn, cung cấp manifest có các cột `relative_path,speaker_id,class_id`.

```powershell
$pythonBt4 = ".\.venv\Scripts\python.exe"
& $pythonBt4 -m speechlab.cli evaluate --model artifacts/models/bt4-optimized --test-dir data/test_official --run-id exam01
& $pythonBt4 -m speechlab.cli export --run-id exam01
```

Nếu chưa có ground truth, dùng chế độ `--unlabelled`; accuracy khi đó không được tính. Runner xuất bảng dự đoán, scores, metrics, confusion matrix và tối đa năm đường Viterbi với seed cố định. Xem [EXAM_RUNBOOK.md](docs/EXAM_RUNBOOK.md) để biết quy trình Exam Mode, rehearsal và kiểm tra file lỗi. Không dùng official test để chọn mô hình.

## 7. Tài liệu và kiểm tra nghiệm thu

- [Yêu cầu giảng viên](docs/REQUIREMENTS.md) · [Đối chiếu yêu cầu](docs/REQUIREMENTS_TRACEABILITY.md)
- [Trạng thái project](docs/PROJECT_STATUS.md) · [Kết quả mô hình](docs/MODEL_EVALUATION.md)
- [Audit kỹ thuật](docs/TECHNICAL_AUDIT.md) · [Phân tích lỗi](docs/ERROR_ANALYSIS.md)
- [Hướng dẫn giao diện](docs/UI_GUIDE.md) · [Hướng dẫn buổi thi](docs/EXAM_RUNBOOK.md)
- [Tài liệu tham khảo](references/README.md)

Chạy `pytest` để kiểm tra phần mềm sau khi cài đặt. Kiểm thử đạt không thay thế cho đánh giá trên bộ official test của giảng viên.
