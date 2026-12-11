# BÀI TẬP LỚN – NHẬN DẠNG TIẾNG NÓI

| Thông tin | Nội dung |
|---|---|
| Tên học phần | Xử lý tiếng nói |
| Lớp học phần | 23Nh14 |
| Tên đề tài (bài báo) | Đề tài cuối kì |

## DANH SÁCH THÀNH VIÊN

| STT | Họ và tên | Nội dung phụ trách | GitHub ID |
|---:|---|---|---|
| 1 | Huỳnh Đình Tuấn | Bài 1 và Bài 2 | [huynhtuan2512](https://github.com/huynhtuan2512) |
| 2 | Châu Văn Thành Đạt | Bài 3 | [ChauVanThanhDat] (https://github.com/ChauVanThanhDat)|
| 3 | Phạm Bá Thành | Bài 4 | [Thanhpham0715] (https://github.com/Thanhpham0715)|

## 1. Giới thiệu dự án

Speech Recognition là dự án bài tập lớn học phần **Nhận dạng tiếng nói**, tập trung vào xử lý tín hiệu tiếng nói và nhận dạng nguyên âm, từ rời rạc. Bài 1 dùng FFT và Euclidean; Bài 2 mở rộng nhận dạng nguyên âm bằng MFCC, K-means và Euclidean.

## 2. Mục tiêu thực hiện

- Tổ chức mã nguồn theo các phần dùng chung, trích xuất đặc trưng và mô hình.
- Chuẩn bị cấu trúc lưu dữ liệu, kết quả và tài liệu cho bốn bài tập.
- Triển khai FFT/Euclidean cho Bài 1 và MFCC/K-means/Euclidean cho Bài 2.
- Triển khai GMM-HMM cho Bài 3 và [Bài 4](bai4/README.md).
- Đánh giá các cấu hình bằng độ chính xác và ma trận nhầm lẫn khi phần triển khai được thực hiện.

## 3. Phạm vi và nội dung 4 bài tập

### Bài 1: Nhận dạng nguyên âm không phụ thuộc người nói dùng đặc trưng phổ FFT

- Nhận dạng năm nguyên âm: /a/, /e/, /i/, /o/, /u/, trên dữ liệu nguyên âm theo đề bài.
- Phân đoạn tín hiệu thành nguyên âm và khoảng lặng; chia vùng nguyên âm thành ba phần bằng nhau và lấy phần giữa làm vùng ổn định.
- Trích xuất vector FFT với NFFT = 512, 1024, 2048.
- Tạo năm vector đặc trưng đại diện từ tập huấn luyện; so khớp bằng khoảng cách Euclidean.
- Đánh giá độ chính xác và ma trận nhầm lẫn.

### Bài 2: Nhận dạng nguyên âm không phụ thuộc người nói dùng đặc trưng phổ MFCC

- Sử dụng dữ liệu nguyên âm theo đề bài và trích xuất MFCC có số chiều cố định là 13.
- Dùng K-means phân cụm các vector MFCC, thử K = 2, 3, 4, 5.
- Sử dụng các tâm cụm làm vector đặc trưng đại diện; nhận dạng bằng khoảng cách Euclidean.
- Đánh giá độ chính xác và ma trận nhầm lẫn.

### Bài 3: Nhận dạng nguyên âm không phụ thuộc người nói dùng MFCC và mô hình Markov ẩn

- Sử dụng dữ liệu nguyên âm theo đề bài; trích xuất MFCC với 13, 26, 39 chiều.
- Thử số trạng thái HMM là 3, 4, 5 và số Gaussian mixture là 1, 2, 3.
- Xây dựng GMM-HMM cho từng nguyên âm; huấn luyện bằng EM/Baum-Welch.
- Dùng Forward để tính xác suất chuỗi quan sát và Viterbi để tìm chuỗi trạng thái tối ưu.
- Lựa chọn cấu hình phù hợp; đánh giá độ chính xác và ma trận nhầm lẫn.

### Bài 4: Nhận dạng tiếng nói rời rạc không phụ thuộc người nói dùng MFCC và mô hình Markov ẩn

- Nhận dạng 52 từ đơn; tập huấn luyện gồm 20 người nói có mã từ A đến T.
- Trích xuất MFCC có số chiều cố định là 39; thử số Gaussian mixture từ 1 đến 3.
- Lựa chọn số trạng thái HMM phù hợp với cấu trúc và số âm vị của từng từ; xây dựng GMM-HMM cho các từ.
- Dùng tập huấn luyện để thiết lập và hiệu chỉnh siêu tham số.
- Chuẩn bị khả năng nạp tập kiểm thử mới do giảng viên cung cấp; đánh giá độ chính xác và ma trận nhầm lẫn.

> Bốn bài đã được triển khai. Xem [Bài 3](docs/bai3.md) và [Bài 4](bai4/README.md) để biết cách chạy và kết quả.

## 4. Danh sách thành viên và phân công công việc

| STT | Họ và tên | Phân công |
|---:|---|---|
| 1 | Huỳnh Đình Tuấn | Bài 1 và Bài 2 |
| 2 | Châu Văn Thành Đạt | Bài 3 |
| 3 | Phạm Bá Thành | Bài 4 |

GitHub ID của Châu Văn Thành Đạt và Phạm Bá Thành: **[Cập nhật sau]**.

## 5. Thông tin bộ dữ liệu

Dữ liệu nguyên âm nằm trong `datasets/vowels/`. Hiện tại tập huấn luyện `NguyenAmHuanLuyen-16k` có 28 người nói/140 WAV và tập kiểm thử `NguyenAmKiemThu-16k` có 14 người nói/70 WAV. Các file là mono, 16.000 Hz; chương trình vẫn tự kiểm tra cấu trúc, nhãn và sampling rate mỗi lần chạy. Bản sao trên GitHub có dữ liệu nguyên âm. Bộ dữ liệu huấn luyện Bài 4 gồm 1.040 WAV của 20 người nói và bảng nhãn `TextLabels.docx`, có sẵn tại [bai4/data/Dataset_NhanDangTuRoiRac/](bai4/data/Dataset_NhanDangTuRoiRac/). Xem [mô tả dữ liệu BT4](bai4/docs/DATASET.md) để biết cấu trúc và cách nhận nhãn.

## 6. Phương pháp thực hiện từng bài

| Bài | Đặc trưng và phương pháp dự kiến |
|---|---|
| 1 | Phân đoạn tín hiệu, lấy vùng ổn định, FFT với NFFT 512/1024/2048, vector đại diện cho năm nguyên âm và so khớp Euclidean. |
| 2 | MFCC 13 chiều, K-means với K = 2/3/4/5, tâm cụm làm vector đại diện và so khớp Euclidean. |
| 3 | MFCC 13/26/39 chiều; GMM-HMM theo từng nguyên âm; khảo sát 3/4/5 trạng thái và 1/2/3 Gaussian mixture; EM/Baum-Welch, Forward và Viterbi. |
| 4 | MFCC 39 chiều; GMM-HMM cho 52 từ; khảo sát 1–3 Gaussian mixture và lựa chọn số trạng thái theo cấu trúc, số âm vị của từ. |

Bài 1 dùng FFT và Euclidean. Bài 2 dùng MFCC 13 chiều, K-means riêng cho từng nguyên âm và Euclidean đến các tâm cụm. Bài 3 dùng GMM-HMM cho nguyên âm. Bài 4 dùng MFCC 39 chiều và GMM-HMM cho 52 lớp từ.

## 7. Cấu trúc thư mục dự án

```text
Speech-Recognition/
├── README.md
├── requirements.txt
├── .gitignore
├── datasets/
│   ├── vowels/
│   │   ├── train/
│   │   └── test/
│   └── isolated_words/
│       ├── train/
│       └── test/
├── src/
│   ├── common/
│   │   ├── audio_loader.py
│   │   ├── preprocessing.py
│   │   ├── segmentation.py
│   │   ├── evaluation.py
│   │   ├── visualization.py
│   │   ├── bai2_visualization.py
│   │   ├── bai3_context.py
│   │   └── bai3_visualization.py
│   ├── features/
│   │   ├── fft_features.py
│   │   ├── mfcc_features.py
│   │   └── mfcc_dynamic.py
│   ├── models/
│   │   ├── euclidean.py
│   │   ├── kmeans_model.py
│   │   └── gmm_hmm.py
│   ├── bai1.py
│   ├── bai2.py
│   ├── bai3.py
│   ├── bai3_steps.py
│   ├── bai3_experiments.py
│   └── bai4.py              # File giữ chỗ; mã BT4 nằm trong bai4/
├── bai4/                    # Project BT4 và môi trường Python riêng
├── results/
│   ├── bai1/
│   ├── bai2/
│   ├── bai3/
│   └── bai4/
├── reports/
│   ├── figures/bai3/
│   └── tables/bai3/
└── docs/
    └── bai3.md
```

Các thư mục Python có thể chứa `__init__.py` rỗng để tổ chức package. Những thư mục dữ liệu, kết quả và tài liệu hiện được giữ bằng `.gitkeep`.

## 8. Công nghệ và thư viện dự kiến sử dụng

- Python.
- `numpy`, `scipy`, `librosa`, `soxr`, `matplotlib`, `scikit-learn`, `soundfile`, `hmmlearn`.

Bài 1 sử dụng `numpy`, `scipy`, `matplotlib` và `soundfile`. Bài 2 sử dụng `librosa` để trích xuất MFCC và `scikit-learn` để chạy K-means. Bài 3 dùng thêm `hmmlearn` cho GMM-HMM.

## 9. Hướng dẫn cài đặt môi trường

Môi trường đã kiểm thử với Python 3.11.9. Các phiên bản thư viện tương thích đã chạy thành công được pin trong `requirements.txt`; tạo môi trường ảo sạch và cài như sau:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Không dùng Python hệ thống nếu chưa cài các dependency của project; hãy kích hoạt `.venv` trước khi chạy. Trên máy Windows được quản lý, nếu chính sách bảo mật chặn DLL `soxr_ext`, không tắt/bỏ qua chính sách; hãy dùng Linux/Colab được phép hoặc nhờ quản trị viên phê duyệt dependency.

## 10. Hướng dẫn sử dụng và chạy chương trình

Chạy Bài 1 từ thư mục gốc:

```powershell
python -m src.bai1
```

Pipeline Bài 1 dùng toàn bộ 28 speaker/140 WAV của tập huấn luyện để tạo vector mẫu và 14 speaker/70 WAV của tập kiểm thử để đánh giá; không giữ riêng speaker validation. Ngưỡng phân đoạn được ước lượng một lần bằng Otsu trên log10(STE) (frame 25 ms/400 mẫu) của toàn bộ WAV train; không dùng nhãn test. Khoảng lặng nội bộ ngắn hơn 300 ms được nối. Với mỗi NFFT (512, 1024, 2048), chương trình lấy phổ biên độ FFT chưa chuẩn hóa, tính trung bình các khung trong một phần ba giữa vùng nguyên âm, rồi trung bình vector theo 28 speaker. Nhận dạng bằng khoảng cách Euclidean. Ngoài hình STE, template FFT, accuracy tổng, confusion matrix, PCA và waveform/STE, hình spectrogram đánh dấu vùng nguyên âm/vùng ổn định; các hình bổ sung thể hiện khoảng cách Euclidean cho một test đúng/sai, accuracy từng nguyên âm, hai bin FFT gốc cùng template trung bình, và template trung bình ± độ lệch chuẩn giữa speaker. Kết quả chạy Bài 1 luôn được ghi đè tại `results/bai1/latest/`, không tạo thư mục `run_*` mới; các file baseline và công cụ rà soát STE độc lập không bị ảnh hưởng.

### Chạy Bài 2 – MFCC + K-means

Chạy từ thư mục gốc:

```powershell
python -m src.bai2
```

Bài 2 đọc cấu hình phân đoạn từ `results/bai1/latest/metrics/run_metadata.json`; cần dùng phiên bản Bài 1 mới để tạo metadata này. Metadata cũ trong `results/bai1/validated/run_*` không tương thích. Metadata mới phải xác nhận đủ 28 speaker train/140 WAV, đủ 28 `template_speakers`, và ngưỡng STE trong `parameters` được tính từ toàn bộ WAV huấn luyện. Bài 2 kiểm tra danh sách speaker khớp với tập train hiện tại và không có speaker trùng giữa train và test. Sau khi nạp ngưỡng, Bài 2 dùng đủ 28 speaker train cho cả vector cơ bản và K-means; không cần validation split.

Mỗi file được phân đoạn bằng cùng STE và lấy 1/3 giữa. Librosa trích xuất 13 MFCC theo frame 25 ms, shift 10 ms, cửa sổ Hamming và không padding tâm frame. Mô hình cơ bản tính mean frame cho từng speaker/nguyên âm, rồi lấy trung bình 28 vector speaker; kết quả được lưu trong `predictions/basic_mean_prototype.csv` và `metrics/basic_model_accuracy.csv`, còn đồ thị 5 vector nằm trong `figures/mfcc_mean_by_vowel.png`. Để trực quan hóa mức phân biệt giữa các nguyên âm, `figures/mfcc_2d_training_scatter.png` vẽ các frame MFCC vùng ổn định của tập train trên hai chiều hệ số 2 và 3; các hình `figures/kmeans_clusters_2d_k2.png` đến `k5.png` bổ sung phân cụm và tâm cụm trên cùng hai hệ số, nhưng K-means vẫn fit trên đủ 13 chiều nên các hình này chỉ minh họa. `figures/mfcc_coefficient_distributions.png` so sánh phân bố hệ số MFCC, `figures/mfcc_heatmaps_representative_files.png` minh họa chuỗi MFCC theo frame, `figures/segmentation_examples.png` đánh dấu đoạn nguyên âm và 1/3 giữa; `figures/per_vowel_accuracy_best.png` thể hiện accuracy từng nguyên âm cho K tốt nhất. Các hình này không tham gia phân loại. Với mỗi nguyên âm, K-means dùng toàn bộ vector MFCC frame của cả 28 speaker, fit riêng cho K = 2, 3, 4, 5 với `random_state=42` và `n_init=10`; nhận dạng dùng Euclidean đến toàn bộ tâm cụm.

Mỗi lần chạy ghi kết quả tạm riêng, rồi chỉ thay `results/bai2/latest/` sau khi pipeline hoàn tất thành công; nếu chạy lỗi, kết quả latest trước đó được giữ nguyên. Thư mục gồm model tâm cụm, dự đoán K-means theo từng K, accuracy của mô hình cơ bản và từng K, confusion matrix, precision/recall/F1 và các đồ thị trực quan hóa MFCC, phân đoạn, phân cụm và accuracy. Confusion matrix tô các nguyên âm có số nhận đúng cao nhất và số lỗi cao nhất theo hàng; chú giải ghi tên nguyên âm và số lượng, bao gồm cả các trường hợp đồng hạng. Nếu một file test không phân đoạn hoặc trích xuất được, lỗi của file đó được ghi trong `metrics/test_errors.csv`; accuracy vẫn chia cho toàn bộ 70 file để không bỏ lỗi khỏi mẫu số. `n_mels=40` là cấu hình triển khai của chương trình, không được xem là thông số chính thức của đề nếu tài liệu môn học không quy định.

**Lưu ý phương pháp:** Bài 2 dùng ngưỡng Otsu trên log10(STE) của toàn bộ WAV huấn luyện theo metadata Bài 1 mới; tập test chỉ dùng để đánh giá cuối cùng. Công cụ rà soát STE thủ công bên dưới độc lập và không thay đổi cấu hình pipeline. Accuracy test không được dùng để hiệu chỉnh ngưỡng hoặc mô hình.

### Rà soát ngưỡng STE bằng đánh dấu thủ công

Chạy từ thư mục gốc trong PowerShell:

```powershell
python -m src.ste_manual_tool
```

Nếu Matplotlib không mở được cửa sổ tương tác, chọn backend Tk trước khi chạy:

```powershell
$env:MPLBACKEND = "TkAgg"
python -m src.ste_manual_tool
```

Ở từng fold GroupKFold (seed 42), nhập các WAV đại diện bằng cặp `speaker/nguyên_âm`, phân cách bằng dấu phẩy, ví dụ `01MDA/a, 08MLD/e, 30FTN/u`. Danh sách chỉ gồm speaker thuộc phần train của fold; speaker validation bị loại khỏi lựa chọn. Trên biểu đồ, nhấn `s` rồi kéo chuột trên đồ thị STE để đánh dấu Silence; nhấn `p` rồi kéo để đánh dấu Speech. Nhấn `u` để hoàn tác vùng gần nhất, `Enter` để chuyển sang WAV tiếp theo. Các vùng phải rời nhau và chọn được ít nhất một frame hoàn chỉnh. Công cụ này chỉ hỗ trợ xem/đánh dấu thủ công, không tự chọn T và không chạy phân loại.

STE là tổng bình phương mẫu trên frame 25 ms (400 mẫu tại 16 kHz), không log, không overlap và không padding phần dư cuối. Công cụ không đọc WAV validation/test, không tự phân loại, không dùng Otsu và không chọn T cuối cùng. `threshold_review.csv` chỉ đề xuất khoảng quan sát được `[max(Silence), min(Speech))` khi hai nhóm đã đánh dấu không chồng lấn; nếu thiếu một nhóm hoặc có chồng lấn, sẽ báo không có khoảng tách rõ.

Mỗi lần chạy tạo thư mục mới trong `results/bai1/validated/ste_manual_review_<timestamp>_<id>/` (hoặc dùng `--output-dir` cho thư mục chưa tồn tại). Các file chính gồm `manifest.json`, `manual_segments.csv`, `ste_group_summary.csv`, `ste_distribution.csv`, `threshold_review.csv` và các biểu đồ waveform/STE, histogram theo fold. Kết quả baseline và các run trước không bị ghi đè.

### Chạy Bài 3 – MFCC + GMM-HMM

Chạy từ thư mục gốc, sau Bài 1 và Bài 2:

```powershell
python -m src.bai3                # CV 27 cấu hình theo người nói → huấn luyện lại → test → Viterbi
python -m src.bai3_steps          # 29 hình trực quan từng bước B0–B7 vào reports/figures/bai3/
python -m src.bai3_experiments    # 7 thí nghiệm phụ E1–E7 vào reports/figures/bai3/ và reports/tables/bai3/
```

Bài 3 dùng lại ngưỡng STE của Bài 1 và bộ trích MFCC của Bài 2, quan sát toàn vùng nguyên âm, thêm Δ/ΔΔ (13, 26, 39 chiều) và huấn luyện một GMM-HMM trái→phải cho mỗi nguyên âm (3–5 trạng thái, 1–3 Gauss). Cấu hình được chọn chỉ bằng 4-fold CV chia theo người nói trên tập train, rồi huấn luyện lại trên đủ 140 file. Kết quả mới nhất được ghi vào `results/bai3/latest/` (mô hình `.pkl` không đưa lên repo). Chi tiết, bảng CV và giải thích các hình: [docs/bai3.md](docs/bai3.md).

### Chạy Bài 4 – MFCC 39 chiều và GMM-HMM

Từ thư mục gốc repository, chuyển vào `bai4/` rồi tạo môi trường riêng. Bản BT4 đã được xác minh với Python 3.14.0 trên Windows x64.

```powershell
cd bai4
$env:PYTHONUTF8 = "1"
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-win-py314.txt -r requirements-ui.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Ứng dụng có sẵn bộ mô hình để nhận dạng một WAV hoặc chấm một thư mục WAV. Xem [README BT4](bai4/README.md) để chạy bằng CLI và [hướng dẫn chạy thi](bai4/docs/EXAM_RUNBOOK.md) để chuẩn bị bộ WAV kiểm thử.

Xem [bảng so sánh phương pháp cơ sở và cải tiến của BT4](bai4/results/README.md).

## 11. Cấu trúc lưu trữ kết quả

Kết quả chạy mới nhất của Bài 1 nằm trong `results/bai1/latest/`, gồm bảng dự đoán từng file test, accuracy theo NFFT và từng nguyên âm, confusion matrix, precision/recall/F1, vector mẫu, PCA, STE/waveform và spectrogram được phủ ranh giới vùng. Các biểu đồ mở rộng gồm khoảng cách Euclidean của ví dụ đúng/sai, hai bin FFT gốc, và template trung bình ± độ lệch chuẩn. Mỗi lần chạy thay thế nội dung trong `latest/`; không tạo thư mục run theo timestamp. Các kết quả baseline cũ và thư mục rà soát STE độc lập được giữ nguyên. Kết quả Bài 2 nằm trong `results/bai2/latest/`, Bài 3 trong `results/bai3/latest/`. Kết quả và biểu đồ Bài 4 nằm trong [bai4/results/](bai4/results/).

## 12. Kết quả thực nghiệm

Khi chạy `python -m src.bai1`, chương trình ghi accuracy theo NFFT, dự đoán từng file, confusion matrix của NFFT có test accuracy cao nhất, danh sách nhận dạng sai, khoảng phân đoạn, số frame và model vào `results/bai1/latest/`. Hình ảnh gồm phân phối STE train và ngưỡng Otsu, năm vector FFT nguyên âm trên cùng đồ thị (mỗi NFFT), accuracy theo NFFT, accuracy từng nguyên âm, confusion matrix được tô nổi bật các ô đúng/lỗi nhiều nhất, khoảng cách Euclidean của một test đúng và một test sai, hai bin FFT gốc cùng template, template trung bình ± độ lệch chuẩn speaker, các vector train chiếu PCA, waveform/STE, và spectrogram được phủ vùng nguyên âm/vùng ổn định. Các biểu đồ chỉ phục vụ quan sát, không tham gia phép nhận dạng.

Bài 3 (`python -m src.bai3`): mô hình chọn bằng CV là MFCC 26 chiều (13 + Δ), 4 trạng thái, 3 Gauss/trạng thái (CV 92,86 %), đạt 95,71 % (67/70) trên tập test; BT1 đạt 84,29 %, BT2 K-means tốt nhất (K = 5) đạt 95,71 %. Xem [docs/bai3.md](docs/bai3.md).

## 13. Tài liệu tham khảo

- Rabiner, L. R. và Schafer, R. W. (2008), *Introduction to Digital Speech Processing*.
- *Mathematics for Machine Learning*, Chương 11: Gaussian Mixture Models và EM Algorithm.
- Slide *Nhận dạng tiếng nói rời rạc với HMM* – NKDuy.
- Rabiner, L. R. (1989), *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition*.
- Luận văn *Nhận dạng tiếng nói* – LNHuy (2018).
