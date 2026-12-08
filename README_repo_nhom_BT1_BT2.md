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
- Triển khai GMM-HMM cho Bài 3 (mở rộng trực tiếp từ Bài 2); Bài 4 dự kiến.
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

> Bài 1, Bài 2 và Bài 3 đã được triển khai. Bài 4 hiện vẫn là phạm vi dự kiến.

## 4. Danh sách thành viên và phân công công việc

| STT | Họ và tên | Phân công |
|---:|---|---|
| 1 | Huỳnh Đình Tuấn | Bài 1 và Bài 2 |
| 2 | Châu Văn Thành Đạt | Bài 3 |
| 3 | Phạm Bá Thành | Bài 4 |

GitHub ID của Châu Văn Thành Đạt và Phạm Bá Thành: **[Cập nhật sau]**.

## 5. Thông tin bộ dữ liệu

Dữ liệu nguyên âm nằm trong `datasets/vowels/`. Hiện tại tập huấn luyện `NguyenAmHuanLuyen-16k` có 28 người nói/140 WAV và tập kiểm thử `NguyenAmKiemThu-16k` có 14 người nói/70 WAV. Các file là mono, 16.000 Hz; chương trình vẫn tự kiểm tra cấu trúc, nhãn và sampling rate mỗi lần chạy. Không đưa dữ liệu WAV lên Git.

## 6. Phương pháp thực hiện từng bài

| Bài | Đặc trưng và phương pháp dự kiến |
|---|---|
| 1 | Phân đoạn tín hiệu, lấy vùng ổn định, FFT với NFFT 512/1024/2048, vector đại diện cho năm nguyên âm và so khớp Euclidean. |
| 2 | MFCC 13 chiều, K-means với K = 2/3/4/5, tâm cụm làm vector đại diện và so khớp Euclidean. |
| 3 | MFCC 13/26/39 chiều; GMM-HMM theo từng nguyên âm; khảo sát 3/4/5 trạng thái và 1/2/3 Gaussian mixture; EM/Baum-Welch, Forward và Viterbi. |
| 4 | MFCC 39 chiều; GMM-HMM cho 52 từ; khảo sát 1–3 Gaussian mixture và lựa chọn số trạng thái theo cấu trúc, số âm vị của từ. |

Bài 1 dùng FFT và Euclidean. Bài 2 dùng MFCC 13 chiều, K-means riêng cho từng nguyên âm và Euclidean đến các tâm cụm. Bài 3 giữ nguyên pipeline Bài 2 và thay K-means bằng một GMM-HMM trái→phải (ma trận hiệp phương sai đường chéo) cho mỗi nguyên âm. Bài 4 chưa được triển khai.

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
│   └── bai4.py
├── results/
│   ├── bai1/
│   ├── bai2/
│   ├── bai3/
│   └── bai4/
├── reports/
│   ├── figures/
│   └── tables/
└── docs/
```

Các thư mục Python có thể chứa `__init__.py` rỗng để tổ chức package. Những thư mục dữ liệu, kết quả và tài liệu hiện được giữ bằng `.gitkeep`.

## 8. Công nghệ và thư viện dự kiến sử dụng

- Python.
- `numpy`, `scipy`, `librosa`, `soxr`, `matplotlib`, `scikit-learn`, `soundfile`.

Bài 1 sử dụng `numpy`, `scipy`, `matplotlib` và `soundfile`. Bài 2 sử dụng `librosa` để trích xuất MFCC và `scikit-learn` để chạy K-means. Bài 3 dùng thêm `hmmlearn` (GMMHMM) để huấn luyện Baum-Welch, tính log-likelihood (Forward) và giải mã Viterbi.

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

Pipeline Bài 1 giữ nguyên split dữ liệu 28 speaker/140 WAV train và 14 speaker/70 WAV test. Bên trong train, `GroupShuffleSplit` seed 42 cố định 21 speaker tạo prototype và 7 speaker validation; danh sách được lưu trong `speaker_split.csv`. Phân đoạn dùng STE tuyến tính theo frame 25 ms/400 mẫu, khoảng lặng ngắn hơn 300 ms bên trong speech được nối. Trên 21 speaker prototype, chương trình tạo 25 candidate T từ quantile STE; validation so sánh T kết hợp với phổ FFT gốc hoặc chuẩn hóa L1 theo frame. Chọn cặp normalization/T có accuracy validation trung bình cao nhất trên ba NFFT, rồi chọn NFFT trên cùng validation; không dùng test hoặc Otsu để chọn tham số. Chỉ sau khi khóa cấu hình chương trình mới đọc và đánh giá test; prototype cuối dùng đủ 21 speaker, mỗi người đủ 5 nguyên âm. Mỗi lần chạy tạo thư mục `run_<timestamp>` mới trong `results/bai1/validated/`, không ghi đè baseline hay kết quả cũ.

### Chạy Bài 2 – MFCC + K-means

Chạy từ thư mục gốc:

```powershell
python -m src.bai2
```

Bài 2 đọc ngưỡng STE và cấu hình phân đoạn từ metadata của run Bài 1 đã hoàn tất gần nhất; vì vậy hãy chạy Bài 1 trước nếu chưa có kết quả Bài 1. Bài 1 chọn ngưỡng từ phân bố STE của speaker train prototype và đánh giá các ngưỡng trên 7 speaker validation cũng thuộc train; metadata phải xác nhận `test_used_for_parameter_selection=false`. Bài 2 kiểm tra split metadata khớp đủ 28 speaker train hiện tại và kiểm tra không có speaker trùng giữa toàn bộ train và test. Sau khi cố định ngưỡng, Bài 2 dùng đủ 28 speaker train cho cả vector cơ bản và K-means.

Mỗi file được phân đoạn bằng cùng STE và lấy 1/3 giữa. Librosa trích xuất 13 MFCC theo frame 25 ms, shift 10 ms, cửa sổ Hamming và không padding tâm frame. Mô hình cơ bản tính mean frame cho từng speaker/nguyên âm, rồi lấy trung bình 28 vector speaker; kết quả được lưu trong `predictions/basic_mean_prototype.csv` và `metrics/basic_model_accuracy.csv`, còn đồ thị 5 vector nằm trong `figures/mfcc_mean_by_vowel.png`. Để trực quan hóa mức phân biệt giữa các nguyên âm, `figures/mfcc_2d_training_scatter.png` vẽ các frame MFCC vùng ổn định của tập train trên hai chiều hệ số 2 và 3; biểu đồ này chỉ minh họa, không tham gia phân loại. Với mỗi nguyên âm, K-means dùng toàn bộ vector MFCC frame của cả 28 speaker, fit riêng cho K = 2, 3, 4, 5 với `random_state=42` và `n_init=10`; nhận dạng dùng Euclidean đến toàn bộ tâm cụm.

Mỗi lần chạy lưu vào thư mục mới `results/bai2/run_<timestamp>_<id>/`, gồm model tâm cụm, dự đoán K-means theo từng K, accuracy của mô hình cơ bản và từng K, confusion matrix, precision/recall/F1, đồ thị MFCC trung bình, scatter plot 2D MFCC và đồ thị accuracy. Confusion matrix tô các nguyên âm có số nhận đúng cao nhất và số lỗi cao nhất theo hàng; chú giải ghi tên nguyên âm và số lượng, bao gồm cả các trường hợp đồng hạng. Nếu một file test không phân đoạn hoặc trích xuất được, lỗi của file đó được ghi trong `metrics/test_errors.csv`; accuracy vẫn chia cho toàn bộ 70 file để không bỏ lỗi khỏi mẫu số. `n_mels=40` là cấu hình triển khai của chương trình, không được xem là thông số chính thức của đề nếu tài liệu môn học không quy định.

**Lưu ý phương pháp:** slide `Chapter6_SPEECH SIGNAL PROCESSING_NKDuy.pdf` hiện có ở thư mục gốc. Pipeline chọn STE threshold bằng accuracy của 7 speaker validation thuộc tập train; công cụ rà soát STE thủ công bên dưới vẫn độc lập và không thay đổi cấu hình pipeline. Tối ưu validation không đảm bảo accuracy test vượt 80%; kết quả test chỉ được báo cáo sau khi cấu hình đã khóa.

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

### Chạy Bài 3 – MFCC + GMM-HMM (mở rộng Bài 2)

Chạy từ thư mục gốc, sau khi đã chạy Bài 1 và Bài 2 (Bài 3 đọc ngưỡng STE như Bài 2 và đọc kết quả Bài 2 gần nhất để so sánh):

```powershell
python -m src.bai1
python -m src.bai2
python -m src.bai3
```

**Những gì giữ nguyên từ Bài 2:** cùng tập `NguyenAmHuanLuyen-16k` (28 người/140 WAV) và `NguyenAmKiemThu-16k` (14 người/70 WAV), cùng hàm phân đoạn STE và ngưỡng lấy từ metadata Bài 1, cùng hàm trích MFCC librosa (`extract_mfcc_frames`: frame 25 ms, shift 10 ms, Hamming, 40 mel), cùng cách ghi kết quả (`predictions/`, `metrics/`, `figures/`, `models/`, ma trận nhầm lẫn có highlight theo cùng quy tắc). Mã Bài 2 không bị sửa.

**Điểm thay đổi:** K-means của mỗi nguyên âm được thay bằng một GMM-HMM:

1. Chuỗi quan sát của một file là chuỗi vector MFCC theo khung trên **toàn bộ vùng nguyên âm** đã phân đoạn. N_MFCC = 13 (đúng đặc trưng Bài 2), 26 (+ delta), 39 (+ delta + delta-delta; cửa sổ ±2 khung). Không dùng 1/3 giữa như Bài 2 vì với ngưỡng STE hiện tại vùng này chỉ có 5–13 khung, không đủ cho HMM 5 trạng thái (thử nghiệm 1/3 giữa cho CV chỉ ~85%). Có thể chạy lại phương án này bằng `python -m src.bai3 --region stable` (chỉ hỗ trợ khi mọi file có ≥ 5 khung).
2. Mỗi nguyên âm một HMM trái→phải (Bakis, π = [1,0,…], khởi tạo a_ii = a_i,i+1 = 0,5), phát xạ GMM với covariance đường chéo, khởi tạo bằng chia đều chuỗi theo trạng thái, huấn luyện bằng EM (Baum-Welch, tối đa 100 vòng, tol 1e-3).
3. Nhận dạng: nhãn = argmax_v log P(O | λ_v) trên 5 HMM.
4. **Lựa chọn mô hình:** lưới N_MFCC ∈ {13, 26, 39} × nStates ∈ {3, 4, 5} × nMixes ∈ {1, 2, 3} (27 cấu hình), đánh giá bằng 4-fold cross-validation chia theo người nói (`GroupKFold`, 7 người/fold) chỉ trên tập huấn luyện. Chọn cấu hình có độ chính xác CV trung bình cao nhất; hoà thì chọn mô hình ít tham số hơn. Sau đó **re-train** cấu hình tối ưu trên toàn bộ 28 người huấn luyện rồi mới đọc tập kiểm thử.

Kết quả mỗi lần chạy nằm trong `results/bai3/run_<timestamp>_<id>/`:

| File | Nội dung |
|---|---|
| `metrics/cv_accuracy_by_config.csv`, `figures/cv_accuracy_heatmap.png` | Bảng độ chính xác CV theo {N_MFCC, nStates, nMixes} (bước chọn mô hình) |
| `metrics/em_loglik_history.csv`, `figures/em_loglik_convergence.png` | Log-likelihood của EM qua từng vòng lặp cho HMM mỗi nguyên âm |
| `predictions/predictions_best.csv` | Nhãn dự đoán, 5 log-likelihood và Đúng/Sai của từng file test |
| `metrics/test_accuracy_best.csv`, `metrics/confusion_matrix_best.csv`, `figures/confusion_matrix_best.png`, `metrics/per_class_metrics_best.csv` | Độ chính xác tổng hợp, ma trận nhầm lẫn (highlight) của mô hình tối ưu |
| `predictions/viterbi_5_test_samples.csv`, `figures/viterbi_5_test_samples.png` | Chuỗi trạng thái Viterbi trên 5 file test ngẫu nhiên (seed 42) |
| `metrics/comparison_bai2_vs_bai3.csv`, `metrics/comparison_per_file_bai2_vs_bai3.csv`, `figures/comparison_bai2_vs_bai3.png` | So sánh với run Bài 2 gần nhất, tổng hợp và từng file |
| `metrics/test_accuracy_all_configs_reference.csv` | Chỉ để tham khảo: độ chính xác test của cả 27 cấu hình (không dùng để chọn mô hình) |
| `models/hmm_best.pkl`, `metrics/run_metadata.json` | Mô hình đã huấn luyện và toàn bộ cấu hình của lần chạy |

Thời gian chạy khoảng 3 phút trên máy 4 nhân (`--jobs` để đổi số tiến trình song song).

Bài 4 chưa được triển khai:

```powershell
python src\bai4.py
```

## 11. Cấu trúc lưu trữ kết quả

Kết quả baseline hiện có được giữ trong `results/bai1/`. Mỗi lần chạy Bài 1 lưu riêng trong `results/bai1/validated/`; mỗi lần chạy Bài 2 lưu riêng trong `results/bai2/`. Mỗi lần chạy Bài 3 lưu riêng trong `results/bai3/`. Thư mục `results/bai4/` dành cho Bài 4.

## 12. Kết quả thực nghiệm

Khi chạy `python -m src.bai1`, các kết quả được ghi trong thư mục run riêng dưới `results/bai1/validated/`. Khi chạy `python -m src.bai2`, vector cơ bản và K-means được fit trên MFCC frame của đủ 28 speaker train trước khi test được đọc; dự đoán, accuracy, confusion matrix và biểu đồ được ghi trong thư mục run riêng dưới `results/bai2/`. Các số liệu được tính lại từ WAV khi chạy.

Kết quả lần chạy tham chiếu (08/12/2026, Python 3.11, phiên bản thư viện trong `requirements.txt`):

| Mô hình (tập test 14 người/70 file) | Độ chính xác |
|---|---|
| BT2: MFCC-13 + 1 vector trung bình/nguyên âm | 82,86% (58/70) |
| BT2: MFCC-13 + K-means, K = 2 / 3 / 4 / 5 | 90,00% / 90,00% / 92,86% / 92,86% |
| **BT3: GMM-HMM, N_MFCC = 26, 5 trạng thái, 1 Gauss/trạng thái** (CV 93,57% ± 1,24) | **97,14% (68/70)** |

Bài 3 nhận đúng 4 file mà K-means K=4 nhận sai (32MTP/a, 33MHP/e, 34MQP/e, 40MHS/o) và sai thêm 1 file (42FQT/i → /u/); 2 file sai còn lại là 35MMQ/a → /o/ và 42FQT/i → /u/.

## 13. Tài liệu tham khảo

- Rabiner, L. R. và Schafer, R. W. (2008), *Introduction to Digital Speech Processing*.
- *Mathematics for Machine Learning*, Chương 11: Gaussian Mixture Models và EM Algorithm.
- Slide *Nhận dạng tiếng nói rời rạc với HMM* – NKDuy.
- Rabiner, L. R. (1989), *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition*.
- Luận văn *Nhận dạng tiếng nói* – LNHuy (2018).
