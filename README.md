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

Speech Recognition là dự án bài tập lớn học phần **Nhận dạng tiếng nói**, tập trung vào xử lý tín hiệu tiếng nói và nhận dạng nguyên âm, từ rời rạc. Dự án gồm bốn bài tập; cấu trúc thư mục và các tệp mã nguồn hiện đang được khởi tạo. Chưa có thuật toán hoặc chức năng nhận dạng được triển khai.

## 2. Mục tiêu thực hiện

- Tổ chức mã nguồn theo các phần dùng chung, trích xuất đặc trưng và mô hình.
- Chuẩn bị cấu trúc lưu dữ liệu, kết quả và tài liệu cho bốn bài tập.
- Dự kiến khảo sát FFT, MFCC, K-means và GMM-HMM theo yêu cầu từng bài.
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

> Các nội dung trên mô tả phạm vi dự kiến theo đề bài, không phải chức năng đã được cài đặt. Chi tiết triển khai đang chuẩn bị.

## 4. Danh sách thành viên và phân công công việc

| STT | Họ và tên | Phân công |
|---:|---|---|
| 1 | Huỳnh Đình Tuấn | Bài 1 và Bài 2 |
| 2 | Châu Văn Thành Đạt | Bài 3 |
| 3 | Phạm Bá Thành | Bài 4 |

GitHub ID của Châu Văn Thành Đạt và Phạm Bá Thành: **[Cập nhật sau]**.

## 5. Thông tin bộ dữ liệu

Dự án dành các thư mục `datasets/vowels/` cho dữ liệu nguyên âm và `datasets/isolated_words/` cho dữ liệu từ rời rạc; mỗi bộ dữ liệu có thư mục `train/` và `test/`. Nguồn, định dạng, quy tắc đặt tên và dữ liệu cụ thể sẽ được cập nhật theo đề bài và bộ dữ liệu được cung cấp. Hiện chưa có dữ liệu nào trong dự án.

## 6. Phương pháp thực hiện từng bài

| Bài | Đặc trưng và phương pháp dự kiến |
|---|---|
| 1 | Phân đoạn tín hiệu, lấy vùng ổn định, FFT với NFFT 512/1024/2048, vector đại diện cho năm nguyên âm và so khớp Euclidean. |
| 2 | MFCC 13 chiều, K-means với K = 2/3/4/5, tâm cụm làm vector đại diện và so khớp Euclidean. |
| 3 | MFCC 13/26/39 chiều; GMM-HMM theo từng nguyên âm; khảo sát 3/4/5 trạng thái và 1/2/3 Gaussian mixture; EM/Baum-Welch, Forward và Viterbi. |
| 4 | MFCC 39 chiều; GMM-HMM cho 52 từ; khảo sát 1–3 Gaussian mixture và lựa chọn số trạng thái theo cấu trúc, số âm vị của từ. |

Các phương pháp trên chưa được triển khai. Quy trình đánh giá dự kiến cho từng bài gồm độ chính xác và ma trận nhầm lẫn.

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
│   │   └── visualization.py
│   ├── features/
│   │   ├── fft_features.py
│   │   └── mfcc_features.py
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
- `numpy`, `scipy`, `librosa`, `matplotlib`, `scikit-learn`, `pandas`, `soundfile`.

Danh sách trên chỉ là các thư viện dự kiến; chưa có thư viện nào được cài đặt từ dự án này.

## 9. Hướng dẫn cài đặt môi trường

Sau khi có Python phù hợp trên máy, có thể tạo môi trường ảo và cài các thư viện dự kiến như sau:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Đây là hướng dẫn cho giai đoạn triển khai sau này; các lệnh cài đặt chưa được chạy trong bước khởi tạo này.

## 10. Hướng dẫn sử dụng và chạy chương trình

Hiện tại các tệp `.py` đều rỗng, vì vậy chưa có chương trình để chạy. Sau khi các bài được triển khai, dự kiến có thể chạy từng bài từ thư mục gốc bằng các lệnh:

```powershell
python src\bai1.py
python src\bai2.py
python src\bai3.py
python src\bai4.py
```

Các lệnh trên chỉ là vị trí chạy dự kiến, chưa thể thực thi chức năng ở trạng thái hiện tại. Cách cung cấp dữ liệu và các tham số chạy sẽ được cập nhật khi có thiết kế triển khai.

## 11. Cấu trúc lưu trữ kết quả

Kết quả dự kiến được tách theo bài trong `results/bai1/`, `results/bai2/`, `results/bai3/` và `results/bai4/`. Hình và bảng phục vụ lưu trữ kết quả có thể được đặt trong `reports/figures/` và `reports/tables/`. Hiện chưa có kết quả hoặc dữ liệu trung gian nào được tạo.

## 12. Kết quả thực nghiệm

**Trạng thái: Chưa thực hiện.** Chưa có kết quả thực nghiệm, độ chính xác hoặc ma trận nhầm lẫn để báo cáo. Mục này sẽ được cập nhật sau khi có dữ liệu và hoàn thành các bài tập.

## 13. Tài liệu tham khảo

- Rabiner, L. R. và Schafer, R. W. (2008), *Introduction to Digital Speech Processing*.
- *Mathematics for Machine Learning*, Chương 11: Gaussian Mixture Models và EM Algorithm.
- Slide *Nhận dạng tiếng nói rời rạc với HMM* – NKDuy.
- Rabiner, L. R. (1989), *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition*.
- Luận văn *Nhận dạng tiếng nói* – LNHuy (2018).
