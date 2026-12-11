# M6 · Đối chiếu yêu cầu giảng viên

| Yêu cầu | Bằng chứng |
| --- | --- |
| R01–R02 · Dữ liệu và MFCC | [Audit](TECHNICAL_AUDIT.md), [manifest](../results/bt4-audit/manifest.csv), biểu đồ waveform, STE, ZCR, spectrogram và MFCC |
| R03–R05 · GMM-HMM, chọn mô hình, retrain | [Kết quả 15 cấu hình × 5 folds](MODEL_EVALUATION.md), [bundle final 52 lớp](../artifacts/models/bt4-final/manifest.json) |
| R06–R07 · Nhận dạng và confusion matrix | [Dự đoán rehearsal](../results/bt4-m6-rehearsal/predictions.csv), [ma trận](../results/bt4-m6-rehearsal/matrix_counts.csv) |
| R08 · EM | [Lịch sử EM](../artifacts/models/bt4-final/em_history.csv), [biểu đồ](../results/bt4-inspection/em_convergence.png), [dừng EM trong CV](../results/bt4-audit/cv-verification.json) |
| R09–R10 · Viterbi và runner offline | [Năm mẫu rehearsal](../results/bt4-m6-rehearsal/viterbi.json), [hướng dẫn tại buổi thi](EXAM_RUNBOOK.md). Chờ dữ liệu chính thức. |
| R11–R12 · Sản phẩm nộp | Có tài liệu, mã nguồn, lịch sử Git và báo cáo HTML. PDF, slide và chia sẻ GitHub thuộc bước nộp bài. |

R01–R05 và R08 có bằng chứng nghiệm thu kỹ thuật trong workspace. R06–R07 còn chờ dự đoán từng WAV, accuracy và ma trận trên tập chính thức. R09 còn chờ năm Viterbi từ chính tập đó. R10 đã diễn tập offline nhưng chưa chạy với dữ liệu giảng viên. R11 còn báo cáo PDF và slide PDF nộp chung. R12 có README và lịch sử Git cục bộ; workspace chưa có Git remote để xác minh repo nộp bài, tệp link hoặc việc chia sẻ. [Trạng thái hiện hành](PROJECT_STATUS.md)


## M7 · Bằng chứng tích hợp

| ID | Bằng chứng M7 |
|---|---|
| R01 | Dataset Explorer đọc manifest và audit thật, nghe và lọc WAV. |
| R02 | Studio dùng extractor chính thức của bundle, so E3/baseline và xuất T×39. |
| R03–R05 | Analytics dùng các bảng đã lưu. Inspector đọc model được chọn. |
| R06–R07 | Rehearsal 197/208 và 204/208, bảng dự đoán, 10.816 scores mỗi run, ma trận. Kiểm thử chặn hash trùng train và để accuracy trống. |
| R08 | EM theo lớp, số vòng và stop reason từ bundle. |
| R09 | Năm Viterbi từng rehearsal khớp M6.1. |
| R10 | Exam Mode và CLI M7 kiểm compatibility, ghi Run ID và ZIP. Official test chờ WAV giảng viên. |

[Hồi quy](../results/bt4-m7/regression.json) · [Nghiệm thu](M7_ACCEPTANCE.md)
