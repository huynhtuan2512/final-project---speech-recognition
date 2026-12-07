# Trạng thái BT4 sau refactor

Commit `99bef3f` là bố cục chính thức. Mã thuật toán, bundle và run cũ được giữ nguyên. Bằng chứng mới nằm trong `results/bt4-post-refactor/`.

M6 đã hoàn tất audit dữ liệu và leakage, grid holdout và 5-fold, phân tích lỗi, kiểm tra bundle/EM, xử lý tương thích NumPy qua pin kiểm chứng riêng, CLI rehearsal và Streamlit. Lần rà soát mới có **14 pytest đạt**, `pip check` đạt và AppTest render đủ **tám màn hình**. [Pytest](../results/bt4-post-refactor/pytest.log) · [AppTest](../results/bt4-post-refactor/streamlit.log)

## Checkpoint

| Run | Đã có | Tương thích resume hiện tại |
| --- | --- | --- |
| `bt4-m6-cv` | 75/75 lượt, 15 cấu hình × 5 fold | Có. Dữ liệu, cấu hình và hash mã khớp |
| `bt4-validation` | 15/15 lượt, holdout A–D | Có. Dữ liệu, cấu hình và hash mã khớp |
| `bt4-holdout` | 15/15 lượt lịch sử | Hash mã cũ khác, CLI hiện tại sẽ từ chối resume |

Không còn task cần chạy. Lần này kiểm tra snapshot và tính lại xếp hạng trong bộ nhớ, tránh ghi lại bảng tổng hợp cũ. Bản `search/` trong các thư mục HTML giải nén chỉ chứa kết quả báo cáo. [Chi tiết checkpoint](../results/bt4-post-refactor/checkpoints.json)

## Streamlit và kế hoạch M7

| Màn hình | Đang hoạt động | Hạng mục M7 |
| --- | --- | --- |
| Dataset Explorer | Chọn speaker, xem manifest, nghe WAV | Tìm theo lớp/từ và hiện trạng thái audit, dữ liệu thiếu |
| Signal Processing | Waveform, phân đoạn, STE/ZCR, xuất PNG | Zoom vùng giữ lại, hiện mốc đầu/cuối và đơn vị |
| MFCC Analysis | Bảng T×39, heatmap, spectrogram | Chọn block tĩnh/delta/delta-delta, giảm lặp hình với Signal Processing |
| Experiments | Baseline/CV, bảng fold, heatmap | Làm nổi protocol, hạng, fold hợp lệ và số model chạm trần EM |
| Model Analysis | EM, PCA, chọn lớp và hình GMM state | Hiện lý do dừng và số vòng ngay cạnh biểu đồ từng lớp |
| Word Recognition | Upload WAV, nhãn và 52 điểm Forward | Hiện bundle, top-k, Viterbi tùy chọn và đơn vị điểm |
| Evaluation | Chạy rehearsal/official, xem kết quả, ma trận và Viterbi | Đổi đường dẫn mặc định theo chế độ, hiện split/run ID, hỗ trợ explicit manifest và unlabelled như CLI |
| Export | Tạo và tải ZIP từ kết quả trong phiên | Cho chọn run đã lưu, hiện split và nội dung ZIP |

Ưu tiên lỗi dễ gây nhầm khi thi. Chọn official hiện có thể giữ đường dẫn mặc định rehearsal. Màn Evaluation mặc định hiển thị run lịch sử khi chưa có kết quả mới trong phiên. M7 cần đưa các trạng thái này lên đầu màn hình và xử lý thông báo thiếu artifact. AppTest xác minh render; smoke trình duyệt sau refactor xác minh upload WAV và nhận dạng. [Smoke trình duyệt](../artifacts/logs/layout-refactor/streamlit.log)

## Chưa nghiệm thu

R06, R07, R09 và R10 có bằng chứng rehearsal, còn chờ tập chính thức. R11–R12 còn phần tài liệu và chia sẻ khi nộp bài. [Đối chiếu yêu cầu](REQUIREMENTS_TRACEABILITY.md)


## M7 · Research Studio và chạy thi

Optimized E3 + S5M2 là lựa chọn mặc định. Hồ sơ compatibility bên ngoài bundle kiểm môi trường, fingerprint source và 236 checksum. Exam Mode yêu cầu Compatible, nguồn dữ liệu tường minh và xác nhận bộ WAV do giảng viên cấp. Evaluation và Export dùng Run ID. Hai rehearsal A–D tái lập kết quả M6.1. Official Test chờ bộ dữ liệu.

[Hướng dẫn UI](UI_GUIDE.md) · [Chạy thi](EXAM_RUNBOOK.md) · [Nghiệm thu](M7_ACCEPTANCE.md)
