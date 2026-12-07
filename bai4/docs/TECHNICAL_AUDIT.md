# M6 · Rà soát kỹ thuật BT4

| Hạng mục | Rà soát và bằng chứng |
| --- | --- |
| Đọc audio | `audio.py` kiểm tra RIFF/RIFX, kích thước và chunk data. `preprocessing.py` đọc float64, trộn kênh, resample polyphase khi cần và trừ DC. Toàn bộ train là mono 16 kHz. |
| Phân đoạn | Khung 25 ms, bước 10 ms. Dùng STE, ước lượng nhiễu ở biên, ZCR để mở rộng quanh vùng có tiếng và padding 30 ms. Giữ nguyên khoảng ngắt bên trong vùng đã chọn. Kiểm thử giữ đoạn vô thanh yếu và khoảng ngắt đã đạt. Chưa có nhãn biên âm vị để xác nhận tất cả âm cuối. C23 cho thấy giới hạn ở hướng giữ quá nhiều nền. |
| MFCC | C1–C12 và log năng lượng khung trước pre-emphasis, tổng 13 chiều tĩnh. Delta bậc 1 và 2 trên cùng trục thời gian bằng Savitzky–Golay, cửa sổ lẻ tối đa 9. C0 chỉ có ở chế độ tùy chọn `mfcc_c0`. Cấu hình chạy khớp cách tính 39 chiều trong bài CITA 2017. [Tài liệu](REFERENCES.md) |
| GMM-HMM | Khởi tạo ở state 0, tự lặp hoặc tiến một state, state cuối hấp thụ. Mỗi utterance được chia đều theo thời gian để khởi tạo state. K-means khởi tạo mixture khi M > 1, weights theo số mẫu, means và covariance theo cụm. Covariance diagonal có floor 0,01. Fit truyền `lengths` và kiểm tra mảng hữu hạn, weights, topology và tổng xác suất. |
| EM | Tăng log-likelihood dưới ngưỡng 0,01 và không âm thì dừng theo tolerance. Chạm 100 vòng ghi `max_iter`. Lịch sử lưu cả likelihood và cảnh báo. Bundle baseline có 52/52 model dừng tolerance. CV có 43/3.900 model chạm giới hạn, 0 fold hỏng. |
| Scoring và Viterbi | Forward log-likelihood cho đủ 52 model, tie-break theo mã lớp. Viterbi riêng với các chuyển hợp lệ. Tái lập đủ 10.816 điểm baseline và kiểm tra đường đi cho 208 mẫu trong audit. |
| Lưu và nạp | NPZ số dùng `allow_pickle=False`, xác minh feature fingerprint, scaler và tham số model. Audit nạp 52 model final và kiểm tra tập hash train. |
| Leakage | 1.040 hash tệp và 1.040 hash PCM giải mã khác nhau. Nhãn CSV khớp DOCX. Mỗi partition kiểm tra speaker và hash giao nhau. Cache giữ raw MFCC theo hash WAV và cấu hình. StandardScaler fit sau khi chia fold. `recognize` chỉ nhận âm thanh và bundle, tên tệp phục vụ đối chiếu nhãn. |

## Cảnh báo tương thích

Trong môi trường baseline, `BaseHMM._do_mstep` gọi `hmmlearn.utils.normalize` trên transition matrix. hmmlearn 0.3.3 gán `a_sum.shape = shape`, thao tác NumPy 2.5.5 phát DeprecationWarning. Nhật ký giữ cảnh báo nguyên văn. Smoke thực tế hai lớp với NumPy 2.4.6 chạy 8/8 validation, không ghi nhận cảnh báo huấn luyện. Cùng bundle rehearsal cho kết quả trùng cả 208 dự đoán và 10.816 điểm trên hai phiên bản NumPy. Pin tương thích nằm trong `constraints-m6.txt`. CV dùng môi trường baseline 2.5.5 xuyên suốt. Bundle và dữ liệu baseline được giữ nguyên. [So sánh điểm](../results/bt4-audit/numpy-compatibility.json)

## Bằng chứng

Lần xác minh sau refactor đọc lại WAV, nhãn và các phân vùng checkpoint. Mỗi fold có 832/208 WAV, train/validation rời nhau theo speaker và hash. Đã tính lại StandardScaler trực tiếp từ 832 chuỗi raw train của `bt4-rehearsal` và 1.040 chuỗi raw train của `bt4-final`. Mean và scale khớp chính xác với bundle. Một mẫu trích lại khớp cache từng phần tử; đổi tên WAV A01 thành T52 vẫn cho cùng 52 điểm. Các scaler của từng fold CV không được lưu trong checkpoint, nên kiểm chứng ở đây dựa vào manifest, mã fit scaler và tập dự đoán của từng fold.

Hai bundle được nạp lại và kiểm tra 104 mô hình. Phương sai nhỏ nhất 0,013108, lớn hơn floor 0,01. Sai lệch tổng xác suất chuyển lớn nhất 2,22 × 10⁻¹⁶ và sai lệch tổng trọng số mixture bằng 0 trong phép đo. Tất cả lịch sử EM hữu hạn. Không có bước giảm trên 10⁻⁶ trong hai bundle. Final có 52/52 model dừng tolerance; rehearsal có 50 tolerance và 2 max_iter. [Tham số và EM theo lớp](../results/bt4-post-refactor/model-em-parameters.csv) · [Hash bundle](../results/bt4-post-refactor/bundle-sha256.json) · [Kiểm chứng leakage](../results/bt4-post-refactor/verification.json)

[Audit và fingerprint bundle](../results/bt4-audit/verification.json) · [PCM](../results/bt4-audit/pcm-audit.json) · [Kiểm thử](../artifacts/logs/bt4-audit/pytest.log) · [Streamlit AppTest](../artifacts/logs/bt4-audit/streamlit.log).
