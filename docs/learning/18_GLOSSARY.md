# Chương 18 · Từ điển

| Thuật ngữ | Nghĩa trong project |
|---|---|
| WAV | Container âm thanh; code kiểm tra RIFF/RIFX và data chunk trước decode. |
| Sample rate | Số mẫu/giây; target 16 kHz. |
| Frame / hop | Cửa sổ phân tích / bước nhảy: 25 ms / 10 ms. |
| STE | Short-Time Energy: mean-square amplitude theo frame. |
| ZCR | Zero-Crossing Rate: tỷ lệ đổi dấu trong frame. |
| Mel | Thang tần số phi tuyến gần cảm nhận cao độ. |
| MFCC | Cepstral coefficients từ DCT log-Mel energies. |
| Delta / acceleration | Đạo hàm bậc nhất / hai theo frame. |
| T×39 | T frame, 39 feature mỗi frame. |
| StandardScaler | Chuẩn hóa theo mean/scale fit từ training data. |
| Gaussian / GMM | Phân phối chuẩn / tổng Gaussian có trọng số. |
| HMM | Mô hình state ẩn với transition và emission. |
| State | Trạng thái latent; không mặc nhiên là phoneme. |
| Left-to-right | State tự lặp hoặc đi state kế tiếp. |
| EM / Baum–Welch | Lặp E/M để tăng likelihood khi trạng thái ẩn. |
| Forward | Tổng xác suất qua mọi state path. |
| Viterbi | Tìm state path có điểm tốt nhất. |
| Log-likelihood | Log mật độ/likelihood; có thể âm, không phải confidence %. |
| OOF | Out-of-fold; mỗi mẫu được chấm khi speaker bị giữ ngoài train. |
| Leakage | Thông tin validation/test tác động fit/selection sai protocol. |
| Rehearsal | Diễn tập trên tập đã biết, không phải official test. |
| Bundle | Model, scaler, labels, config và metadata đã đóng băng. |
| Fingerprint | Hash code/config/data để kiểm cache/resume. |
| Covariance floor | Sàn variance chống Gaussian suy biến. |
| `lengths` | Độ dài mỗi utterance sau concatenate, giữ boundary cho HMM. |
