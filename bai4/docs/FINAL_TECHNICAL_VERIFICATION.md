# M6.2 · Kiểm chứng kỹ thuật SpeechLab-BT4

Phạm vi là lõi BT4 và các điểm tích hợp Streamlit trước M7. Kiểm thử số học dùng fixture nhỏ với seed 42 và WAV thật A01. Fixture tổng hợp chỉ phục vụ kiểm thử. Đối chiếu đề gốc, PDF và mã mẫu nằm trong [SOURCE_TRACEABILITY](SOURCE_TRACEABILITY.md).

| Trạng thái | Phương pháp | Hạng mục và kết quả |
|---|---|---|
| PASS | Đọc DOCX, PDF và source | Pipeline đáp ứng phần thuật toán BT4: MFCC 39 chiều, một GMM-HMM mỗi từ, khảo sát mixture 1–3, CV theo speaker, bundle final từ train A–T, ghi lịch sử EM. Tính ma trận và xuất năm Viterbi đã kiểm với rehearsal. |
| PASS | Thực thi | 27 pytest, gồm 9 ca mới. pip check báo không có lỗi yêu cầu dependency. [Pytest](../results/bt4-final-verification/pytest.log) · [Pip](../results/bt4-final-verification/pip-check.log) |
| PASS | Thực thi | 10 nhóm đối chứng DSP, sai số tuyệt đối lớn nhất 1,09×10⁻¹². 15 nhóm GMM-HMM, lớn nhất 2,84×10⁻¹⁴. [Giá trị triển khai, oracle, sai số và ngưỡng](../results/bt4-final-verification/numerical.json) |
| PASS | Thực thi | 52 model optimized S5M2 có 39 chiều, start/transition/weights hợp lệ, tham số hữu hạn và variance ≥0,01. Tất cả tính được Forward/Viterbi trên A01. Round trip lưu và nạp bản sao trả đúng 52 điểm. [Tham số](../results/bt4-final-verification/model-parameters.csv) |
| PASS | Thực thi + source | Xác minh SHA-256 của 1.040 WAV, disjoint theo speaker/hash từng fold, tính lại OOF từ checkpoint và đối chiếu CSV. Dự đoán giống hệt khi đổi tên WAV. [OOF](../results/bt4-final-verification/oof-audit.json) |
| PASS | Thực thi | CLI tái lập 52 điểm trên từng WAV đã lưu. Runner rehearsal tái lập dự đoán, 10.816 điểm mỗi run, confusion matrix và năm Viterbi. [Hồi quy](../results/bt4-final-verification/regression.json) |
| PASS | Thực thi | SHA-256 từng tệp của bốn bundle giống nhau trước/sau audit. Đối chiếu baseline với inventory lịch sử. [Checksum](../results/bt4-final-verification/bundle-sha256.json) |
| FAIL | Thực thi bản sao | Loader chấp nhận bản sao có metadata phiên bản thư viện sửa và mô phỏng logic chấm điểm đổi. Thiếu guard tương thích model và dependency lúc inference. |
| WARNING | Thực thi + source | E3 phụ thuộc baseline, 2 model chạm trần EM, cảnh báo deprecation, CV dùng để chọn pipeline. |
| NOT VERIFIED | Thiếu dữ liệu hoặc ngoài phép kiểm | Official test tại buổi thi, hiệu năng độc lập sau model selection, biên phoneme theo annotation và hành vi khi thực sự thay thư viện. |

## Cách kiểm số học

DSP dùng mean-square và tỷ lệ đổi dấu tính riêng, median theo cửa sổ, xác định nhóm anchor quanh peak và biên theo ngưỡng thấp/padding. Phổ đối chiếu bằng công thức Hamming và ma trận DFT. Mel dùng nội suy tam giác, DCT dùng cơ sở cosine, delta dùng bình phương tối thiểu đa thức. Test xác nhận shape T×39 và hữu hạn. WAV tổng hợp bình thường và nhiễu nhẹ đi qua hai tầng. WAV ngắn, rất nhỏ, lặng, sai container hoặc chứa NaN/Inf đều dừng ở baseline trước E3. Đây là giới hạn bao phủ của E3. Chưa đo tần suất trên official test. Có thể nghiên cứu tách đọc/chuẩn hóa khỏi điều kiện chấp nhận baseline trong một lần thay đổi thuật toán sau này.

Oracle GMM tính Gaussian từng chiều bằng SciPy và cộng log-density. Với 2 states, 2 mixtures và 5 frame, oracle liệt kê toàn bộ đường hợp lệ để tính Forward, Viterbi và posterior. E-step được đối chứng qua posterior, khối lượng và moments. M-step dùng transition prior 1, weights chuẩn hóa theo posterior và variance floor 0,01, gồm variance nằm ở hai phía của floor. Ngưỡng so là abs(a−ref) ≤ 1e−9 + 1e−10·abs(ref). JSON ghi giá trị đầu của mỗi mảng, sai số cực đại và trạng thái. Tình huống prior khác hoặc component rỗng cần phép kiểm riêng.

### Hai model chạm giới hạn EM

| Model | Vòng | Chênh lệch hai log cuối | Điểm tính lại trừ log cuối | Variance nhỏ nhất |
|---|---:|---:|---:|---:|
| VC029 · Sai | 100 | 0,02256051 | 0,02049841 | 0,01061134 |
| VC033 · Tươi | 100 | 0,02595754 | 0,01200416 | 0,01000000 |

Cả hai log cuối vẫn tăng quá tol 0,01. Tham số hữu hạn và mô hình chấm được điểm. Lý do dừng là **max_iter**. 50 model còn lại đạt tolerance. NumPy 2.5.5 phát cảnh báo do hmmlearn 0.3.3 gán a_sum.shape trong utils.normalize. Pytest giữ cảnh báo này. [EM](../results/bt4-final-verification/model-audit.json) · [Môi trường](../results/bt4-final-verification/environment.json)

## Leakage và diễn giải OOF

| Validation | Baseline S6M1 | Optimized E3 + S5M2 |
|---|---:|---:|
| A–D | 197/208 | 204/208 |
| E–H | 185/208 | 197/208 |
| I–L | 128/208 | 134/208 |
| M–P | 135/208 | 150/208 |
| Q–T | 145/208 | 154/208 |
| OOF | 790/1.040 · 75,96% | 839/1.040 · 80,67% |
| SD tổng thể giữa fold | 13,34 điểm % | 13,28 điểm % |

Kiểm tĩnh cho thấy train_bank fit scaler trên danh sách train. Cache giữ đặc trưng trước scaler và key gồm WAV hash, cấu hình và fingerprint. Hàm recognize nhận đường dẫn để đọc tín hiệu, sau đó chấm bằng scaler/model. Evaluate chỉ so nhãn đúng sau dự đoán. [run_task](../src/speechlab/optimize.py#L42) · [train_bank](../src/speechlab/training.py#L21) · [robust_cache](../src/speechlab/robust_features.py#L65) · [recognize](../src/speechlab/evaluation.py#L23)

Kiểm động xác nhận hash từng WAV và đối chiếu prediction từng mẫu từ checkpoint S6M1/S5M2 với CSV OOF. Hai bảng grid có 75 tổ hợp fold/config mỗi bảng, mỗi lượt ghi 52 model hợp lệ. Chưa tìm thấy leakage trong các đường đã kiểm. Cả pipeline và S/M đều được chọn bằng năm fold này. Kết quả 204/208 (98,08%) thuộc rehearsal A–D với bundle học E–T. Official test chờ dữ liệu giảng viên.

## Persistence và điều kiện chuyển M7

Loader kiểm format, fingerprint audio/preprocess/features và fingerprint E3. Khi sửa từng fingerprint trên bản sao, loader từ chối. Protocol M6.1 bao phủ model.py ở cấp resume experiment, và audit xác nhận hash hiện tại khớp. Loader suy luận dùng code đang import. Mô phỏng thay factory làm điểm VC001 dịch +1 mà loader vẫn chấp nhận. Bản sao với versions.json sửa cũng được chấp nhận. Phép thử kiểm guard của loader, chưa chạy dependency thay thế. Inventory SHA-256 M6.2 ghi optimized trước/sau audit, còn so sánh lịch sử dựa trên inventory baseline. [Loader](../src/speechlab/persistence.py#L69) · [Protocol M6.1](../results/bt4-optimization/protocol.json)

**Có thể chuyển bt4-optimized sang M7 trong môi trường đã kiểm.** Rủi ro khi chuyển máy là khác code hoặc thư viện mà loader vẫn chạy, hoặc payload NPZ đổi nhưng vẫn qua kiểm shape/range. Biện pháp đề xuất là bổ sung model/inference fingerprint, checksum payload và chính sách tương thích dependency có kiểm thử. Kiểm chứng chính thức vẫn cần tập WAV giảng viên.

## Công việc M7 · Kiểm tĩnh app.py

| Màn hình | Hiện trạng | Việc cần làm |
|---|---|---|
| Word Recognition | Khóa bt4-final | Cho chọn bundle, dùng optimized theo lựa chọn vận hành và hiển thị ID. [app.py](../app.py#L76) |
| Evaluation | Thư mục mặc định validation-A-D vẫn có thể giữ khi đổi official. Bundle hiện là cặp baseline final/rehearsal | Đồng bộ thư mục, bundle và protocol khi đổi chế độ. [app.py](../app.py#L83) |
| Signal Processing / MFCC | Gọi preprocess baseline với YAML | Hiện đúng E3 và cấu hình MFCC theo bundle. [app.py](../app.py#L39) |
| Experiments | Đọc holdout và M6 CV | Thêm ablation/grid M6.1, gắn nhãn model-selection CV. [app.py](../app.py#L54) |
| Model Analysis | Cố định bt4-inspection | Chọn artifact theo bundle, kể cả bt4-m61-model-analysis. [app.py](../app.py#L63) |
| Export | Fallback về run lịch sử | Hiện run ID, split và bundle, cho chọn run trước khi tạo ZIP. [app.py](../app.py#L102) |

## Tái lập

Từ project root, đặt OPENBLAS_NUM_THREADS=1 và OMP_NUM_THREADS=1. Dùng Python của .venv để chạy pytest với -p no:cacheprovider. Tạo thư mục kết quả mới rồi chạy **python -B tests/m62_verify.py <thư-mục-kết-quả>**. Runner gọi CLI predict thật, chạy service evaluate ngoại tuyến vào thư mục audit và kiểm checksum CSV/JSON với rehearsal M6.1.
