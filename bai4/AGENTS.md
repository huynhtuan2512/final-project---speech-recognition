# AGENTS.md — SpeechLab BT4
## Phạm vi
Chỉ triển khai BT4: nhận dạng tiếng nói rời rạc độc lập người nói bằng MFCC 39 chiều và GMM-HMM. BT3 do thành viên khác làm; không triển khai BT1–3. Đọc README.md, docs/REQUIREMENTS.md, docs/DATASET.md, docs/ALGORITHM.md, docs/EXPERIMENTS.md, docs/ARCHITECTURE.md, docs/UI.md, docs/ACCEPTANCE.md và docs/PLAN.md trước khi sửa code. Đề thi gốc có ưu tiên cao nhất; phân biệt bắt buộc và đề xuất.
## Quy tắc
- Không bịa accuracy, log EM, Viterbi, biểu đồ hoặc kết quả. Không coi validation là test chính thức.
- Không dùng test để chọn tham số, chuẩn hóa, huấn luyện. Chia theo speaker; mọi fit scaler chỉ trên train của fold.
- Không dùng nhãn tên file trong predict; nhãn chỉ phục vụ đánh giá. Không dùng dataset 3 lớp của source mẫu để huấn luyện BT4.
- MFCC 39 chiều, giữ chuỗi T×39, không lấy 1/3 giữa, không trung bình thời gian cho HMM. Dùng lengths khi ghép chuỗi.
- Không thay GMM-HMM bằng neural network/API ASR. Không tải pickle từ nguồn không tin cậy. Chỉ load model do project tạo.
- Không tự ý chỉnh sửa WAV gốc, không ghi đè run cũ. Không đưa dataset cá nhân lên repo công khai nếu chưa có quyền; chia sẻ repo riêng với GV theo đề.
- Mỗi milestone phải có test, lệnh chạy và evidence thực tế. Commit thật theo tiến độ; không tạo lịch sử giả.
- Chạy CLI trước UI; offline được, Windows PowerShell; đường dẫn Unicode, không hardcode tuyệt đối. Không thêm phụ thuộc nặng nếu không cần.
- Nếu thư viện/API khác phiên bản, kiểm tra môi trường và pin phiên bản thực tế. Khi lỗi mô hình phải ghi nhận, không âm thầm bỏ mẫu hoặc thay cấu hình.
