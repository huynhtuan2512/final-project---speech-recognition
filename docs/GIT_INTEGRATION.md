# M8 · Tích hợp BT4 vào repository nhóm

## Phạm vi và lịch sử

Branch đích là feature/bai4. Base đã kiểm là main tại 067419f. Repo nhóm có các entry point dưới src, BT3 ở src/BT3 và cây dữ liệu chung datasets. BT4 dùng thư mục bai4/ độc lập. Diff vào main nằm trọn trong bai4/.

Đã kiểm 12 commit BT4 cho tới 07f5b91. Có 121 blob, tổng 431.455 byte dữ liệu blob duy nhất. Không thấy tên đường dẫn WAV/ZIP/cache/venv trong lịch sử và không thấy dấu hiệu token hoặc khóa riêng theo mẫu đã kiểm. Một phiên bản đặc tả môn học chứa địa chỉ liên hệ. Bản nhập đủ lịch sử được giữ ở nhánh cục bộ m8/bt4-full-history, với merge hai cha gồm repo nhóm và BT4. Ứng viên public feature/bai4 lấy cùng cây nội dung đã bỏ địa chỉ liên hệ, dưới một commit có cha là main nhóm. Cách này giữ nguyên lịch sử gốc tại máy người dùng và lịch sử của repo nhóm, đồng thời giữ lịch sử BT4 chưa được duyệt ngoài các ref dự kiến công bố.

## Thành phần

- Source, app.py, kiểm thử M6.2/M7, cấu hình, requirements, hồ sơ compatibility và tài liệu.
- Bốn bundle frozen đủ 236 tệp. File byte-sensitive của model và kết quả được đánh dấu giữ nguyên bytes.
- Bảng lưới, OOF, ablation, confusion matrix, EM, PCA/GMM, kết quả Viterbi, bằng chứng nghiệm thu và ảnh M7 đã chọn.
- Corpus riêng, TextLabels gốc, đề thi, PDF và mã tham khảo do bên cung cấp phát hành được cấp riêng khi có quyền. Bảng nhãn ID/từ đã trích xuất ở configs/labels.csv.
- Venv, cache, bytecode, checkpoint dư, archive, thư mục Git, kết quả tạm và các log có đường dẫn máy dùng trong quá trình kiểm không nằm trong ứng viên. Các log kiểm thử đã chọn để làm bằng chứng được bỏ đường dẫn tuyệt đối.

## Kiểm thử tích hợp

Windows CPython 3.14.0 với dependency M7. Kiểm tra import trỏ vào bai4/src. 31 pytest đạt với WAV cục bộ đặt theo hướng dẫn trong README. AppTest kiểm 10 màn hình và trường thư mục Exam. Streamlit trả health OK. CLI nhận dạng I01 cho 52 điểm đúng như artifact M6.1. Guard xác nhận bốn bundle Compatible và test từ chối WAV trùng hash train. Rehearsal tối ưu 204/208, dự đoán, điểm, ma trận và năm Viterbi khớp theo byte. Official test chờ dataset giảng viên.

## Chạy từ clone nhóm

Chuyển vào bai4 trước khi chạy lệnh trong README. Để dùng CLI nhận dạng offline, mang sẵn môi trường đúng hồ sơ và một WAV cần nhận dạng. Một số màn hình nghe WAV, audit corpus, rehearsal và các pytest cần dataset được cấp riêng tại data/Dataset_NhanDangTuRoiRac và data/validation-A-D. Dữ liệu chính thức đặt theo Exam Runbook. Nội dung phát hành và quyết định push được duyệt riêng.
