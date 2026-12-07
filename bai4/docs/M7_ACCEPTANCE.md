# M7 · Nghiệm thu tích hợp

| Mốc | Trạng thái | Bằng chứng |
|---|---|---|
| M7.0 Compatibility | PASS | Đối chiếu 236 SHA-256 với M6.2. Bản sao thay metadata, mô phỏng module model thay đổi và runtime lệch bị chặn. Thiếu hồ sơ báo Warning. |
| M7.1 Research Studio | PASS | AppTest mở cả 10 màn hình. Model Inspector đọc đúng bundle. Chuyển từ Evaluation sang Exam Mode giữ hai trường thư mục riêng. |
| M7.2 Pytest và dependencies | PASS | 31 pytest, gồm 27 ca trước M7 và 4 ca tích hợp mới. pip check sạch. |
| M7.2 Rehearsal offline | PASS | Baseline 197/208, optimized 204/208. CSV dự đoán, 52 scores mỗi WAV, ma trận count và cả 5 Viterbi CSV khớp từng byte với M6.1. Hai ZIP qua CRC. |
| M7.2 Chặn nhầm dữ liệu train | PASS | Bản sao WAV train đổi tên bị chặn bằng SHA-256. Run ghi lỗi, 0 dự đoán và để accuracy trống. |
| M7.2 Chromium với proxy chặn truy cập ngoài | PASS | Chụp cả 10 màn hình, upload A01 và nhận dạng với hai bundle, xem so sánh E3/baseline, chuyển sang Exam Mode, chọn run để xuất. Không ghi nhận yêu cầu HTTP từ trang đến máy ngoài localhost. Browser test dùng Chrome headless trong profile tạm, cờ runner dành riêng cho môi trường kiểm thử Windows bị giới hạn. |
| NumPy/hmmlearn | WARNING | Cảnh báo deprecation đã ghi trong pytest ở môi trường đã kiểm chứng. |
| Official Test | NOT VERIFIED | Chờ bộ WAV do giảng viên cấp. CV 80,67% là kết quả chọn model. 98,08% là rehearsal optimized. |

[Pytest](../results/bt4-m7/pytest.log) · [Pip](../results/bt4-m7/pip-check.log) · [Hồi quy và checksums](../results/bt4-m7/regression.json) · [Research Studio](UI_GUIDE.md)

[Log trình duyệt](../results/bt4-m7/browser.log) · [Ảnh 10 màn hình và lần nhận dạng baseline](../results/bt4-m7/screenshots/)
