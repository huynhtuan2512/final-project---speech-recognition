# Dataset BT4 — audit thực tế 05/12/2026
Nguồn: Dataset_NhanDangTuRoiRac-20261205T090109Z-1-001.zip. Đã đọc header của 1.040 WAV trực tiếp từ ZIP bằng wave; 20 thư mục speaker A–T, mỗi thư mục 52 file, mỗi mã 01–52 có 20 mẫu. Tất cả 16 kHz, mono, PCM 16-bit, thời lượng 0.5625–3.1375 s. Đây là kiểm tra header, chưa đánh giá chất lượng phát âm hoặc huấn luyện.
```
Dataset_NhanDangTuRoiRac/
  train/A/A01.wav ... A52.wav
  train/B/B01.wav ... B52.wav
  ...
  train/T/T01.wav ... T52.wav
  TextLabels.docx
```
Bộ huấn luyện được đưa vào repository tại [data/Dataset_NhanDangTuRoiRac/](../data/Dataset_NhanDangTuRoiRac/). Test riêng data/test_official/ do GV cung cấp; không giả định số speaker test. Nhận root configurable, hỗ trợ thư mục lồng hoặc phẳng. Parse stem theo regex ^([A-Za-z]+)([0-9]{2})$ cho dataset chuẩn; nếu cấu trúc test khác, hỗ trợ manifest CSV explicit, không tự suy đoán. A01.wav -> speaker A, class VC001, Chủ. Kiểm tra speaker folder trùng prefix khi có. Nhãn từ bảng DOCX đã trích xuất thành configs/labels.csv; không dùng nhãn trong inference. VC052 = Thổ địa.
Manifest schema: sample_id, relative_path, speaker_id, class_id, label, split, sr, channels, duration_sec, sha256, status. Audit file thiếu, trùng speaker/class, trùng hash giữa split, corrupt, zero length, NaN, clipping, sample rate; xuất counts per speaker/class và lỗi. Train strict phải đủ 1040 và 52 lớp, không âm thầm bỏ. Test không nhãn: chỉ dự đoán, không báo accuracy; test có nhãn lỗi phải báo số lỗi và không công bố accuracy chính thức khi chưa xử lý.
Không sửa WAV gốc; lưu cache theo hash nguồn + toàn bộ config feature + version code. Nếu test speaker dùng lại mã A–T, không tự kết luận trùng người: báo cảnh báo và xác minh với GV. Không trộn dataset vowels hay source mẫu vào BT4.
