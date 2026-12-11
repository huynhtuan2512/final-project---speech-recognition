# Dashboard BT4 (đề xuất, không bắt buộc)

Giao diện đã triển khai là báo cáo HTML ngoại tuyến từ CLI `export`. Báo cáo hiển thị artifact đã tạo, có bộ chọn lớp GMM và ô lọc dự đoán. Bảng bên dưới lưu thiết kế dashboard mở rộng.
Phong cách scientific lab, tiếng Việt, sidebar 6 trang, typography nhất quán, nền sáng/trung tính, biểu đồ rõ đơn vị, responsive laptop. Không hardcode KPI/plot. Trạng thái chưa chạy hiển thị “Chưa có kết quả”, không có test chính thức thì hiện “Chờ dữ liệu GV”.
| Trang | Chức năng |
|---|---|
| Tổng quan & Dataset | 20 speaker, 52 lớp, 1040 samples từ manifest; filter speaker/class, play WAV, audit |
| Signal & MFCC | waveform gốc/cắt, energy/ZCR/threshold, spectrogram, heatmap 39 hệ số chia 3 nhóm |
| Training & Experiments | chọn config, chạy/resume CLI job, progress, bảng fold, heatmap accuracy S×M, rank, retrain |
| Model Analysis | chọn lớp/state; EM history thật, transition heatmap, GMM weights/means/variance, PCA |
| Recognition | upload WAV, load model frozen, nhãn dự đoán, top-k scores, Viterbi step plot, không giả confidence |
| Official Test & Export | nhập thư mục/ZIP test an toàn, audit, batch infer, metrics/matrix 52×52, 5 Viterbi, tải CSV/PNG |
## Trực quan hóa
EM: x=iteration, y=log-likelihood, 52 lớp có filter và small multiples; warning/stop reason. GMM: state occupancy, mixture weights, projected means/covariance ellipse trên PCA 2D; PCA fit train frames đã chuẩn hóa, projected covariance = W diag(var) W^T, không coi ellipse là toàn bộ 39D. Word separation: mean-pooling chuỗi chỉ cho visualization (không cho HMM), PCA fit train utterances, transform validation/test; filter 52 lớp, legend/hover; ghi explained variance. Viterbi x=frame time, y=state, waveform đồng trục, nhãn true/pred, score. Confusion matrix full 52×52 xuất PNG/SVG đủ đọc; UI zoom/hover, top errors và normalized matrix riêng. Export ảnh 300 dpi, title/caption ghi split/config/model ID, không dùng hình giả. UI không huấn luyện lại khi rerun; job log và artifact thực, không block inference do training.
