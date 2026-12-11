# SpeechLab BT4 Research Studio

Chạy PowerShell trong thư mục `SpeechLab-BT4-Spec`, nơi chứa `app.py` và `.venv`. Nếu dấu nhắc hiện `...\SpeechLab-BT4>`, chạy `cd .\SpeechLab-BT4-Spec` trước. Kích hoạt `.venv` chỉ chọn môi trường Python và giữ nguyên thư mục hiện tại.

~~~powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false
~~~

Mở địa chỉ Local URL mà Streamlit in ra, thường là `http://127.0.0.1:8501`.

Sidebar chọn Optimized hoặc Baseline. Optimized mặc định dùng E3, MFCC 39D và S5M2. Các biểu đồ tương tác dùng zoom/pan và tooltip trong trình duyệt cục bộ.

| Màn hình | Thao tác |
|---|---|
| Overview | Xem dataset audit, bundle, CV chọn model, rehearsal, official status và môi trường. |
| Dataset Explorer | Lọc Speaker I hoặc các speaker khác, lọc lớp, tìm tên WAV hoặc nhãn và nghe file. RMS và số frame đọc từ audit baseline. |
| Signal Processing Studio | Chọn WAV dataset hoặc upload, so biên và nghe audio trước/sau. STE hiển thị là đường thô, ngưỡng E3 là ngưỡng neo sau làm mượt. |
| MFCC Analysis | Chọn block C1–C12, energy, delta hoặc delta-delta. CSV chứa toàn bộ 39 chiều trước scaler. PNG dùng hàm plot_features của project. |
| Experiment Analytics | Xem grid holdout, CV baseline và E3, ablation, accuracy theo fold/speaker/lớp và lỗi OOF. |
| Model Inspector | Chọn lớp, state và Gaussian. Xem transition, weights, mean, covariance, EM, PCA và hình state đúng bundle. |
| Word Recognition | Upload WAV, nhận dạng, xem Top 5, margin, 52 Forward scores, thời gian và Viterbi. |
| Evaluation | Chạy rehearsal hoặc chọn một run validation đã lưu. |
| Exam Mode | Xem compatibility, nhập nguồn WAV chính thức, xác nhận nguồn và chạy. Ô thư mục official bắt đầu trống. |
| Export | Chọn split và Run ID, tải ZIP gồm manifest, predictions, scores, metrics, các đầu ra có nhãn và Viterbi. |

Đọc [quy trình thi](EXAM_RUNBOOK.md), [compatibility](REPRODUCIBILITY.md) và [nghiệm thu](M7_ACCEPTANCE.md).
