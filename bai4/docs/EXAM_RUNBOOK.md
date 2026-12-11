# Chạy BT4 tại buổi thi

## M7 · Quy trình hiện hành

Mở [Research Studio](UI_GUIDE.md), chọn **Exam Mode** và giữ model **Optimized**. Kiểm tra **Compatible**, nhập thư mục WAV hoặc manifest đặt cạnh bộ WAV, xác nhận nguồn dữ liệu giảng viên rồi chạy. Có thể cung cấp cả hai đường dẫn khi manifest nằm ngoài bộ WAV.

~~~powershell
$bt4 = ".\.venv\Scripts\python.exe"
& $bt4 -m speechlab.ui.runs data/test_official
& $bt4 -m speechlab.ui.runs data/validation-A-D --split validation
~~~

Giữ đúng runtime trong [hồ sơ M7](REPRODUCIBILITY.md). NumPy 2.4.6 thuộc phép thử tương thích M6 riêng, còn profile M7 hiện ghi NumPy 2.5.5. Chuẩn bị dependency trước khi ngắt Internet.

Manifest có cột relative_path,speaker_id,class_id và phải bao phủ thư mục WAV. Khi nhãn chưa đầy đủ, chọn chế độ **Chưa có ground truth** hoặc cờ --unlabelled để chấm toàn bộ WAV và giữ accuracy trống. Hash trùng train bị loại khỏi suy luận, ghi lỗi rõ trong predictions và làm accuracy toàn run trống. Mã speaker trùng được báo để đối chiếu danh tính với giảng viên. Tìm Run ID tương ứng trong Exam Mode hoặc Export, thư mục results/bt4-m7/runs.

## M6 · Quy trình kỹ thuật lịch sử

Từ thư mục project, dùng venv đã cài sẵn. Đặt WAV mới của giảng viên vào `data/test_official`. Giữ đủ thư mục bundle `artifacts/models/bt4-final`.

```powershell
$bt4 = ".\.venv\Scripts\python.exe"
& $bt4 -m speechlab.cli evaluate --model artifacts/models/bt4-final --test-dir data/test_official --run-id exam01
& $bt4 -m speechlab.cli export --run-id exam01
```

CLI chạy suy luận ngoại tuyến. Tên tệp kiểu X01.wav xác định nhãn đúng. Với quy ước khác, thêm `--manifest labels-test.csv` gồm ba cột `relative_path,speaker_id,class_id`. Nếu chưa có nhãn, dùng `--unlabelled` để chỉ dự đoán. Xem `metrics.json` để đọc accuracy, thời gian suy luận và số lỗi. Runner xuất scores, ma trận, dự đoán và năm đường Viterbi với seed 42. Nếu có lỗi, dùng `predictions.csv` để xác định tệp và chọn run ID mới sau khi xử lý.

## Diễn tập

```powershell
& $bt4 -m speechlab.cli evaluate --model artifacts/models/bt4-rehearsal --test-dir data/validation-A-D --split validation --run-id rehearsal-new
& $bt4 -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Đã chạy 208 WAV, đúng 197, có năm đường Viterbi, thời gian suy luận khoảng 3,48 s và toàn bộ CLI 7,06 s trên máy này. Một lần chạy kiểm thử riêng với WAV bị hỏng đã ghi chỉ một tệp dự đoán thành công và trả exit 1, accuracy để trống. [Rehearsal](../results/bt4-m6-rehearsal/metrics.json) · [Kiểm thử WAV lỗi](../results/bt4-m6-invalid-wav/metrics.json).

Cài Streamlit trước buổi thi với `python -m pip install -r requirements-ui.txt`. Trên venv dự án đã cài, dùng `& $bt4 -m pip install -r constraints-m6.txt` để chọn NumPy 2.4.6, rồi chạy `pip check` và diễn tập. Để tái tạo CV chính xác, dùng lock baseline với NumPy 2.5.5. Không chạy lệnh cài khi vào chế độ ngoại tuyến.
