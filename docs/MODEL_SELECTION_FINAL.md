# M6.1 · Chọn mô hình BT4

**Chọn E3 + S5M2** theo accuracy CV cao nhất sau khi sàng lọc pipeline ở S6M1. Grid khảo sát đủ 3–7 states và 1–3 mixtures trên mỗi fold, có 75/75 lượt hợp lệ và 3.900 model. Có 42 model chạm trần 100 vòng EM, trong đó tám model thuộc S5M2. Các bộ tham số được kiểm tra finite, topology, xác suất và covariance trước khi chấm điểm. Xếp hạng phá hòa theo SD rồi số tham số.

| Tập validation | E0 + S6M1 | E3 + S5M2 |
| --- | ---: | ---: |
| A–D | 197/208 | 204/208 |
| E–H | 185/208 | 197/208 |
| I–L | 128/208 | 134/208 |
| M–P | 135/208 | 150/208 |
| Q–T | 145/208 | 154/208 |
| OOF | 790/1.040 · 75,96% | 839/1.040 · 80,67% |
| SD (điểm %) | 13,34 | 13,28 |
| Số tham số mỗi từ | 473 | 789 |

Ứng viên đúng thêm 49 WAV, tăng **4,71 điểm phần trăm**. Cả năm fold tăng accuracy, SD gần tương đương. Mixture bổ sung làm tăng độ phức tạp mô hình. Speaker I vẫn **10/52**. E3 + S5M2 phù hợp với mục tiêu tăng kết quả trung bình giữa các speaker, với giới hạn còn rõ ở I.

Đã huấn luyện lại 52 model trên toàn bộ 1.040 WAV vào `artifacts/models/bt4-optimized`. Khi nạp lại, toàn bộ model đạt kiểm tra tham số và covariance nhỏ nhất bằng floor 0,01. Có 50 model dừng tolerance và hai model chạm trần EM. Lịch sử EM và warning giữ nguyên trong bundle. Hash từng tệp của hai bundle baseline khớp audit trước M6.1.

Trên cùng 208 WAV rehearsal, baseline và ứng viên có median inference lần lượt **19,45 và 19,15 ms/WAV** trong một lượt đo tuần tự; tổng thời gian suy luận tương ứng **4,27 và 4,11 s**. Phép đo bao gồm preprocessing, MFCC, scaler và tính điểm 52 model; độ chênh nhỏ chưa đủ để khẳng định ứng viên nhanh hơn. Bundle rehearsal mới dự đoán trùng đủ 208 nhãn của fold 1, CLI xuất đủ 10.816 điểm và năm Viterbi.

- [Toàn bộ grid](../results/bt4-optimization/grid_results.csv) · [Heatmap grid](../results/bt4-optimization/grid_accuracy.png) · [Kết quả từng fold](../results/bt4-optimization/grid-folds.csv) · [So sánh theo speaker](../results/bt4-optimization/per_speaker_comparison.csv) · [Theo lớp](../results/bt4-optimization/per_class_comparison.csv) · [Thay đổi cặp nhầm](../results/bt4-optimization/confusion_changes.csv)
- [Quyết định](../results/bt4-optimization/selection.json) · [Ma trận OOF](../results/bt4-optimization/selected-confusion.png) · [Bundle mới](../artifacts/models/bt4-optimized/manifest.json)
- [EM final](../results/bt4-optimization/em-convergence.png) · [Viterbi rehearsal](../results/bt4-m61-rehearsal/viterbi.json) · [Chứng cứ chạy và độ trễ](../results/bt4-optimization/acceptance.json)

## Tái lập

Từ thư mục project, dùng môi trường hiện tại, NumPy 2.5.5 như M6, và giới hạn BLAS/OpenMP một luồng. Lệnh tối ưu dùng checkpoint tại `results/bt4-optimization/`, kiểm tra fingerprint trước khi dùng lại. Baseline M6 giữ nguyên.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.venv/Scripts/python -m speechlab.optimization_report
.venv/Scripts/python -m speechlab.optimize --workers 5
.venv/Scripts/python -m pytest
.venv/Scripts/python -m speechlab.cli predict --model artifacts/models/bt4-optimized --wav data/Dataset_NhanDangTuRoiRac/train/I/I01.wav
```

Các fold dùng cho model selection của cả pipeline và S/M. Official test chưa có và nested CV chưa chạy. 98,08% trên fold A–D của ứng viên thuộc rehearsal và không tham gia thay đổi kiểu dữ liệu kiểm thử chính thức.
