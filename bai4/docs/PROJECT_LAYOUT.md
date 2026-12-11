# Bố cục project BT4

```text
SpeechLab-BT4-Spec/
├── app.py
├── src/speechlab/           # CLI, xử lý audio, mô hình và đánh giá
├── tests/
├── configs/                 # bt4.yaml, labels.csv
├── docs/                    # đặc tả, audit và hướng dẫn chạy thi
├── data/
│   ├── Dataset_NhanDangTuRoiRac/
│   ├── validation-A-D/
│   └── m6-rehearsal-error/
├── artifacts/
│   ├── cache/
│   ├── models/              # bundle triển khai, diễn tập và smoke
│   ├── logs/
│   └── environments/       # môi trường thử tương thích NumPy
├── results/                 # số liệu, biểu đồ, checkpoint và ZIP
└── references/
    ├── exam/                # đề thi gốc
    ├── literature/          # PDF và bản Markdown
    └── source-baseline/     # 101_HMMSpeechRecognition-main
```

Tách dữ liệu đầu vào và tài liệu tham khảo khỏi mã BT4. Model, cache và log có thể dùng lại qua nhiều lượt chạy, còn `results/` giữ số liệu, hình và checkpoint theo từng run. Giữ nguyên thư mục gốc của project để môi trường ảo và bản cài editable tiếp tục hoạt động.

## Nội dung đã chuyển

| Trước | Sau |
| --- | --- |
| `../Dataset_NhanDangTuRoiRac/` | `data/Dataset_NhanDangTuRoiRac/` |
| `../101_HMMSpeechRecognition-main/` | `references/source-baseline/` |
| `../Tai lieu tham khao/` | `references/literature/` |
| Đề thi DOCX ở thư mục cha | `references/exam/` |
| `docs/references/README.md` | `references/README.md` |
| `models/` | `artifacts/models/` |
| Bundle trong bảy lượt smoke cũ | `artifacts/models/smoke/`, theo tên run cũ |
| `cache/` | `artifacts/cache/` |
| `results/logs/` và tệp `.log` trong từng run | `artifacts/logs/`, theo đường dẫn tương đối cũ |
| `results/bt4-audit/numpy-compat/` | `artifacts/environments/numpy-compat/` |

Danh sách từng tệp, đường dẫn cũ/mới và SHA-256 nằm trong [manifest di chuyển](../artifacts/logs/layout-refactor/moved-files.json). Bản ghi này dùng thư mục cha làm gốc cho trường `from` và thư mục project làm gốc cho trường `to`.

## Path và import

`src/speechlab/paths.py` dùng chung đường dẫn model và cache cho CLI, Streamlit và audit M6. `configs/bt4.yaml` trỏ vào dataset nội bộ của project. Các lệnh dùng bundle đóng băng nhận `--model artifacts/models/<bundle>`. CLI smoke lưu báo cáo vào `--output` và bundle vào `artifacts/models/smoke/<tên run>/bundle`. Log EM đi cùng bundle; checkpoint CV giữ dưới `results/`.

Giữ nguyên gói import `speechlab`, schema bundle và các mô-đun thuật toán. Chỉ mục tài liệu và các liên kết trong README, runbook và tài liệu nghiệm thu đã cập nhật. `data/`, `artifacts/`, `results/` và tài liệu tham khảo do người dùng cung cấp ở bản làm việc cục bộ.

## Kiểm tra sau di chuyển

- 5.203 tệp đã chuyển và 796 tệp kết quả còn tại chỗ được đối chiếu SHA-256.
- CLI nạp 52 model; 52 điểm của mẫu A01 trùng với lần chạy trước khi chuyển. Smoke hai lớp đạt 8/8 ở run riêng.
- Rehearsal đạt 197/208; predictions, scores, confusion matrix và năm Viterbi CSV trùng byte với run M6. ZIP vượt kiểm tra CRC.
- Checkpoint CV M6 tiếp tục dùng được và trả cùng lựa chọn S6M1.
- 14 kiểm thử đạt. Streamlit localhost mở Explorer và nhận dạng WAV tải lên.

[Nhật ký kiểm chứng](../artifacts/logs/layout-refactor/verified.log) · [Pytest](../artifacts/logs/layout-refactor/pytest.log) · [Streamlit](../artifacts/logs/layout-refactor/streamlit.log).
