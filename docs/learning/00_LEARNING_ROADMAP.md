# Lộ trình học SpeechLab-BT4

Tài liệu dẫn theo luồng dữ liệu và call graph, không theo thứ tự tên file. Mục tiêu là hiểu BT4 closed-set 52 lớp bằng MFCC 39D/GMM-HMM. Học từng chương; cuối chương tự trả lời câu hỏi trước khi chuyển tiếp.

```mermaid
flowchart LR
 A[WAV + TextLabels] --> B[Manifest / audit]
 B --> C[Preprocess + segmentation]
 C --> D[MFCC 39D: T×39]
 D --> E[Scaler fit trên train]
 E --> F[52 GMM-HMM]
 F --> G[Forward scores / argmax]
 F --> H[Viterbi state path]
 G --> I[Metrics / confusion / export]
 H --> I
```

## Chương

| # | Chủ đề | Tài liệu |
|---:|---|---|
| 1 | Tổng quan BT4 | [01](01_PROJECT_OVERVIEW.md) |
| 2 | Dataset và nhãn | [02](02_DATASET.md) |
| 3 | WAV và tiền xử lý | [03](03_AUDIO_PREPROCESSING.md) |
| 4 | Phân đoạn thích nghi | [04](04_ADAPTIVE_SEGMENTATION.md) |
| 5 | MFCC 39 chiều | [05](05_MFCC_39D.md) |
| 6 | Chuẩn hóa | [06](06_FEATURE_NORMALIZATION.md) |
| 7 | GMM | [07](07_GMM.md) |
| 8 | HMM | [08](08_HMM.md) |
| 9 | Huấn luyện | [09](09_MODEL_TRAINING.md) |
| 10 | Thực nghiệm | [10](10_EXPERIMENTS.md) |
| 11 | Ablation M6.1 | [11](11_ABLATION_STUDY.md) |
| 12 | Model bundle | [12](12_FINAL_MODEL.md) |
| 13 | Inference | [13](13_INFERENCE_WALKTHROUGH.md) |
| 14 | Viterbi | [14](14_VITERBI.md) |
| 15 | Đánh giá | [15](15_EVALUATION.md) |
| 16 | UI, CLI, thi | [16](16_UI_CLI_EXAM.md) |
| 17 | Câu hỏi bảo vệ | [17](17_DEFENSE_QUESTIONS.md) |
| 18 | Từ điển | [18](18_GLOSSARY.md) |
| 19 | Bản đồ code | [19](19_CODE_NAVIGATION_MAP.md) |

## Các chỉ số cần phân biệt

- 94,71%: baseline holdout A–D, không phải official test.
- 75,96%: baseline 5-fold speaker CV, 790/1.040 OOF.
- 92,12%: training-set accuracy, chấm trên dữ liệu đã fit.
- 80,67%: E3+S5M2 CV dùng để chọn pipeline và cấu hình; không phải independent test.
- 98,08%: rehearsal candidate trên A–D với rehearsal bundle.
- Official test chưa có trong workspace.

Nguồn: [MODEL_EVALUATION](../MODEL_EVALUATION.md), [MODEL_SELECTION_FINAL](../MODEL_SELECTION_FINAL.md).
