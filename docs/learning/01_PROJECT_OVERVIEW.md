# Chương 1 · Tổng quan BT4

## Bài toán

BT4 là nhận dạng **từ rời rạc, closed-set**: mỗi WAV thuộc một trong 52 lớp từ định nghĩa trước. Hệ thống chuyển âm thanh thành chuỗi MFCC rồi chọn mô hình GMM-HMM có Forward log-likelihood cao nhất. Đây không phải nhận dạng câu tự do.

“Không phụ thuộc người nói” là mục tiêu tổng quát hóa: speaker ID không quyết định nhãn; đánh giá speaker-independent phải giữ speaker validation hoàn toàn khỏi quá trình fit của lượt đó. Điều này không đảm bảo mọi giọng được nhận dạng tốt: speaker I chỉ đạt 10/52 trong CV M6.1.

## Input và output

- Input: WAV một từ. Dữ liệu train đã audit là mono PCM16, 16 kHz; inference resample nếu cần.
- Biểu diễn: ma trận `T × 39`, T frame thay đổi theo độ dài đoạn tiếng nói.
- Output: nhãn dự đoán và log-likelihood của các class. Điểm số không phải xác suất/confidence phần trăm.
- 52 class VC001–VC052, 20 speaker A–T trong train.
- Project tập trung BT4; một số yêu cầu EM/Viterbi được kế thừa từ BT3, không triển khai BT1–BT3.

## Luồng chạy

```mermaid
flowchart TD
 W[WAV] --> P[preprocess: mono, resample, segment]
 P --> F[MFCC T×39]
 F --> S[scaler.transform]
 S --> H[52 GMM-HMM Forward scores]
 H --> A[argmax → class]
 H --> V[Viterbi → state theo frame]
 A --> R[Metrics / UI / export]
 V --> R
```

Huấn luyện: audit manifest → cache features → chia speaker → fit scaler trên train → gom utterance theo lớp → fit 52 mô hình → lưu bundle. Khi nối các chuỗi MFCC theo frame, `lengths` vẫn ghi ranh giới utterance.

MFCC mô tả phổ ngắn hạn theo Mel; delta và delta-delta thêm diễn biến thời gian. GMM biểu diễn phân phối quan sát trong từng state; HMM mô hình hóa trình tự state ẩn. Đây là phương pháp cổ điển phù hợp ràng buộc bài, không dùng mô hình neural/pretrained.

## Kết quả cần diễn giải đúng

Baseline S6M1: 790/1.040 = 75,96% OOF trong 5-fold CV, SD 13,34 điểm %. Holdout A–D 94,71% có E–T train. Training accuracy 92,12% chấm lại trên dữ liệu đã dùng train. M6.1 E3+S5M2 đạt 839/1.040 = 80,67% trên cùng các fold đã dùng model selection; không độc lập. Official test chưa có. Nguồn: [MODEL_EVALUATION](../MODEL_EVALUATION.md), [MODEL_SELECTION_FINAL](../MODEL_SELECTION_FINAL.md).

## Source mở đầu

- [cli.py:18](../../src/speechlab/cli.py#L18) — entry point và dispatch.
- [evaluation.py:23](../../src/speechlab/evaluation.py#L23) — inference pipeline.
- [preprocessing.py:80](../../src/speechlab/preprocessing.py#L80) — WAV → segment.
- [features.py:51](../../src/speechlab/features.py#L51) — feature T×39.
- [model.py:180](../../src/speechlab/model.py#L180) — scoring/ranking.
- [experiments.py:131](../../src/speechlab/experiments.py#L131) — model search.
- [app.py:21](../../app.py#L21) — Streamlit.

## Kiểm tra kiến thức

1. Vì sao đây là nhận dạng từ rời rạc chứ không phải ASR câu tự do?
2. Speaker-independent được kiểm tra bằng cách nào?
3. WAV được biểu diễn thành array shape nào?
4. Log-likelihood cao có nghĩa confidence phần trăm không?
5. Vì sao 80,67% không phải kết quả test độc lập?
