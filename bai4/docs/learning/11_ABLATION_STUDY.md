# Chương 11 · M6.1 ablation và tối ưu

| Arm | Thay đổi | OOF cùng 5 speaker folds |
|---|---|---:|
| E0 | Baseline | 790/1040 · 75,96% |
| E1 | CMN utterance | 784/1040 · 75,38% |
| E2 | CMN + variance normalization | 745/1040 · 71,63% |
| E3 | Adaptive STE/ZCR | 810/1040 · 77,88% |
| E4 | C0…C12 thay MFCC12 + energy | 779/1040 · 74,90% |
| E5 | Temporal init, đã có trong baseline | Không phải thay đổi |
| E6 | Kết hợp cải tiến | Không chạy: chỉ E3 vượt E0 |

Grid S/M sau sàng lọc trên E3 chạy đủ 75/75 fold-config; S5M2 đứng đầu với 839/1040 (80,67%), SD 13,28. Năm fold đều cao hơn baseline S6M1. Đây vẫn là CV dùng model selection, không phải independent test. Có 42 model grid chạm 100 vòng EM, 8 thuộc S5M2; trạng thái max_iter được giữ trong báo cáo. Mỗi từ có 789 tham số so với 473 ở S6M1. Speaker I vẫn 10/52.

Không chọn E1 chỉ vì I tăng 10→13: mục tiêu là tổng thể speaker-wise. Chi tiết [ABLATION_STUDY](../ABLATION_STUDY.md), [MODEL_SELECTION_FINAL](../MODEL_SELECTION_FINAL.md), [speaker table](../../results/bt4-optimization/per_speaker_comparison.csv).

**Câu hỏi:** Vì sao không chọn riêng arm tốt cho I? CV này độc lập không? Thêm mixture có chi phí gì? Max_iter phải được báo thế nào?
