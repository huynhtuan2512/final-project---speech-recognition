# Kế hoạch thực hiện
1. M0: scaffold, venv, pin dependencies sau smoke; audit dataset, labels, manifest; commit.
2. M1: preprocessing, segmentation plot, MFCC 39, cache, tests. Kiểm tra mẫu nhiều speaker/word; commit.
3. M2: GMM-HMM core, train per-class, EM logs, scoring, Viterbi, save/load; smoke trên subset rồi 52 lớp; commit.
4. M3: CV, grid search, resume, artifacts, selection. Chạy smoke đo runtime trước full search. Nếu tài nguyên hạn chế chọn holdout theo đề, ghi protocol. Retrain 1040 mẫu, freeze model; commit.
5. M4: official test runner, offline rehearsal với validation được giữ riêng, outputs và Viterbi; commit.
6. M5: PCA/GMM/EM plots, UI, export, report evidence, README, test toàn hệ thống; commit.
## Lịch đề xuất 05–11/12
05–06 M0–M1; 07 M2; 08–09 M3–M4; 10 M5 + rehearsal; 11 kiểm tra model và nộp. Không cam kết runtime; đo trên laptop thật, ưu tiên R01–R12 hơn giao diện.
## Báo cáo phần BT4 (đề xuất 4–6 trang trong báo cáo chung ≤20)
Dataset audit và split; pipeline preprocessing/MFCC minh họa mẫu thật; cấu hình GMM-HMM và EM, bảng validation; lựa chọn/retrain, OOF matrix và phân tích lỗi; PCA/GMM/Viterbi minh họa, hướng dẫn test tại chỗ. Chừa trạng thái test chính thức chưa có; không điền giả. Slide BT4 khoảng 4–5 slide, phối hợp thời lượng nhóm. Sau khi nhận test, xuất kết quả tại chỗ; không giả định sửa được PDF đã nộp.
## Nộp bài
Theo docs/REQUIREMENTS.md: share GitHub 07:00–17:00 ngày 11/12; PDF báo cáo, PDF slide, TXT link 20:00–20:05; in bìa mềm; laptop có models, dependencies, dataset parser và CLI chạy offline.
