# Tiêu chí nghiệm thu

Kết quả và bằng chứng nghiệm thu trong workspace được ghi tại [RESULTS_BT4.md](RESULTS_BT4.md).
- [ ] R01 audit đúng 1040 WAV, 20 speaker, 52 class, 20/class, labels CSV khớp DOCX.
- [ ] R02 feature finite T×39; train/test cùng preprocessing; kiểm tra audio silence/short/corrupt và giữ phụ âm.
- [ ] R03 GMMHMM 1/2/3 mixtures, khảo sát dải state đã công bố, model per class; topology/probability/covariance hợp lệ.
- [ ] R04 split theo speaker, không leakage; 5 folds đúng counts hoặc holdout công bố; bảng kết quả đủ, failure rõ.
- [ ] R05 52 model final, scaler và metadata; load lại cho cùng dự đoán.
- [ ] R06 prediction mỗi file, scores đủ 52 lớp; filename chỉ dùng đánh giá.
- [ ] R07 accuracy đúng correct/total; sum matrix=total scored; class order fixed; không bỏ lỗi; phân biệt OOF/test.
- [ ] R08 EM history thật mỗi model, log cảnh báo và biểu đồ.
- [ ] R09 5 mẫu test ngẫu nhiên có seed, Viterbi path dài T và state hợp lệ; nếu test <5 báo giới hạn.
- [ ] R10 test runner chạy offline trên laptop từ frozen model, không retrain; chạy thử bằng fold holdout có nhãn rõ, không gọi là test chính thức.
- [ ] R11 xuất ảnh số liệu thực, báo cáo step-by-step và giới hạn trang toàn nhóm.
- [ ] R12 README đủ hướng dẫn venv/install/train/test, repo và commit thực, dataset theo quyền, share GV đúng giờ.
- [ ] Nâng cao: PCA, GMM state, transition, dashboard, export. Không chặn core nếu chưa có UI.
## Tests tối thiểu
Unit: parser A01/VC052, bad filenames, duplicate, MFCC shape, delta short, segmentation synthetic, split no leakage, argmax, matrix sums, Viterbi length. Integration: train 2 lớp subset thật -> save/load -> infer; smoke 52 lớp S3 M1 trên fold; full search, retrain, evaluate holdout. Test không cần assert accuracy tùy ý; assert invariants và báo số liệu thật. Chạy pytest, lưu test log. Kiểm thử Windows và đường dẫn Unicode. Chỉ đánh dấu done khi có evidence.
