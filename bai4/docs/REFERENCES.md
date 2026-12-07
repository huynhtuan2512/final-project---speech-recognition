# Bản đồ tài liệu tham khảo
1. Đề thi DOCX trang 1,6,8: yêu cầu BT4, kế thừa BT3, EM, Viterbi, deadline. Ưu tiên tuyệt đối.
2. Paper_2017_CITA_Hoa_ĐiềuKhiểnBằngGiọngNói.pdf/.md: mục 2 (3 bài toán HMM, Forward-Backward, Viterbi, Baum-Welch), mục thực nghiệm (39 chiều = 12 MFCC+energy+delta+acceleration, diagonal covariance, state 3–7, mixture 1–5). Bài báo dùng 46 lệnh và 42 người, không phải dataset BT4. Đề hiện tại giới hạn mixture 1–3.
3. Spectrogram-Cepstrum-and Mel-Frequency Analysis_CMU.pdf/.md: slide 16–49 theo đề, cepstrum, Mel, MFCC; slide 4–15 về spectrogram.
4. Chapter6_SPEECH SIGNAL PROCESSING_NKDuy.pdf/.md: Lecture 6.1 short-time frames; 6.2 segmentation, STE, ZCR, threshold dựa train; 6.3 spectral processing.
5. Hands-on lab on Speech Processing-Time-domain processing_2021.pdf/.md: mục 1–2 STE/ZCR, Hamming, frame 20–30 ms tại 16k. Filename 2021 nhưng tài liệu ghi 12/02/2020.
6. Hands-on lab on Speech Processing-Frequency-domain processing_2021.pdf/.md: mục 1.1 STFT/spectrogram, hỗ trợ visualization.
7. CITA_SoSanhPhuongPhapDuongBaoPhovaPhuongPhapAnhPhoTrongTimKiemAmNhac_NKDuy_2021.pdf/.md: mục 3.1 MFCC; K-Means/Euclidean chủ yếu BT2, không thay classifier HMM.
8. Luận văn_PHÂN TÍCH FORMANT CÁC NGUYÊN ÂM_PĐThiện_2021.pdf/.md: background formant, không bắt buộc BT4.
9. Short-Term Frequency Domain Processing of Speech_IIT GUWAHATI Virtual Lab.pdf/.md: FFT/short-time spectrum, hỗ trợ đồ thị.
## Source mẫu đã kiểm tra trực tiếp ZIP
101_HMMSpeechRecognition-main.zip: preprocessing.py dùng librosa.load mặc định, n_mfcc=12, delta/acceleration =>36, CMN; hmm_train.py 3 lớp, GaussianHMM 9 states, random 67/33 theo file, fit lengths đúng; startprob_prior/transmat_prior không phải initial probabilities, cần gán startprob_/transmat_; hmm_predict.py trim silence chỉ ở predict, không đồng nhất train; microphone 22050 và pkl. Tái sử dụng ý tưởng class-specific models, lengths và argmax score; không copy nguyên xi. Evaluation in từng class đang cộng dồn y_true/y_pred, cần sửa. Không load pkl có sẵn. Không có bằng chứng đây chính xác là source GV trên slide; coi là source tham khảo người dùng cung cấp.
## Tài liệu gốc
Tài liệu gốc và mã nguồn tham khảo được lập chỉ mục tại [references](../references/README.md). Dataset nằm trong `data/` theo README. Các thiết kế kỹ thuật bổ sung được ghi là đề xuất, phải kiểm nghiệm.
