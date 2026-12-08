# Bài 3 – Nhận dạng nguyên âm không phụ thuộc người nói dùng MFCC và HMM (mở rộng từ BT2)

Thư mục này là bản BT3 **xây tiếp trên mã nguồn BT1/BT2 của nhóm** (repo `final-project---speech-recognition-feature-bai2`).
BT3 giữ nguyên toàn bộ quy trình BT2 (cùng chia dữ liệu, cùng phân đoạn STE với ngưỡng chọn ở BT1, cùng bộ trích MFCC
librosa) và chỉ thay **K-means + khoảng cách Euclid** bằng **một GMM-HMM trái→phải cho mỗi nguyên âm**.

Bản BT3 độc lập trước đây (thư mục `..\bt3_hmm`, 39 MFCC/4 trạng thái/2 Gauss) được giữ nguyên, không sửa, để đối chiếu.

## Kết quả chính

| | Phương pháp | Độ chính xác test (70 file) |
|---|---|---|
| BT1 | FFT (N_FFT 512/1024/2048) + 1 vector + Euclid | 84,29 % |
| BT2 | MFCC-13 + 1 vector/nguyên âm | 82,86 % |
| BT2 | MFCC-13 + K-means K = 2 / 3 / **4** / 5 | 90,00 / 90,00 / **92,86** / 92,86 % |
| **BT3** | **MFCC 26 chiều (13 + Δ) + HMM 5 trạng thái, 1 Gauss/trạng thái** | **97,14 % (68/70)** |

- Mô hình được chọn **chỉ bằng 4-fold CV chia theo người nói trên tập train** (27 bộ {N_MFCC, nStates, nMixes}),
  CV = 93,57 % ± 1,24, rồi **huấn luyện lại trên toàn bộ 140 file train** (đúng yêu cầu đề). Tập test chỉ đọc sau khi đã chốt mô hình.
- 2 file sai: `35MMQ/a.wav → /o/` và `42FQT/i.wav → /u/` (42FQT là người nói nữ duy nhất của tập test).
- So với BT2 (K = 4): BT3 sửa được 4 file BT2 sai, sai thêm 1 file (hình `B7_3`).

Bảng CV (độ chính xác %, trung bình 4 fold; in đậm = được chọn):

| N_MFCC | nStates | nMixes = 1 | 2 | 3 |
|---|---|---|---|---|
| 13 | 3 | 90,00 | 90,00 | 85,00 |
| 13 | 4 | 90,00 | 86,43 | 87,14 |
| 13 | 5 | 90,00 | 87,86 | 89,29 |
| 26 | 3 | 90,71 | 92,14 | 92,14 |
| 26 | 4 | 92,86 | 91,43 | 92,14 |
| 26 | 5 | **93,57** | 92,14 | 91,43 |
| 39 | 3 | 90,00 | 91,43 | 91,43 |
| 39 | 4 | 91,43 | 90,71 | 89,29 |
| 39 | 5 | 92,86 | 90,71 | 92,86 |

Ma trận nhầm lẫn của mô hình tối ưu trên tập test:

| Đúng \ Dự đoán | /a/ | /e/ | /i/ | /o/ | /u/ |
|---|---|---|---|---|---|
| /a/ | **13** | 0 | 0 | 1 | 0 |
| /e/ | 0 | **14** | 0 | 0 | 0 |
| /i/ | 0 | 0 | **13** | 0 | 1 |
| /o/ | 0 | 0 | 0 | **14** | 0 |
| /u/ | 0 | 0 | 0 | 0 | **14** |

## Cài đặt và chạy (Windows / Linux, Python 3.11)

```bash
cd "C:\Dự án cuối kì XLTN\BT3_MoRongTuBT2"
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m src.bai1                # BT1: chọn ngưỡng STE trên tập train (BT2, BT3 dùng lại)   ~30 giây
python -m src.bai2                # BT2: MFCC + K-means (để so sánh)                         ~20 giây
python -m src.bai3                # BT3: CV 27 cấu hình → retrain → test → Viterbi            ~3–5 phút
python -m src.bai3_steps          # 29 hình trực quan từng bước B0–B7                         ~1 phút
python -m src.bai3_experiments    # 7 thí nghiệm phụ E1–E7                                    ~15 phút
pip install pytest && python -m pytest -q tests   # kiểm thử đơn vị (36 test)
```

`src.bai3_steps` và `src.bai3_experiments` luôn đọc lần chạy BT3 mới nhất trong `results/bai3/`. Có thể chạy một phần:
`python -m src.bai3_steps --steps 3 6`, `python -m src.bai3_experiments --only E1 E6`.

Dữ liệu đã được chép sẵn vào `datasets/vowels/NguyenAmHuanLuyen-16k` (28 người, 140 file) và
`datasets/vowels/NguyenAmKiemThu-16k` (14 người, 70 file). Đề ghi 21 người/105 file mỗi tập, nhưng chương trình dùng nguyên vẹn
dữ liệu được phát (xem hình `B0_1`).

## Quy trình BT3 và chỗ khác BT2

| Bước | BT2 | BT3 (file) |
|---|---|---|
| 1. Phân đoạn | STE khung 25 ms, ngưỡng chọn ở BT1 trên tập train, lấp khoảng lặng < 300 ms, giữ đoạn dài nhất | **Giữ nguyên** (`src/common/segmentation.py`) |
| 2a. Vùng đặc trưng | 1/3 giữa vùng nguyên âm (~9 khung) | **Toàn vùng nguyên âm** (~32 khung) để HMM học pha đầu–giữa–cuối (`src/bai3.py`, tuỳ chọn `--region stable` để dùng 1/3 giữa) |
| 2b. MFCC | 13 hệ số librosa, Hamming 25 ms, bước 10 ms, 40 bộ lọc Mel | 13 hệ số **giống hệt** + Δ (26) + ΔΔ (39), cửa sổ hồi quy ±2 khung (`src/features/mfcc_dynamic.py`) |
| 2c–d. Mô hình | 1 hoặc K tâm K-means / nguyên âm | 1 GMM-HMM trái→phải / nguyên âm, hiệp phương sai **đường chéo**, π = [1,0,…], khởi tạo chia đều, Baum-Welch tối đa 100 vòng, tol = 1e-3 (`src/models/gmm_hmm.py`) |
| 3. Nhận dạng | khoảng cách Euclid nhỏ nhất | argmax_v log P(O \| λ_v) (Forward); chuỗi trạng thái tối ưu bằng Viterbi |
| Chọn tham số | K = 2..5 | GroupKFold 4 fold theo người nói × 27 cấu hình; hoà → ít tham số hơn |

## Trực quan hoá từng bước – `reports/figures/bai3/`

| Bước | Hình | Nội dung |
|---|---|---|
| B0 Dữ liệu | `B0_1_tong_quan_du_lieu` | Số người nói theo giới tính, độ dài file/vùng nguyên âm, ma trận người nói × nguyên âm, bảng kiểm tra so với đề |
| B1 Phân đoạn | `B1_1_cac_buoc_phan_doan_STE` | Tín hiệu → STE + ngưỡng → mặt nạ (trước/sau lấp khoảng lặng) → toàn vùng (BT3) và 1/3 giữa (BT2) |
| | `B1_2_phan_doan_5_nguyen_am` | Phân đoạn 5 nguyên âm của 1 người nói |
| | `B1_3_nguong_STE_tu_BT1` | Phân bố log STE (2 mode lặng/nói) và đường chọn ngưỡng của BT1 trên tập validation |
| | `B1_4_so_khung_toan_vung_vs_1_3_giua` | Số khung quan sát: toàn vùng vs 1/3 giữa – lý do BT3 dùng toàn vùng |
| B2 MFCC | `B2_1_quy_trinh_MFCC_delta` | Khung Hamming → phổ FFT → bộ lọc Mel → log Mel → MFCC → Δ → ΔΔ |
| | `B2_2_vector_MFCC_trung_binh_5_nguyen_am` | 05 vector MFCC 13 chiều của 05 nguyên âm trên cùng 1 đồ thị (±1σ) |
| | `B2_3_khong_gian_MFCC_2D` | 5 nguyên âm trên không gian 2D (cặp hệ số phân biệt nhất theo Fisher, và c1–c2): từng khung và từng file |
| | `B2_4_quy_dao_MFCC_theo_thoi_gian` | Đặc trưng thay đổi theo thời gian trong nguyên âm → cần nhiều trạng thái |
| B3 Huấn luyện | `B3_1_cau_truc_HMM_trai_phai` | Sơ đồ 5 HMM trái→phải với xác suất chuyển đã học và thời lượng kỳ vọng mỗi trạng thái |
| | `B3_2_khoi_tao_va_can_chinh_trang_thai` | Khởi tạo chia đều → căn chỉnh Viterbi sau EM |
| | `B3_3_hoi_tu_loglik_EM` | **Hội tụ log-likelihood của EM** cho 5 HMM (tổng, theo khung, mức tăng mỗi vòng so với tol) |
| | `B3_4_hoi_tu_trang_thai_GMM_2D` | **Quá trình hội tụ của các trạng thái GMM**: đường đi của tâm qua từng vòng EM trên 2D + khoảng cách tới điểm hội tụ |
| | `B3_5_ma_tran_chuyen_va_thoi_luong` | Ma trận A sau EM, thời lượng mỗi trạng thái (lý thuyết vs Viterbi) |
| | `B3_6_trung_binh_trang_thai_MFCC` | Vector trung bình của từng trạng thái (mỗi trạng thái = 1 pha của nguyên âm) |
| | `B3_7_elip_Gauss_cac_trang_thai_5_nguyen_am` | Elip Gauss (đường chéo) của 25 trạng thái trên 2D: các nguyên âm tách nhau thế nào |
| B4 Chọn mô hình | `B4_1_bang_CV_27_cau_hinh` | Bảng CV 27 cấu hình (trung bình ± std) |
| | `B4_2_chia_fold_theo_nguoi_noi` | Người nói nào thuộc fold nào (không trùng người nói giữa train và kiểm định) |
| | `B4_3_CV_tung_fold_va_anh_huong_sieu_tham_so` | CV từng fold, ảnh hưởng riêng của N_MFCC, nStates, nMixes |
| | `B4_4_so_tham_so_va_CV_vs_test` | CV theo số tham số; CV vs test (test chỉ để tham khảo) |
| B5 Kiểm thử | `B5_1_ma_tran_nham_lan` | Ma trận nhầm lẫn có đánh dấu nguyên âm đúng nhiều nhất / sai nhiều nhất |
| | `B5_2_ket_qua_tung_file_va_tung_nguyen_am` | Đúng/Sai từng file (14 người × 5 nguyên âm), precision/recall/F1 |
| | `B5_3_log_likelihood_va_bien_quyet_dinh` | Ma trận log P(O\|λ_v) 70 file × 5 HMM, biên quyết định từng file |
| | `B5_4_phan_tich_file_sai` | Log-likelihood của 5 HMM trên 2 file sai |
| B6 Viterbi | `B6_1_viterbi_5_mau_ngau_nhien` | **Chuỗi trạng thái tối ưu trên 5 mẫu test ngẫu nhiên** (tín hiệu tô màu theo trạng thái, MFCC + đường Q*, điểm của 5 HMM) |
| | `B6_2_luoi_viterbi_chi_tiet` | Lưới δ_t(i) và đường truy vết ngược (cài lại bằng numpy, khớp hmmlearn) |
| B7 So sánh | `B7_1_so_sanh_BT1_BT2_BT3` | Độ chính xác tổng hợp và từng nguyên âm của BT1, BT2, BT3 |
| | `B7_2_ma_tran_nham_lan_BT1_BT2_BT3` | 4 ma trận nhầm lẫn cạnh nhau |
| | `B7_3_thay_doi_tung_file_BT2_sang_BT3` | File nào BT3 sửa được / sai thêm so với BT2 |

## Thí nghiệm phụ – `src/bai3_experiments.py`

Mọi lựa chọn dựa trên CV trên tập train; số test chỉ để tham khảo. Số liệu: `reports/tables/bai3/thi_nghiem/`.

| Thí nghiệm | Hình | Kết quả |
|---|---|---|
| E1. Quan sát toàn vùng nguyên âm hay 1/3 giữa (như BT2) | `E1_toan_vung_vs_1_3_giua` | Toàn vùng: CV 93,57 %, test 97,14 %. 1/3 giữa: CV tốt nhất 86,43 %, test 87,14 %; 9 cấu hình 5 trạng thái không huấn luyện được vì file ngắn nhất chỉ có 4 khung |
| E2. Hiệp phương sai đường chéo vs đầy đủ | `E2_hiep_phuong_sai_diag_vs_full` | Cùng CV tốt nhất 93,57 %, nhưng full cần 1 133 tham số/HMM so với 264 của diag → diag là lựa chọn hợp lý |
| E3. HMM trái→phải vs ergodic | `E3_cau_truc_trai_phai_vs_ergodic` | Trái→phải tốt hơn hoặc bằng ở cả 6 cấu hình (tốt nhất 93,57 % vs 92,14 %) |
| E4. Độ ổn định khi chọn mô hình (4 cách chia fold) | `E4_on_dinh_chon_mo_hinh_CV` | Mỗi cách chia chọn một cấu hình khác nhau (26/5/1, 26/5/2, 26/3/3, 26/3/2) nhưng **đều là N_MFCC = 26**; chênh lệch giữa các cấu hình tốt (~1–2 %) nhỏ hơn dao động do chia fold |
| E5. Đường học theo số người nói huấn luyện | `E5_duong_hoc_so_nguoi_noi` | 3 người: 67,9 % → 9: 86,4 % → 15: 91,1 % → 21: 93,6 %; vẫn đang tăng → thêm dữ liệu sẽ còn có lợi |
| E6. Nhiễu trắng trên tập test (BT2 vs BT3) | `E6_chong_nhieu_SNR` | Sạch: 97,1 vs 92,9 %; 30 dB: ~94 % cả hai; 20 dB: 53,8 vs 62,9 %. Cả hai giảm mạnh vì ngưỡng STE tuyệt đối của BT1 kéo vùng "nguyên âm" sang khoảng lặng (vùng dài gấp 2–4,5 lần) |
| E7. Số vòng lặp EM | `E7_so_vong_lap_EM` | 0 vòng (chỉ khởi tạo chia đều): CV 90,0 % → 5 vòng 93,6 % → 10–20 vòng 94,3 % → 100 vòng 93,6 % |

## Cấu trúc thư mục

```
BT3_MoRongTuBT2/
├── README.md                      # file này (BT3)
├── README_repo_nhom_BT1_BT2.md    # README gốc của repo nhóm (BT1, BT2)
├── requirements.txt               # numpy 1.26, librosa 0.10.2, hmmlearn 0.3.3, scikit-learn 1.6.1, ...
├── datasets/vowels/               # NguyenAmHuanLuyen-16k, NguyenAmKiemThu-16k
├── src/
│   ├── bai1.py, bai2.py           # BT1, BT2 của nhóm (không sửa)
│   ├── bai3.py                    # BT3: CV → retrain → test → Viterbi → so sánh BT2
│   ├── bai3_steps.py              # MỚI: 29 hình B0–B7
│   ├── bai3_experiments.py        # MỚI: thí nghiệm phụ E1–E7
│   ├── features/mfcc_dynamic.py   # MFCC + Δ + ΔΔ
│   ├── models/gmm_hmm.py          # GMM-HMM; thêm init_vowel_hmm, train_vowel_hmm_traced, tuỳ chọn full/ergodic
│   └── common/bai3_context.py     # MỚI: nạp dữ liệu/mô hình dùng chung cho hình và thí nghiệm
├── tests/                         # test BT1, BT2, BT3 (36 test)
├── results/bai1, bai2, bai3/      # kết quả từng lần chạy (CSV, JSON, mô hình .pkl, hình của pipeline)
└── reports/
    ├── figures/bai3/              # 36 hình B0–B7, E1–E7
    └── tables/bai3/               # bảng số liệu cho báo cáo
```

Môi trường đã chạy: Python 3.11, numpy 1.26.4, librosa 0.10.2.post1, hmmlearn 0.3.3, scikit-learn 1.6.1 (08/12/2026).
Khi đổi phiên bản thư viện, các con số có thể lệch nhẹ.
