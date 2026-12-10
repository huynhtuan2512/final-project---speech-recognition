# Bài 3 – Nhận dạng nguyên âm không phụ thuộc người nói dùng MFCC và HMM

BT3 xây tiếp trên mã nguồn BT1/BT2 của nhóm: cùng chia dữ liệu, cùng phân đoạn STE với ngưỡng Otsu của BT1
(`results/bai1/latest/metrics/run_metadata.json`), cùng bộ trích MFCC librosa của BT2. BT3 chỉ thay
**K-means + khoảng cách Euclid** bằng **một GMM-HMM trái→phải cho mỗi nguyên âm**. Mã BT1/BT2 không bị sửa.

## Kết quả chính

| | Phương pháp | Độ chính xác test (70 file) |
|---|---|---|
| BT1 | FFT (N_FFT 512/1024/2048) + 1 vector + Euclid | 84,29 % |
| BT2 | MFCC-13 + 1 vector/nguyên âm | 82,86 % |
| BT2 | MFCC-13 + K-means K = 2 / 3 / 4 / **5** | 90,00 / 90,00 / 92,86 / **95,71** % |
| **BT3** | **MFCC 26 chiều (13 + Δ) + HMM 4 trạng thái, 3 Gauss/trạng thái** | **95,71 % (67/70)** |

- Mô hình được chọn **chỉ bằng 4-fold CV chia theo người nói trên tập train** (27 bộ {N_MFCC, nStates, nMixes}):
  26/4/3 đạt CV = 92,86 % ± 4,29 (635 tham số/HMM), cao nhất trong 27 cấu hình và không hoà với cấu hình nào; đứng thứ hai là
  26/4/1 với 92,14 % ± 2,37 (211 tham số/HMM). Sau đó **huấn luyện lại trên toàn bộ 140 file train**; tập test chỉ dùng sau khi đã chốt mô hình.
- 3 file sai: `35MMQ/a.wav → /o/`, `42FQT/i.wav → /u/`, `42FQT/o.wav → /a/` (42FQT là người nói nữ duy nhất của tập test).
- So với BT2 K = 5 cùng 95,71 %, nhưng hai phương pháp sai ở các file khác nhau (hình `B7_3`).

Bảng CV (độ chính xác %, trung bình 4 fold; in đậm = được chọn):

| N_MFCC | nStates | nMixes = 1 | 2 | 3 |
|---|---|---|---|---|
| 13 | 3 | 90,71 | 87,86 | 85,00 |
| 13 | 4 | 89,29 | 83,57 | 85,00 |
| 13 | 5 | 88,57 | 85,71 | 86,43 |
| 26 | 3 | 87,86 | 90,71 | 90,00 |
| 26 | 4 | 92,14 | 89,29 | **92,86** |
| 26 | 5 | 91,43 | 90,00 | 87,86 |
| 39 | 3 | 87,86 | 86,43 | 91,43 |
| 39 | 4 | 89,29 | 90,00 | 88,57 |
| 39 | 5 | 91,43 | 91,43 | 89,29 |

Ma trận nhầm lẫn của mô hình được chọn trên tập test:

| Đúng \ Dự đoán | /a/ | /e/ | /i/ | /o/ | /u/ |
|---|---|---|---|---|---|
| /a/ | **13** | 0 | 0 | 1 | 0 |
| /e/ | 0 | **14** | 0 | 0 | 0 |
| /i/ | 0 | 0 | **13** | 0 | 1 |
| /o/ | 1 | 0 | 0 | **13** | 0 |
| /u/ | 0 | 0 | 0 | 0 | **14** |

## Cách chạy

```powershell
python -m pip install -r requirements.txt   # có thêm hmmlearn==0.3.3

python -m src.bai1                # BT1: ngưỡng STE Otsu trên tập train (BT2, BT3 dùng lại)
python -m src.bai2                # BT2: MFCC + K-means (để so sánh)
python -m src.bai3                # BT3: CV 27 cấu hình → retrain → test → Viterbi        ~2 phút
python -m src.bai3_steps          # 29 hình trực quan từng bước B0–B7                     ~1 phút
python -m src.bai3_experiments    # 7 thí nghiệm phụ E1–E7                                ~8–15 phút
python -m pytest -q tests         # kiểm thử đơn vị BT1, BT2, BT3
```

- `src.bai3` ghi kết quả vào thư mục tạm rồi thay `results/bai3/latest/` khi chạy xong (giống quy ước của BT2).
  Mô hình `results/bai3/latest/models/hmm_best.pkl` không đưa lên repo; chạy `python -m src.bai3` để tạo lại.
- `src.bai3_steps` và `src.bai3_experiments` đọc `results/bai1/latest`, `results/bai2/latest` và `results/bai3/latest`,
  nên cần chạy `src.bai3` trước. Có thể chạy một phần: `python -m src.bai3_steps --steps 3 6`,
  `python -m src.bai3_experiments --only E1 E6`.

## Quy trình BT3 và chỗ khác BT2

| Bước | BT2 | BT3 (file) |
|---|---|---|
| 1. Phân đoạn | STE khung 25 ms, ngưỡng Otsu của BT1, nối khoảng lặng < 300 ms, giữ đoạn dài nhất | **Giữ nguyên** (`src/common/segmentation.py`) |
| 2a. Vùng đặc trưng | 1/3 giữa vùng nguyên âm | **Toàn vùng nguyên âm** để HMM học pha đầu–giữa–cuối (`src/bai3.py`; `--region stable` để dùng 1/3 giữa) |
| 2b. MFCC | 13 hệ số librosa, Hamming 25 ms, bước 10 ms, 40 bộ lọc Mel | 13 hệ số **giống hệt** + Δ (26) + ΔΔ (39), cửa sổ hồi quy ±2 khung (`src/features/mfcc_dynamic.py`) |
| 2c. Mô hình | 1 hoặc K tâm K-means / nguyên âm | 1 GMM-HMM trái→phải / nguyên âm, hiệp phương sai đường chéo, π = [1,0,…], khởi tạo chia đều, Baum-Welch tối đa 100 vòng, tol = 1e-3 (`src/models/gmm_hmm.py`) |
| 3. Nhận dạng | khoảng cách Euclid nhỏ nhất | argmax_v log P(O \| λ_v) (Forward); chuỗi trạng thái tối ưu bằng Viterbi |
| Chọn tham số | K = 2..5 | GroupKFold 4 fold theo người nói × 27 cấu hình; hoà → ít tham số hơn |

## Hình trực quan từng bước – `reports/figures/bai3/`

| Bước | Hình | Nội dung |
|---|---|---|
| B0 Dữ liệu | `B0_1_tong_quan_du_lieu` | Số người nói theo giới tính, độ dài file/vùng nguyên âm, kiểm tra so với đề |
| B1 Phân đoạn | `B1_1_cac_buoc_phan_doan_STE` | Tín hiệu → STE + ngưỡng → mặt nạ → toàn vùng (BT3) và 1/3 giữa (BT2) |
| | `B1_2_phan_doan_5_nguyen_am` | Phân đoạn 5 nguyên âm của 1 người nói |
| | `B1_3_nguong_STE_tu_BT1` | Phân bố log STE (2 mode lặng/nói) và tiêu chí Otsu mà BT1 dùng để chọn ngưỡng |
| | `B1_4_so_khung_toan_vung_vs_1_3_giua` | Số khung quan sát: toàn vùng vs 1/3 giữa |
| B2 MFCC | `B2_1_quy_trinh_MFCC_delta` | Khung Hamming → FFT → Mel → log → MFCC → Δ → ΔΔ |
| | `B2_2_vector_MFCC_trung_binh_5_nguyen_am` | 5 vector MFCC 13 chiều của 5 nguyên âm (±1σ) |
| | `B2_3_khong_gian_MFCC_2D` | 5 nguyên âm trên không gian 2D |
| | `B2_4_quy_dao_MFCC_theo_thoi_gian` | MFCC thay đổi theo thời gian → cần nhiều trạng thái |
| B3 Huấn luyện | `B3_1` … `B3_7` | Cấu trúc HMM, khởi tạo/căn chỉnh, hội tụ EM, hội tụ trạng thái GMM, ma trận chuyển, trung bình trạng thái, elip Gauss |
| B4 Chọn mô hình | `B4_1` … `B4_4` | Bảng CV 27 cấu hình, chia fold theo người nói, ảnh hưởng siêu tham số, CV vs test |
| B5 Kiểm thử | `B5_1` … `B5_4` | Ma trận nhầm lẫn, kết quả từng file, log-likelihood và biên quyết định, phân tích file sai |
| B6 Viterbi | `B6_1_viterbi_5_mau_ngau_nhien`, `B6_2_luoi_viterbi_chi_tiet` | Chuỗi trạng thái tối ưu trên 5 mẫu test, lưới δ_t(i) |
| B7 So sánh | `B7_1` … `B7_3` | So sánh BT1, BT2, BT3: độ chính xác, ma trận nhầm lẫn, thay đổi từng file |

## Thí nghiệm phụ – `src/bai3_experiments.py`

Mọi lựa chọn dựa trên CV trên tập train; số test chỉ để tham khảo. Số liệu: `reports/tables/bai3/thi_nghiem/`.

| Thí nghiệm | Hình | Kết quả |
|---|---|---|
| E1. Toàn vùng nguyên âm hay 1/3 giữa | `E1_toan_vung_vs_1_3_giua` | Toàn vùng: CV 92,86 %, test 95,71 %. 1/3 giữa: CV tốt nhất 87,86 % (39/3/3), test 88,57 %; các cấu hình 5 trạng thái không huấn luyện được vì file quá ngắn |
| E2. Hiệp phương sai đường chéo vs đầy đủ | `E2_hiep_phuong_sai_diag_vs_full` | Lưới N_MFCC 13/26, 1–2 Gauss: full CV tốt nhất 93,57 % (26/5/2) nhưng cần 3 779 tham số/HMM; diag tốt nhất 92,14 % (26/4/1) chỉ với 211 tham số |
| E3. Trái→phải vs ergodic | `E3_cau_truc_trai_phai_vs_ergodic` | Trái→phải tốt nhất 92,14 % vs ergodic 91,43 % |
| E4. Độ ổn định khi chọn mô hình | `E4_on_dinh_chon_mo_hinh_CV` | Mỗi cách chia fold chọn cấu hình khác nhau (26/4/3, 26/5/1, 26/5/2, 26/3/2) nhưng đều N_MFCC = 26 |
| E5. Đường học theo số người nói | `E5_duong_hoc_so_nguoi_noi` | 3 người: 58,4 % → 9: 81,2 % → 15: 87,5 % → 21: 92,9 %, vẫn đang tăng |
| E6. Nhiễu trắng (BT2 K=4 vs BT3) | `E6_chong_nhieu_SNR` | BT3 vs BT2 — sạch: 95,7 vs 92,9 %; 30 dB: 94,3 vs 91,0 %; 20 dB: 66,7 vs 69,0 %. Ngưỡng STE tuyệt đối kéo vùng "nguyên âm" sang khoảng lặng khi nhiễu lớn |
| E7. Số vòng lặp EM | `E7_so_vong_lap_EM` | 0–1 vòng: CV 89,3 % → 3 vòng 92,1 % → 5 vòng 90,7 % → 10–20 vòng 92,1 % → 100 vòng 92,9 % |

## File của BT3

```text
src/bai3.py                      # CV → retrain → test → Viterbi → so sánh BT2
src/bai3_steps.py                # 29 hình B0–B7
src/bai3_experiments.py          # thí nghiệm phụ E1–E7
src/common/bai3_context.py       # nạp dữ liệu/mô hình dùng chung cho hình và thí nghiệm
src/common/bai3_visualization.py # hình của pipeline BT3
src/features/mfcc_dynamic.py     # MFCC + Δ + ΔΔ
src/models/gmm_hmm.py            # GMM-HMM trái→phải (hmmlearn)
tests/test_bai3_components.py
results/bai3/latest/             # kết quả chạy mới nhất (CSV, JSON, hình)
reports/figures/bai3/            # 36 hình B0–B7, E1–E7
reports/tables/bai3/             # bảng số liệu cho báo cáo
```

Môi trường đã chạy: Windows 11, Python 3.11, numpy 1.26.4, librosa 0.10.2.post1, hmmlearn 0.3.3, scikit-learn 1.6.1 (10/12/2026).
