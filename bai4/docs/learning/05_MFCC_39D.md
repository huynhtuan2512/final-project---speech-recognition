# Chương 5 · MFCC 39 chiều

## Từ waveform đến log-Mel spectrum

Sau segmentation, áp dụng pre-emphasis, chia frame 25/10 ms, Hamming, `rfft` 512 điểm, power spectrum `|FFT|²/512`, 26 triangular Mel filters, log floor 1e−12, rồi DCT-II orthonormal. Các bước nằm ở [features.py:30](../../src/speechlab/features.py#L30). Mel dùng `2595 log10(1+f/700)`.

MFCC là hệ số cepstral từ DCT của log Mel energies; phép biến đổi compact spectral envelope chứ không phải lọc nhiễu. Static mặc định gồm C1…C12 và log short-time energy, tổng 13. Đề cương CITA 2017 ghi 12 MFCC + energy + delta + acceleration =39 ([docs/REFERENCES.md](../REFERENCES.md)). C0 là cepstral coefficient, không đồng nhất với log-energy.

## Delta và shape

Savitzky–Golay width 9 lấy đạo hàm bậc nhất và hai trên trục thời gian. Mỗi frame: `[static(13), delta(13), acceleration(13)]`, tổng `13+13+13=39`. Ít nhất 3 frame; cửa sổ điều chỉnh với utterance ngắn. Output `float64[T,39]`, T thay đổi theo thời lượng sau segmentation. Không mean-pool vì sẽ xóa thứ tự temporal mà HMM cần. PCA có thể mean-pool mỗi file, nhưng chỉ cho visualization.

Cache `.npy` chứa raw features, `allow_pickle=False`; key gồm hash WAV, source fingerprint, sample rate và config. Robust E3 dùng namespace/config riêng. Scaler không nằm trong cache này.

Code: [features.py:51](../../src/speechlab/features.py#L51), [feature cache](../../src/speechlab/features.py#L82). Hình dữ liệu thật: `results/features-final/figures/T52.png`.

**Câu hỏi:** vì sao T×39, C0 khác gì energy, delta bổ sung gì, và vì sao không gộp thời gian trước HMM?
