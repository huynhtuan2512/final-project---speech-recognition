# Chương 3 · Đọc WAV và tiền xử lý

Luồng: xác minh container WAV → decode float64 → kiểm tra hữu hạn/số frame → mono hóa → resample về 16 kHz nếu cần → segmentation. [`audio.py`](../../src/speechlab/audio.py#L9) kiểm tra RIFF/RIFX, WAVE và chunk data; [`preprocess`](../../src/speechlab/preprocessing.py#L80) thực hiện phần còn lại.

`Segmentation` chứa tín hiệu mono loại DC, đoạn `speech`, rate, start/stop theo **sample**, STE, ZCR, threshold. WAV train đã audit đều mono PCM16 16 kHz, nên resampling là nhánh dự phòng chủ yếu cho input mới.

Config đặt frame 25 ms, hop 10 ms: tại 16 kHz là 400 và 160 samples; overlap 240 samples (15 ms). Frame cho phép phân tích phổ cục bộ; Hamming giảm discontinuity ở rìa frame. Pre-emphasis `y[n]=x[n]−0.97x[n−1]` áp dụng trước FFT trong feature extraction. Loại DC là trừ mean; đây không phải loudness normalization.

Nếu sample rate đầu vào khác, `resample_poly` dùng tỉ số nguyên tối giản qua GCD để thay đổi mẫu thực sự, không chỉ gắn nhãn rate mới. Xem [preprocessing.py:80](../../src/speechlab/preprocessing.py#L80), [features.py:30](../../src/speechlab/features.py#L30).

**Câu hỏi:** 25/10 ms là bao nhiêu sample? Vì sao không thể chỉ sửa metadata sample rate? Start/stop có đơn vị gì?
