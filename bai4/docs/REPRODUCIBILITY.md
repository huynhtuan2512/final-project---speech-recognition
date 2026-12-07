# M7.0 · Hồ sơ compatibility

[bt4-compatibility.json](../configs/bt4-compatibility.json) lưu inventory SHA-256 của 236 tệp thuộc bốn bundle M6.2, fingerprint chín module ảnh hưởng suy luận, Python CPython 3.14.0 Windows AMD64 và versions NumPy, SciPy, hmmlearn, scikit-learn, soundfile. Tạo hồ sơ sau khi đối chiếu inventory và môi trường với M6.2. [Guard](../src/speechlab/ui/compatibility.py)

| Trạng thái | Điều kiện |
|---|---|
| Compatible | Bundle ID đã đăng ký, từng tệp và fingerprint/môi trường khớp. |
| Warning | Thiếu hồ sơ hoặc bundle chưa đăng ký, chưa đủ bằng chứng tương thích. |
| Incompatible | Sai inventory, source, runtime hoặc không đọc được dữ liệu bắt buộc. |

Exam Mode và CLI M7 chỉ cho tạo official run khi Compatible. Rehearsal ghi trạng thái và cảnh báo vào metadata. CLI kỹ thuật cũ speechlab.cli giữ hành vi cũ, dùng CLI M7 hoặc Exam Mode cho quy trình có guard. Hồ sơ nhằm phát hiện drift ngoài dự kiến. Profile và source cần được trao đổi như một bộ đã nghiệm thu, vì các checksum dạng này không xác thực nguồn nếu cả profile và tệp được sửa cùng lúc.

Khi chuyển máy, so trạng thái, cài đúng môi trường trước buổi thi, chạy pytest và rehearsal. Nếu cần chứng nhận môi trường khác, lập hồ sơ mới sau khi đối chiếu các điểm Forward, Viterbi, checksum và nghiệm thu. [Hồi quy M7](../results/bt4-m7/regression.json)
