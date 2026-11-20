# Báo cáo phần của Thanh Ca

Bộ nguồn gồm 6 mục theo nội dung đã được duyệt: phương pháp baseline, benchmark setup, evaluation metrics, kết quả, trực quan hóa và phân tích/thảo luận. Đây là phần đóng góp của Ca để ghép vào báo cáo chung với Bình An.

## Mở trên Overleaf

1. Chọn **New Project → Upload Project** và tải lên `Bao_cao_Thanh_Ca_LaTeX.zip`.
2. Chọn `main.tex` làm tài liệu chính và **XeLaTeX** làm trình biên dịch.
3. Biên dịch để xem PDF. Font có phương án thay thế nếu máy chủ không có Times New Roman hoặc Consolas.

## Các file

- `main.tex`: tài liệu độc lập để xem phần của Ca.
- `dinh_dang.tex`: cấu hình trình bày cho bản độc lập.
- `noi_dung.tex`: nội dung để ghép vào báo cáo chung; không có phần mở/đóng tài liệu.
- `figures/T13_benchmark_top10.png`: hình kết quả T13.
- `data/T12_benchmark_test.csv`: số liệu Test 5.000 người dùng cho 6 mô hình (đã đồng bộ với checkpoint `best_model_6m.pt`, Normalized Discounted Cumulative Gain (NDCG) tại Top-10 trên Validation đạt `Val NDCG@10 = 0,6168`, SHA-256 `f0284104bbdb72ccd0065c6277cdd16d7d3603f3d870396e351d66301c0d87d2`).
- `data/T12_neumf_full_eval.csv`: số liệu kiểm chứng Full Validation và Full Test (`53.424` người dùng) cho checkpoint thống nhất nêu trên.

## Ghép vào báo cáo chung

Sao chép `noi_dung.tex` cùng thư mục `figures/` vào dự án chung, rồi đặt `\input{noi_dung}` tại vị trí phù hợp. Giữ đường dẫn hình tương đối như trong bộ nguồn. Các mục sẽ tiếp tục theo cách đánh số của báo cáo chung; các nhãn tham chiếu có tiền tố riêng cho phần Ca.

Phần mở đầu của báo cáo chung cần hỗ trợ tiếng Việt và có các gói `amsmath`, `amssymb`, `graphicx`, `booktabs`, `tabularx`, `array`, `placeins`. Font và bố cục được thiết lập một lần trong báo cáo chung. Không chèn toàn bộ `main.tex` hoặc cấu hình của bản độc lập vào giữa tài liệu chung.

Bản xem độc lập sử dụng A4, cỡ chữ 11 pt và lề 2,3 cm. Đây là lựa chọn trình bày hiện tại, không phải khẳng định về quy định bắt buộc của giảng viên.

## Nguồn và kiểm tra

- Nội dung dựa trên bản thảo người dùng đã duyệt; không bổ sung kết quả training hoặc cấu hình phần cứng chưa được xác nhận.
- Bảng số liệu đã được đối chiếu với CSV Test của lần chạy Goodbooks-10k đầy đủ: Train 5.869.631 tương tác; benchmark 5.000 người dùng, 100 candidate/user, seed 42.
- Hình T13 được giữ nguyên từ file kết quả của người dùng.
- Mã thuật toán của lần benchmark được ghim tại commit `3d57c57dd7b75f2bba20847099186c571a594cdb`; notebook đã được đưa lên nhánh `feature/thanh-ca-baselines` tại commit `7f0cd203b41c151576c80385a5419f377ecc683e` của repository https://github.com/ankhonglanman/NCFBookRecomm.
- PDF đã được biên dịch và kiểm tra: 6 trang, 9 công thức, 3 bảng, 1 hình; không có tham chiếu chưa giải quyết hay nội dung tràn lề được báo trong log.

Khi ghép vào báo cáo chung, vị trí ngắt trang và số thứ tự bảng/hình/công thức có thể thay đổi theo mẫu của nhóm.
