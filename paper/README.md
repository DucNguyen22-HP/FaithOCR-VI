# Bài báo FaithOCR-VI

Bản tiếng Việt dùng bố cục hai cột, chế độ `preprint` của [mẫu ACL](https://github.com/acl-org/acl-style-files). Họ tên và mã sinh viên nằm trong khối `\author` của `main.tex`.

## Biên dịch

Gói ZIP có sẵn bảng, ảnh, biểu đồ, tệp tài liệu tham khảo BibTeX và các tệp định dạng ACL. Trên Overleaf, chọn **New Project → Upload Project**, chọn ZIP, đặt trình biên dịch **XeLaTeX** và tệp chính **main.tex**. Phông TeX Gyre Termes hỗ trợ dấu tiếng Việt.

Nếu dùng máy cá nhân, mở thư mục chứa `main.tex` và chạy một trong hai lệnh sau.

```sh
tectonic main.tex
```

```sh
latexmk -xelatex main.tex
```

Với XeLaTeX thủ công, lần lượt chạy `xelatex main`, `bibtex main` rồi `xelatex main` thêm hai lần. Bản PDF đã giao được tạo bằng Tectonic 0.17.0. Các khác biệt giữa bản phân phối TeX có thể làm xê dịch vị trí bảng và ngắt trang.

## Cấu trúc

- `main.tex` chứa nội dung bài báo và phụ lục. `references.bib` chứa tám tài liệu tham khảo.
- `acl.sty` và `acl_natbib.bst` lấy nguyên bản từ [kho chính thức của ACL](https://github.com/acl-org/acl-style-files/tree/master).
- `tables.tex` chứa các dòng số liệu sinh tự động cho cả 8 bảng (gồm `AllMethods`, `CostRows`, `PhotoRows`, `TransitionRows`, `IntervalRows`, `SelectiveRows` và `TaxonomyRows`).
- `figures/` chứa biểu đồ vector và bốn ảnh gốc của dự án. LaTeX chỉ hiển thị vùng chữ của thẻ R13 và R43.
- `prepare.py` và `check_selective.py` phục vụ kiểm tra số liệu. Quá trình biên dịch LaTeX không gọi Python.

## Đối chiếu thực nghiệm

Các lệnh dưới đây chạy trong kho [FaithOCR-VI tại 39fc99b](https://github.com/DucNguyen22-HP/FaithOCR-VI/tree/39fc99b), với mã nguồn bài viết ở `paper/`. ZIP chỉ chứa mã nguồn bài báo, không kèm toàn bộ kết quả thô. Cần Python với NumPy, SciPy và Matplotlib. Thư mục `data/generated/full1000/` cần có metadata từ bộ sinh của dự án để chạy phép kiểm tra M2-Selective.

```sh
python paper/prepare.py
python paper/check_selective.py
```

Lệnh đầu ghi lại `tables.tex` (bao gồm cả Bảng 8 `TaxonomyRows`) và `figures/override.pdf`. Chương trình kiểm tra số ảnh, số vùng đúng, số ca ghi đè, số bản rỗng, CER, WER và độ trễ từ các tệp theo ảnh của 22 cấu hình trên full1000 và 26 cấu hình trên real40. Nó cũng đối chiếu các cặp ảnh, đếm lỗi lặp lại qua năm điều kiện và tính ma trận chuyển trạng thái.

Lệnh sau chạy lại quy tắc `dual_fast` kết hợp `anti_override` trên ba tệp dự đoán Qwen đã lưu, rồi ghép 1.000 ảnh với M1 đọc trực tiếp. Chênh lệch đều tính theo M2-Selective trừ M1. Phép kiểm tra dùng 2.000 lần bootstrap theo cụm, hạt giống 2026. Đây là phân tích bổ sung của bài viết. Thời gian M2-Selective được mô phỏng từ thời gian đã ghi cho từng lượt, không đo lại trên GPU.

Các nguồn đối chiếu khác nằm trong `results/tables/`, gồm `manual_error_review_100.csv` (120 ảnh), `real40_m3_hf_control_summary.csv` và các bảng kiểm định ghép cặp. Các cấu hình phần cứng lấy từ `report/models_infrastructure.md`. Có thể mở tám ví dụ của nhóm bằng `streamlit run demo/app.py` từ gốc kho.

