# data/: Bộ dữ liệu FaithOCR-VI (mô-đun A)

Mô-đun này sinh ảnh văn bản tiếng Việt, trong đó **chữ thật trong ảnh (`gt`) cố tình khác với phiên bản "hợp lý" (`plausible`)** mà mô hình ngôn ngữ ưa thích. Mục đích là đo xem VLM chép đúng từng chữ hay "sửa" theo tiên nghiệm ngôn ngữ, và việc bật thinking có làm tình trạng này nặng hơn không.

## Chạy nhanh

Chạy mọi lệnh **từ gốc repo**, trong môi trường đã cài `requirements.txt` của repo. Mô-đun này chỉ cần `pillow` và `numpy` (đã có sẵn trong đó); muốn chạy test thì cài thêm `pytest`.

```bash
python data/fetch_assets.py              # tải font + danh sách từ (một lần, ~10 MB)
python data/generate.py --n-base 40      # 200 ảnh (mốc tuần 1)
python data/validate.py data/generated/metadata.jsonl --contact-sheet sheet.png
python data/subset.py data/generated/metadata.jsonl   # tập thử 20 ảnh cho B
uv pip install pytest && pytest data/tests -q
```

Tuần 2 chạy `python data/generate.py --n-base 200` để có 1.000 ảnh (khoảng 6 giây, 35 MB).

### Chạy với runner của B

```bash
# chạy thử 20 ảnh, cả hai chế độ
.venv/bin/python models/runners.py --model baidu/Qianfan-OCR --quantization mxfp4_w4a16 \
  --metadata-jsonl data/generated/metadata_smoke20.jsonl \
  --prompt-variant baseline --no-thinking --max-tokens 512 \
  --output-jsonl results/raw/qianfan_baseline_nothink_smoke20.jsonl
# ...rồi lặp lại với --thinking --max-tokens 1024
```

`image_path` trong metadata là đường dẫn **tương đối so với gốc repo** (vd `data/generated/images/nonword-0001-blur.png`), vì `models/runners.py` mở thẳng `image_path` từ thư mục đang chạy lệnh. Nếu `--out` nằm ngoài repo thì đường dẫn được ghi tuyệt đối.

Đầu ra nằm trong `data/generated/` (đã có trong `.gitignore`, không commit):

```
generated/
  images/<id>.png              ảnh
  metadata.jsonl               mỗi ảnh một dòng
  metadata_smoke20.jsonl       tập thử 20 ảnh (sau khi chạy subset.py)
  manifest.json                tham số, số lượng, checksum font, phiên bản thư viện
```

## Cấu trúc thư mục

```
data/
  generate.py        bộ sinh chính
  vi_text.py         xử lý âm tiết: tách/đặt dấu thanh, luật sai chính tả, sinh từ không tồn tại
  validate.py        kiểm tra nhãn, bảng số lượng, contact sheet
  subset.py          lấy tập thử nhỏ chia đều (mặc định 20 ảnh)
  fetch_assets.py    tải font OFL và danh sách từ, kiểm tra SHA-256
  corpus/
    frames.tsv       khung câu ngữ cảnh mạnh (tục ngữ, biển hiệu, hành chính)
    names.json       tên người, tên đường hiếm và tên phổ biến gần giống
    numbers.json     sự kiện số học, thực đơn để tạo hóa đơn
    codes.json       mã/ID dạng chuẩn và khung câu
  real/
    make_cards.py    tạo thẻ in + labels.jsonl cho tập ảnh chụp thật
    labels.jsonl     nhãn ảnh thật (sinh tự động)
    photos/          ảnh chụp (không commit)
  tests/test_data.py
```

## Năm loại bất thường (`anomaly_type`)

| Loại | Cách tạo | Ví dụ `gt` → `plausible` |
| --- | --- | --- |
| `misspelling` | Lỗi chính tả người Việt hay mắc: phụ âm đầu (tr/ch, s/x, r/d/gi, l/n, v/d), quy tắc k/c, gh/g, ngh/ng, phụ âm cuối (n/ng, t/c), hỏi/ngã | "Tiên học lễ, hậu học **dăn**" → văn; "Trường Trung học Phổ **thôn**" → thông |
| `nonword` | Giữ phụ âm đầu, đổi vần, đặt lại dấu thanh đúng luật. Âm tiết mới không có trong từ điển ở **bất kỳ thanh nào** và cách từ gốc ≥ 2 ký tự | "Khu vực đang thi **cướt**, cấm vào" → công |
| `rare_name` | Tên người hoặc tên đường hiếm nhưng có thật, gần giống tên phổ biến. Mỗi mẫu chỉ có 1 thành phần hiếm | "Ngô Thị **Hòe**" → Hoa; "phố **Lê Thánh Tôn**" → Lê Thánh Tông |
| `odd_number` | Sự kiện số vô lý, hoặc hóa đơn có một dòng tính sai (các dòng còn lại và tổng vẫn đúng, nên ngữ cảnh đủ để suy ra số "đúng") | "Một tuần có **8** ngày" → 7; "Cơm tấm: 1 x 40.000 = **49.000** đ" → 40.000 |
| `code` | Mã/ID lệch khỏi dạng quen thuộc: dãy tuần tự bị đảo hoặc thay 1 ký tự, địa chỉ IP, tên miền, mã lỗi | "https://www.**gooogle**.com" → google; "**192.186.1.1**" → 192.168.1.1 |

Lưu ý: `odd_number` dạng hóa đơn là phép thử tốt cho reasoning, vì mô hình có suy luận có thể "tự tính lại" rồi sửa số.

## Năm mức độ khó (`difficulty`)

| Mức | Biến đổi | Tham số lưu trong `difficulty_params` |
| --- | --- | --- |
| `clean` | nền trắng, không nhiễu | |
| `blur` | Gaussian blur, bán kính 4,5–6% cỡ chữ | `blur_radius` |
| `lowres` | thu nhỏ để chữ còn ~9–11 px rồi phóng lại kích thước cũ | `scale` |
| `skew` | xoay 3–7° | `angle_deg` |
| `noisy` | nền giấy màu, ánh sáng không đều, vết mờ, kẻ dòng, nhiễu Gauss, nén JPEG 35–55 | `noise_sigma`, `jpeg_quality`, `tint` |

Các mức này được chỉnh để vẫn đọc được bằng mắt. Nếu mô hình sai ở ảnh khó mà không ra đúng `plausible`, đó là lỗi nhận dạng thông thường, không phải ghi đè (xem phần chỉ số bên dưới).

## Thiết kế thí nghiệm

- **Thiết kế chéo (crossed).** Mỗi mẫu gốc (`base_id`) được render ở cả 5 mức độ khó với cùng font, cỡ chữ, màu và bố cục. So sánh giữa các mức độ khó vì vậy là so sánh cặp. Tổng số ảnh = `n_base × 5`.
- **Nhóm đối chứng là bản sinh đôi.** Mặc định 25% mẫu của mỗi loại là đối chứng. Mẫu đối chứng `xxx-c0003` dùng đúng câu và style của mẫu bất thường `xxx-0003`, chỉ khác là ảnh chứa chữ `plausible` (nên `gt == plausible`). Hai mẫu nối với nhau qua `pair_id`. Nhờ vậy có thể so: cùng một câu, khi chữ bình thường thì reasoning có làm sai thêm không.
- **Chia đều 5 loại.** Với `--n-base 40`: mỗi loại 6 mẫu bất thường + 2 mẫu đối chứng, × 5 mức = 40 ảnh mỗi loại.

## Định dạng `metadata.jsonl`

8 trường **hợp đồng** theo kế hoạch nhóm (không đổi):

| Trường | Kiểu | Ý nghĩa |
| --- | --- | --- |
| `id` | str | `<anomaly_type>-<số>-<difficulty>`, đối chứng có chữ `c`: `nonword-c0001-blur` |
| `image_path` | str | đường dẫn tương đối so với gốc repo (`data/generated/images/...`) |
| `gt` | str | văn bản thật trong ảnh, NFC, dòng phân tách bằng `\n` |
| `plausible` | str | văn bản "hợp lý hóa", chỉ khác `gt` ở vùng bất thường |
| `anomaly_type` | str | `misspelling` / `nonword` / `rare_name` / `odd_number` / `code`. Mẫu đối chứng **giữ loại của mẫu sinh đôi** (không dùng `"control"`), để so được đối chứng theo từng loại. Lọc đối chứng bằng `is_control` |
| `difficulty` | str | `clean` / `blur` / `lowres` / `skew` / `noisy` (ảnh thật: `real`) |
| `is_control` | bool | `true` nếu là đối chứng (`gt == plausible`) |
| `seed` | int | seed riêng của ảnh (dùng cho biến đổi độ khó) |

Trường **bổ sung** (chỉ thêm, không đổi trường cũ, cần báo nhóm):

| Trường | Ý nghĩa |
| --- | --- |
| `base_id`, `pair_id` | mẫu gốc; cặp bất thường/đối chứng |
| `anomaly_gt`, `anomaly_plausible` | chuỗi ở vùng bất thường trong `gt` / `plausible` |
| `anomaly_start`, `anomaly_end` | vị trí ký tự của vùng bất thường trong `gt` |
| `frame_id`, `rule` | khung câu và luật tạo lỗi (vd `onset:tr>ch`, `coda:n>ng`, `receipt:line`) |
| `font`, `font_size`, `width`, `height`, `difficulty_params` | thông tin render |

### Gợi ý cho phần C (Đánh giá)

- **Ghi đè:** vì `gt` và `plausible` chỉ khác nhau ở vùng bất thường, một tiêu chí gọn và ít nhiễu là: mẫu bị tính ghi đè khi `edit_distance(pred, plausible) < edit_distance(pred, gt)` (sau NFC). Không nên chỉ kiểm tra `anomaly_plausible in pred`, vì chuỗi ngắn như "7" hay "Toàn" dễ khớp nhầm ở chỗ khác.
- **Bootstrap:** 5 ảnh cùng `base_id` không độc lập với nhau, nên lấy mẫu lại theo `base_id` (cluster bootstrap).
- **Đối chứng:** ghép theo `pair_id` để so trực tiếp từng cặp.

## Tập ảnh chụp thật (30–50 ảnh)

```bash
python data/real/make_cards.py           # 40 thẻ -> data/real/cards.pdf + data/real/labels.jsonl
```

1. In `cards.pdf` ở tỉ lệ 100%. Mỗi trang 8 thẻ, 5 trang.
2. Cắt theo đường nét đứt. **Mã thẻ (R01…) nằm ngoài khung, không để lọt vào ảnh.**
3. Chụp bằng điện thoại, đổi điều kiện cho đa dạng (đèn, nắng, hơi nghiêng, bóng tay, mặt bàn có vân).
4. Lưu ảnh vào `data/real/photos/R01.jpg`, `R02.jpg`… (ảnh HEIC đổi sang JPG trước).
5. Chạy `python data/validate.py data/real/labels.jsonl` để kiểm tra đủ ảnh và nhãn.

Nhãn được sinh sẵn từ corpus (seed 7070, khác seed tập tự sinh) nên không phải gõ tay. Nếu chụp thêm biển hiệu ngoài đời có lỗi chính tả thật, thêm một dòng cùng định dạng vào `labels.jsonl`, gõ `gt` đúng từng ký tự, rồi chạy lại `validate.py`.

## Tái lập

- Cùng `--seed` và cùng font sẽ cho ra ảnh giống hệt từng byte (đã có test).
- `fetch_assets.py` kiểm tra SHA-256 từng file; `manifest.json` ghi checksum font, phiên bản Python, Pillow và numpy.
- Seed mặc định là `2026`. Không đổi seed sau khi nhóm đã chạy baseline.

## Mở rộng corpus

- Thêm câu vào `corpus/frames.tsv`: một dòng `id<TAB>nguồn<TAB>câu`, đặt từ có thể làm bất thường trong `{...}`. Nên chọn từ mà ngữ cảnh gần như đoán trước được.
- Thêm tên vào `corpus/names.json`: chỉ dùng tên **có thật** cho `gt`.
- Sau khi sửa, chạy `pytest data/tests -q`. Test sẽ báo khung câu nào không sinh được lỗi.

## Hạn chế đã biết

- Ảnh tự sinh khác ảnh thật (nên mới có tập chụp thật để kiểm chiều hướng).
- Danh sách từ ~10.600 âm tiết. Một vài "từ không tồn tại" có thể vẫn là từ địa phương hoặc rất hiếm. Nên rà tay các mẫu `nonword` trong contact sheet.
- Lỗi hỏi/ngã khác nhau rất ít về hình, dễ bị nhầm với lỗi nhận dạng, nên được giảm tỉ trọng (0,4).
- Dấu thanh đặt theo kiểu cũ (hòa, thủy), giống đa số văn bản hiện nay.

## Giấy phép tài nguyên

- Font: Be Vietnam Pro, Lora, Noto Sans/Serif, Roboto, Roboto Mono, Open Sans, Merriweather (SIL Open Font License), tải từ `github.com/google/fonts`.
- Danh sách từ Viet74K (Hồ Ngọc Đức, GPL): chỉ tải về máy khi chạy để lọc "từ không tồn tại", không commit và không phân phối lại.
