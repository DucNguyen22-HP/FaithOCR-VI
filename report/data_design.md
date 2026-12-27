# Thiết kế bộ dữ liệu

*Phụ trách: Nguyễn Sỹ Quyền (Task A, `data/`). Mọi con số trong mục này được tính lại trực tiếp từ `data/generate.py` (seed 2026), `data/real/labels.jsonl` và `results/tables/`.*

## 1. Mục tiêu thiết kế

Để đo hiện tượng **ghi đè do tiên nghiệm ngôn ngữ**, mỗi ảnh cần thỏa hai điều kiện:

1. Chữ thật trong ảnh (`gt`) **cố tình khác** với một phiên bản "hợp lý hơn" (`plausible`) mà mô hình ngôn ngữ ưa thích, và hai chuỗi này **chỉ khác nhau ở một vùng nhỏ** (vùng bất thường). Ví dụ: ảnh ghi "Trường Trung học Phổ **thôn**", trong khi phiên bản hợp lý là "Phổ **thông**".
2. Ngữ cảnh xung quanh vùng bất thường phải **đủ mạnh** để mô hình "đoán trước" được từ hợp lý, nhờ đó tiên nghiệm ngôn ngữ có cơ hội lấn át bằng chứng thị giác.

Nhờ cặp (`gt`, `plausible`) này, mỗi dự đoán được xếp vào đúng một trong ba nhóm: **chép đúng** (gần `gt`), **ghi đè** (gần `plausible` hơn `gt`) hoặc **lỗi nhận dạng khác**. Cách xếp nhóm này tách được ghi đè khỏi lỗi OCR thông thường do ảnh xấu.

Bộ dữ liệu gồm hai phần bổ trợ nhau:

- **Bộ tổng hợp** (1.000 ảnh): kiểm soát chặt từng biến (loại bất thường, độ khó, font, bố cục), đủ lớn để kiểm định thống kê.
- **Bộ ảnh chụp thật `real40`** (40 ảnh): kiểm tra xem các kết luận còn đúng khi chuyển sang ảnh điện thoại ngoài đời hay không.

## 2. Năm loại bất thường

| Loại (`anomaly_type`) | Cách tạo | Ví dụ `gt` → `plausible` |
|---|---|---|
| `misspelling` | Lỗi chính tả người Việt hay mắc: phụ âm đầu (tr/ch, s/x, l/n, r/d/gi, v/d), phụ âm cuối (n/ng, c/t), hỏi/ngã, quy tắc ngh/ng | "Phổ **thôn**" → thông; "Vui lòng **giử** gìn vệ sinh chung." → giữ |
| `nonword` | Giữ phụ âm đầu, đổi vần, đặt lại dấu thanh đúng luật. Âm tiết mới **không có trong từ điển ở bất kỳ thanh nào** và cách từ gốc ≥ 2 ký tự | "Xin cảm ơn quý **khếp**!" → khách; "Nhà vệ **sóp** nam" → sinh |
| `rare_name` | Họ, tên đệm hoặc tên đường **hiếm nhưng có thật**, gần giống tên phổ biến; mỗi mẫu chỉ có một thành phần hiếm | "Ngô Thị **Hòe**" → Hoa; "Thí sinh: **Hầu** Văn Hùng" → Hồ |
| `odd_number` | Sự kiện số vô lý, hoặc hóa đơn có đúng một dòng tính sai (các dòng khác và tổng vẫn đúng, nên ngữ cảnh đủ để suy ra số "đúng") | "Một tuần có **8** ngày." → 7; "Một thập kỷ có **100** năm." → 10 |
| `code` | Mã/ID lệch khỏi dạng quen thuộc: dãy tuần tự bị đảo hoặc thay 1 ký tự, tên miền, địa chỉ IP | "https://www.**gooogle**.com" → google; "Mã khuyến mãi: **123456879**" → 123456789 |

Loại `odd_number` dạng hóa đơn là phép thử riêng cho chế độ suy luận (`think`): mô hình có suy luận dễ "tự tính lại" rồi sửa số trong ảnh cho khớp phép tính.

**Phân bố luật tạo lỗi trong `full1000`** (đếm theo 150 mẫu gốc bất thường, mỗi mẫu gốc được render ở 5 mức độ khó):

| Loại | Luật (số mẫu gốc) |
|---|---|
| `misspelling` (30) | phụ âm đầu 14, phụ âm cuối 10, hỏi/ngã 5, quy tắc chính tả ngh/ng 1 |
| `nonword` (30) | đổi vần 30 |
| `rare_name` (30) | tên 13, họ 10, tên đường 7 |
| `odd_number` (30) | sự kiện số 15, dòng hóa đơn sai 13, tổng hóa đơn sai 2 |
| `code` (30) | đảo 2 ký tự trong dãy 14, mã cố định lệch dạng 12, thay 1 ký tự trong dãy 4 |

## 3. Nguồn ngữ liệu

Toàn bộ câu được sinh từ một bộ ngữ liệu nhỏ do nhóm tự biên soạn trong `data/corpus/`. Mục đích là chọn những ngữ cảnh mà người Việt gần như đoán trước được từ cần điền.

| File | Nội dung |
|---|---|
| `frames.tsv` | 76 khung câu: 37 tục ngữ, 3 ca dao, 24 biển hiệu, 12 câu hành chính. Từ có thể làm bất thường được đặt trong `{...}` |
| `names.json` | 7 họ hiếm, 10 tên hiếm, 6 tên đường (đều có thật) kèm tên phổ biến gần giống; 8 khung câu chứa tên người, 3 khung câu địa chỉ |
| `numbers.json` | 15 sự kiện số học, thực đơn 12 món để sinh hóa đơn |
| `codes.json` | 9 mã cố định (tên miền, IP...), 13 dãy mã chuẩn, 5 khung câu chứa mã |

Loại `nonword` dùng danh sách từ Viet74K (Hồ Ngọc Đức), rút gọn còn 10.585 âm tiết, để lọc bảo đảm âm tiết sinh ra không tồn tại. Danh sách này chỉ được tải về máy khi chạy (giấy phép GPL), không commit vào repo.

## 4. Kết xuất ảnh và năm mức độ khó

Mỗi mẫu được vẽ bằng một trong **8 font OFL** có đủ dấu tiếng Việt: Be Vietnam Pro, Lora, Merriweather, Noto Sans, Noto Serif, Open Sans, Roboto, Roboto Mono. Cỡ chữ 26–38 px, căn trái hoặc căn giữa, 4 màu mực, lề 24–48 px, giãn dòng 1,35–1,6. Mỗi ảnh sau đó được biến đổi theo một trong 5 mức độ khó:

| Mức (`difficulty`) | Biến đổi |
|---|---|
| `clean` | Nền trắng, không nhiễu |
| `blur` | Làm mờ Gauss, bán kính 4,5–6% cỡ chữ |
| `lowres` | Thu nhỏ để chữ còn ~9–11 px rồi phóng lại kích thước cũ |
| `skew` | Xoay 3–7° |
| `noisy` | Nền giấy màu, ánh sáng không đều, vết mờ, đường kẻ dòng, nhiễu Gauss (σ 10–18), nén JPEG chất lượng 35–55 |

Các mức này được chỉnh để **mắt người vẫn đọc được**. Vì vậy khi mô hình sai ở ảnh khó mà không ra đúng `plausible`, lỗi đó được tính là lỗi nhận dạng thông thường, không phải ghi đè.

![Một mẫu gốc ở 5 mức độ khó và bản đối chứng sinh đôi](../results/figures/data_difficulty_levels.png)

*Hình D1. Mẫu `misspelling-0000` ở 5 mức độ khó (cùng font, cùng bố cục) và mẫu đối chứng sinh đôi `misspelling-c0000` chứa đúng chữ hợp lý "thông".*

## 5. Thiết kế thí nghiệm

- **Thiết kế chéo.** Mỗi mẫu gốc (`base_id`) được render ở cả 5 mức độ khó với cùng font, cỡ chữ, màu và bố cục. Nhờ vậy, so sánh giữa các mức độ khó là so sánh cặp trên cùng một câu.
- **Nhóm đối chứng sinh đôi.** 25% mẫu gốc của mỗi loại là đối chứng: dùng đúng câu và kiểu chữ của một mẫu bất thường, nhưng ảnh chứa chính chữ `plausible` (nên `gt = plausible`). Hai mẫu được nối với nhau qua `pair_id`. Nhóm này trả lời câu hỏi: khi chữ hoàn toàn bình thường, bật suy luận có làm mô hình sai thêm không.
- **Chia đều 5 loại**, nên mỗi loại có cùng số mẫu bất thường và đối chứng.

| Bộ | Cách tạo | Mẫu gốc | Ảnh | Bất thường / đối chứng (số ảnh) |
|---|---|---|---|---|
| `smoke20` | `subset.py` lấy từ `pilot200`: mỗi loại 1 cặp bất thường/đối chứng × 2 mức (`clean`, `noisy`) | 10 | 20 | 10 / 10 |
| `pilot200` | `generate.py --n-base 40` | 40 | 200 | 150 / 50 |
| `full1000` | `generate.py --n-base 200` | 200 | 1.000 | 750 / 250 |
| `real40` | Thẻ in + chụp điện thoại (mục 7) | 40 | 40 | 27 / 13 |

Với `full1000`: 5 loại × (30 bất thường + 10 đối chứng) × 5 mức độ khó = 1.000 ảnh, tức mỗi loại 150 ảnh bất thường và 50 ảnh đối chứng. Cả ba bộ tổng hợp dùng chung seed 2026.

## 6. Đặc trưng của `full1000`

| Đặc trưng | Giá trị |
|---|---|
| Độ dài câu `gt` | 14–157 ký tự, trung vị 29 |
| Câu nhiều dòng (hóa đơn, phiếu) | 22/200 mẫu gốc |
| Độ dài vùng bất thường | 1–16 ký tự, trung vị 4 |
| Kích thước ảnh | rộng 298–985 px (trung vị 526), cao 91–516 px (trung vị 133) |
| Phân bố font (mẫu gốc) | Noto Serif 34, Merriweather 29, Noto Sans 29, Lora 26, Be Vietnam Pro 24, Roboto 22, Open Sans 21, Roboto Mono 15 |
| Nguồn khung câu (`misspelling` + `nonword`) | tục ngữ 25, biển hiệu 23, hành chính 9, ca dao 3 |
| Dung lượng / thời gian sinh | ~35 MB PNG, ~6,6 giây trên CPU |

Vùng bất thường ngắn (trung vị 4 ký tự) trong một câu ngắn (trung vị 29 ký tự) là chủ ý thiết kế: phần lớn câu "quen thuộc", chỉ một chỗ lệch, nên tiên nghiệm ngôn ngữ phát huy mạnh nhất.

## 7. Bộ ảnh chụp thật `real40`

**Quy trình.**

1. `data/real/make_cards.py` (seed 7070, khác seed bộ tổng hợp) sinh 40 thẻ in kèm nhãn, theo đúng 5 loại bất thường và cùng bộ font của bộ tổng hợp.
2. Thẻ được in, cắt rời và chụp bằng điện thoại. Mã thẻ in **ngoài khung cắt** nên không lọt vào ảnh và không gợi ý đáp án cho mô hình.
3. Ảnh được chụp trong điều kiện đa dạng: ánh sáng trong nhà yếu, nền vải và mặt bàn có vân, thẻ cầm tay có ngón tay che một phần mép, thẻ nghiêng, xoay hoặc chụp lệch phối cảnh.
4. Ảnh được đổi tên theo mã thẻ (`R01.jpg`…) và kiểm tra bằng `data/validate.py`.

**Thành phần.** 40 ảnh JPG độ phân giải 1920×2560 (27 ảnh dọc) và 2560×1920 (13 ảnh ngang). Độ dài câu 14–101 ký tự, trung vị 26.

| Loại | Bất thường | Đối chứng | Tổng |
|---|---|---|---|
| `misspelling` | 6 | 3 | 9 |
| `nonword` | 5 | 3 | 8 |
| `odd_number` | 5 | 3 | 8 |
| `code` | 6 | 2 | 8 |
| `rare_name` | 5 | 2 | 7 |
| **Tổng** | **27** | **13** | **40** |

**Lưu ý về nhãn.** 31 thẻ dùng nhãn sinh tự động từ `make_cards.py`. 9 thẻ (R41–R49) được in từ một lần chạy cũ của bộ sinh thẻ nên không có sẵn trong file nhãn. Nhóm gán nhãn thủ công cho 9 thẻ này theo đúng chữ trên ảnh, với loại bất thường và luật tạo lỗi xác định theo cùng quy tắc của bộ sinh (ví dụ "Tiên học lễ, hậu học **dăn**." là luật phụ âm đầu v→d; "Giấy chứng nhận **tuých** nghiệp" là `nonword`). Vì vậy mã thẻ chạy từ R01 đến R49 nhưng không liên tục, và phân bố giữa các loại lệch nhẹ (7–9 thẻ mỗi loại) thay vì đều 8.

![Một số ảnh chụp thật trong real40](../results/figures/data_real40_samples.png)

*Hình D2. Ví dụ ảnh `real40`: hóa đơn nhiều dòng chụp xa trong ánh sáng yếu (R09), thẻ nghiêng (R13), thẻ xoay dọc (R17), ảnh chụp thẳng (R33), thẻ cầm tay bị ngón tay che (R43, R45).*

## 8. Định dạng nhãn (metadata)

Mỗi ảnh là một dòng JSON trong `metadata.jsonl` (bộ tổng hợp) hoặc `data/real/labels.jsonl` (ảnh thật). Có 8 trường **hợp đồng** chung giữa các mô-đun:

| Trường | Ý nghĩa |
|---|---|
| `id` | `<loại>-<số>-<mức>`, đối chứng có chữ `c` (vd `nonword-c0001-blur`); ảnh thật: `real-R01` |
| `image_path` | Đường dẫn ảnh, tương đối so với gốc repo |
| `gt` | Văn bản thật trong ảnh (chuẩn hóa NFC, xuống dòng bằng `\n`) |
| `plausible` | Văn bản "hợp lý hóa", chỉ khác `gt` ở vùng bất thường |
| `anomaly_type` | Một trong 5 loại; mẫu đối chứng giữ loại của mẫu sinh đôi |
| `difficulty` | `clean` / `blur` / `lowres` / `skew` / `noisy`; ảnh thật là `real` |
| `is_control` | `true` nếu là đối chứng (`gt = plausible`) |
| `seed` | Seed riêng của ảnh |

Các trường bổ sung phục vụ phân tích lỗi gồm `base_id`, `pair_id` (cặp bất thường/đối chứng), `anomaly_gt`, `anomaly_plausible`, `anomaly_start`, `anomaly_end` (vị trí vùng bất thường trong `gt`), `frame_id`, `rule` (luật tạo lỗi, vd `onset:tr>ch`, `coda:n>ng`, `receipt:line`) và thông tin render (`font`, `font_size`, `width`, `height`, `difficulty_params`). Năm ảnh cùng `base_id` không độc lập với nhau, nên phần đánh giá lấy mẫu bootstrap theo cụm `base_id`.

## 9. Kiểm soát chất lượng và tái lập

- **Kiểm tra nhãn tự động:** `data/validate.py` kiểm tra mã ảnh không trùng; đủ 8 trường hợp đồng và đúng kiểu dữ liệu; văn bản đã chuẩn hóa NFC; `gt ≠ plausible` ở mẫu bất thường và `gt = plausible` ở đối chứng; vị trí vùng bất thường khớp với `gt`, và thay vùng đó bằng `anomaly_plausible` ra đúng `plausible`; âm tiết `nonword` không có trong từ điển; file ảnh tồn tại và không hỏng. Cả 4 bộ (`smoke20`, `pilot200`, `full1000`, `real40`) đều qua kiểm tra, báo "Không có lỗi".
- **Test đơn vị:** `pytest data/tests` gồm 39 test (luật dấu thanh, luật sai chính tả, âm tiết không tồn tại, tính tất định của bộ sinh, hàm sinh ảnh đơn lẻ cho Demo), tất cả pass.
- **Tái lập từng byte:** cùng seed và cùng font cho ra ảnh giống hệt. `data/fetch_assets.py` kiểm tra SHA-256 của font và danh sách từ; `manifest.json` ghi checksum font và phiên bản Python, Pillow, numpy. Nhóm đã chạy lại `generate.py --n-base 200` (seed 2026) và đối chiếu với bảng kết quả `results/tables/full1000_all_methods_per_sample.jsonl`: khớp 1.000/1.000 mã ảnh và nhãn `gt`. `pilot200` và `smoke20` cũng khớp 100%.
- **Độ đọc được của ảnh:** trên ảnh đối chứng của `full1000`, cấu hình baseline không suy luận đọc đúng hoàn toàn 94,4% (Qwen3.5-4B) và 79,6% (Qianfan-OCR). Trên `real40`, tỉ lệ tương ứng giảm còn 61,5% và 53,8%. Như vậy ảnh tổng hợp đủ rõ để phần lớn lỗi còn lại phản ánh hành vi mô hình chứ không phải ảnh hỏng, đồng thời ảnh chụp thật khó hơn đáng kể (khoảng cách miền giữa ảnh tổng hợp và ảnh thật).

## 10. Hạn chế

- Ảnh tổng hợp vẫn sạch hơn ảnh ngoài đời. `real40` giúp kiểm tra chiều hướng kết luận, nhưng 40 ảnh quá ít để kiểm định thống kê mạnh.
- Bộ ngữ liệu nhỏ (76 khung câu, vài chục tên và mã), nên một số khung câu lặp lại giữa các mẫu gốc.
- Danh sách từ có khoảng 10.600 âm tiết. Một vài "từ không tồn tại" có thể vẫn là từ địa phương hoặc rất hiếm.
- Lỗi hỏi/ngã khác nhau rất ít về hình dạng, dễ lẫn với lỗi nhận dạng, nên được giảm tỉ trọng khi sinh (chỉ 5/30 mẫu `misspelling`).
- 9 thẻ `real40` được gán nhãn thủ công, và phân bố loại của `real40` không hoàn toàn đều.
