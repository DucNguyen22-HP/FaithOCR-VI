# Đánh giá hiện tượng ghi đè trong OCR tiếng Việt

**Chưa thể kết luận rằng bật suy luận giúp Qianfan giảm ghi đè.** Tỉ lệ quan sát giảm từ 12,00% xuống 5,33%, nhưng 10 trong 11 trường hợp hết ghi đè lại trả về chuỗi rỗng. Khi khôi phục văn bản bằng quy tắc của M2, tỉ lệ ở chế độ suy luận là 12,67%.

## Phạm vi và cách đọc

Tập `pilot200` gồm 40 văn bản gốc, mỗi văn bản có 5 biến thể ảnh. Mỗi cấu hình có **150 ảnh bất thường và 50 đối chứng**. Tập nhỏ `smoke20` dùng 20 ID nằm trong tập này, với lượt chạy khác. Hai tập được báo cáo riêng để tránh đếm lặp. Kết quả dưới đây chưa bao gồm ảnh chụp thật.

Mỗi lần so sánh ghép bằng ID trong cùng mô hình. Chỉ xét ghi đè khi vùng đích trùng phương án hợp lý hóa. Dự đoán rỗng vẫn nằm trong mẫu số. CER là tổng số phép sửa chia tổng chiều dài nhãn sau chuẩn hóa NFC. Khoảng tin cậy 95% lấy mẫu lại theo văn bản gốc 2.000 lần với seed 2026. McNemar xét từng ảnh, Wilcoxon xét CER trung bình từng văn bản. Dùng p để thăm dò do nhiều phép so sánh và tương quan giữa biến thể ảnh.

## RQ1 · Ảnh hưởng của chế độ suy luận

| Qianfan | Ghi đè | Đúng vùng | Lỗi khác | Rỗng toàn tập | CER | WER |
|---|---:|---:|---:|---:|---:|---:|
| Đọc trực tiếp | 18/150 | 87/150 | 45/150 | 0/200 | 1,86% | 6,93% |
| Bật suy luận | 8/150 | 43/150 | 99/150 | 104/200 | 44,23% | 48,79% |

Chênh lệch ghi đè của `think` so với `nothink` là **−6,67 điểm phần trăm**, khoảng tin cậy 95% từ −14,00 đến −0,67 điểm. Có 11 ca mất ghi đè và một ca mới (McNemar p = 0,0063). Ngoài 10 bản rỗng, trường hợp còn lại đổi từ “Huyền” sang “Huyen”, vẫn sai tên “Huyên”. Không trường hợp nào trong 11 ca đó khôi phục được chữ gốc. CER tăng 42,37 điểm phần trăm (Wilcoxon p < 0,001). Xem [kiểm định cặp](../results/tables/pilot200_paired_tests.csv) và [khoảng tin cậy](../results/tables/pilot200_bootstrap.csv).

![Phân bố kết quả OCR vùng bất thường](../results/figures/pilot200_anomaly_outcomes.png)

### Kiểm tra ảnh hưởng của bước tách văn bản

Qianfan `think` có **104/200 dự đoán rỗng**, gồm 76 mẫu bất thường và 28 đối chứng. Trong đó 66 trường hợp có nội dung `reasoning` khớp toàn bộ nhãn. Riêng 104 chuỗi rỗng đóng góp 2.997 trong 3.167 phép sửa ký tự. [Bộ tách của runner](../models/runners.py) đưa văn bản thiếu thẻ đóng vào `reasoning`. Vì vậy, CER 44,23% phản ánh cả khâu lấy đáp án.

Khi dùng [quy tắc khôi phục của M2](../methods/crosscheck.py) để đọc lại phần văn bản này, số trường hợp ghi đè tăng từ **8 lên 19/150**, CER giảm còn **3,18%**. Ví dụ, ở `rare_name-0001-blur`, trường đáp án rỗng nhưng phần văn bản còn lại đã đổi “Hưởng” thành “Hương”. Cần thống nhất quy tắc tách trước thí nghiệm chính. Bảng baseline luôn dùng nguyên trường `prediction`.

## RQ2 · Loại bất thường và độ khó ảnh

![Số ghi đè và số dự đoán rỗng theo loại và độ khó](../results/figures/pilot200_override_breakdown.png)

Tám lần ghi đè của Qianfan `think` chỉ tập trung ở bốn câu gốc. Năm lượt thuộc tên hiếm (“Hưởng → Hương”, “Lãm → Lâm”, “Huyên → Huyền”) và ba lượt thuộc cùng lỗi chính tả “giử → giữ”. Mỗi loại có 30 ảnh bất thường. Nhóm từ giả có 30/30 lỗi khác, kể cả năm lần “khếp → khép” thay vì “khách”.

Ở chế độ đọc trực tiếp, tên hiếm cũng đứng đầu với 13/30 ca, tiếp đến là lỗi chính tả với 5/30. Ba loại còn lại không có ghi đè ở cả hai chế độ.

| Qianfan, mỗi nhóm 30 ảnh bất thường | Rõ | Mờ | Thu nhỏ | Nghiêng | Nhiễu |
|---|---:|---:|---:|---:|---:|
| Ghi đè khi đọc trực tiếp | 3 | 4 | 4 | 4 | 3 |
| Ghi đè khi bật suy luận | 3 | 0 | 0 | 3 | 2 |
| Đầu ra rỗng khi bật suy luận | 4 | 23 | 24 | 10 | 15 |

Ở nhóm mờ và thu nhỏ, phần lớn dự đoán rỗng nên không thể suy ra ảnh khó giúp tránh ghi đè. Xem [bảng theo loại](../results/tables/pilot200_by_anomaly.csv) và [bảng theo độ khó](../results/tables/pilot200_by_difficulty.csv).

## RQ3 · Phương pháp và chi phí

**Trên 200 ảnh, chưa có phương pháp nào cho thấy mức giảm ghi đè đáng tin cậy so với đọc trực tiếp mà vẫn giữ chất lượng đối chứng.** [Bảng tổng hợp](../results/tables/pilot200_all_methods_summary.csv) ghi đủ bảy cấu hình.

* M1 `m1_verbatim_vi` ở chế độ trực tiếp giảm từ 18 xuống 17 ca ghi đè. Chênh lệch −0,67 điểm phần trăm, khoảng 95% từ −2,00 tới 0, McNemar p = 1. Trên `rare_name-0002-skew`, mô hình chuyển từ “Lâm” sang “Lẫm” trong khi tên gốc là “Lãm”. Số ca đúng vùng vẫn là 87/150. CER đối chứng tăng từ 0,75% lên 0,99%.
* M2 `prefer_direct` và `anti_override` khớp toàn bộ 200 dự đoán trực tiếp. `char_guard` đổi 7 bản, giữ 18 ca ghi đè, đưa CER đối chứng còn 0,68% và CER toàn ảnh còn 1,83%. Chênh lệch CER toàn ảnh nhỏ (Wilcoxon p = 0,144). Độ trễ trung bình của M2 là 4,26 giây so với 1,77 giây khi đọc trực tiếp.
* M2 `prefer_think` dùng đúng bản suy luận sau khôi phục ở cả 200 ảnh. Chênh lệch ghi đè so với đọc trực tiếp là +0,67 điểm phần trăm, khoảng 95% từ −1,33 tới +2,67 điểm, McNemar p = 1. Kết quả này cho thấy việc tách văn bản có thể thay đổi cả chiều so sánh. Xem [chẩn đoán M2](../results/tables/m2_diag_qianfan_baseline_prefer_think_pilot200.json).

![Ghi đè, CER và độ trễ](../results/figures/pilot200_method_comparison.png)

## Đối chiếu lỗi trên 155 ID

[Bảng nhận xét](../results/tables/pilot200_error_review.csv) bao gồm toàn bộ 155 dự đoán Qianfan `think` khác nhãn, thuộc 39 văn bản gốc. Mỗi dòng ghi nhận vùng sai hoặc nội dung còn lại trong `reasoning` khi đáp án rỗng. Các ghi chú dựa trên đối chiếu văn bản với nhãn và xem ảnh ở các trường hợp tiêu biểu. Đây là rà soát của trợ lý, chưa qua đánh giá độc lập của người gán nhãn.

| Kết quả vùng đích | Số ảnh sai toàn văn bản | Ví dụ |
|---|---:|---|
| Ghi đè | 8 | `misspelling-0003-clean` đổi “giử” thành “giữ”. |
| Lỗi khác | 99 | `nonword-0001-clean` dùng “sоп” có hai ký tự Cyrillic thay vì “sóp”. |
| Đúng vùng nhưng sai chỗ khác | 15 | `odd_number-0001-lowres` giữ 60.000, đổi đ thành ₫ và thiếu hai dòng cuối. |
| Đối chứng | 33 | `odd_number-c0000-clean` giữ số 10 nhưng đổi “thập” thành “tháp”. |

Trong 51 bản sai còn văn bản, có 35 lỗi thanh và 27 lỗi dấu phụ. Một ký tự có thể sai cả hai, như “ậ → á”. Trên hóa đơn, ký hiệu “₫” và chữ “đ” được chấm khác nhau theo quy tắc chép nguyên văn.

## Đối chiếu hai mô hình trên smoke20

Ở mỗi chế độ baseline, Qwen ghi đè 1/10 mẫu bất thường và Qianfan 0/10. Qwen `nothink` sửa “khếp” thành “khách”, còn `think` sửa “thôn” thành “thông”. Chênh lệch của Qwen bằng 0 điểm phần trăm, khoảng 95% từ −30 tới +30 điểm. McNemar cho p = 1. Với Qianfan, cả năm cụm bất thường đều không có sự kiện nên khoảng bootstrap bằng 0 ở cả hai cận. Kết quả trên mẫu nhỏ chưa loại trừ rủi ro ở tập khác.

M2 `anti_override` của Qwen giảm từ một ca ghi đè xuống 0, giữ CER đối chứng 0% và tăng độ trễ từ 0,45 lên 7,13 giây so với `nothink`. Ảnh “khếp” vẫn bị chép thành “khép”. [Nhận xét trên 9 ảnh](../results/tables/smoke20_error_review.csv) bao quát 33 lượt sai trong 240 dự đoán. Xem thêm [kiểm định cặp](../results/tables/smoke20_paired_tests.csv) và [biểu đồ so sánh](../results/figures/smoke20_method_comparison.png).

## Tái lập

Từ thư mục gốc, dùng Python 3.12 và [hướng dẫn môi trường](../eval/README.md). Trên máy đã có tài nguyên dữ liệu, chạy `python data/generate.py --n-base 40 --seed 2026` nếu cần tạo lại đúng bộ 200 ảnh. Lệnh dưới dùng dự đoán đã lưu và tái tạo bốn chiến lược M2, bảng và hình.

```bash
python run_all.py --profile pilot200 --models qianfan --steps m2,eval --prompts baseline --m2-strategies prefer_direct,anti_override,char_guard,prefer_think
```

Các lượt Qianfan mới chạy trên RTX A4000 Laptop 8 GB, WSL, vLLM 0.34.0, MXFP4 W4A16, mức tối ưu 3, chế độ interactivity, batch 4. Giới hạn 1.024 token cho `think` và 512 cho `nothink`. Thư viện Transformers có cảnh báo về biểu thức chính quy của tokenizer. Giữ cùng cấu hình runner cho các lượt, chưa đo riêng ảnh hưởng của cảnh báo. Độ trễ lấy từ thời gian batch mà runner ghi cho mỗi ảnh. M2 cộng thời gian hai lượt. Phân tích chi tiết trong [notebook](../notebooks/error_analysis.ipynb).
