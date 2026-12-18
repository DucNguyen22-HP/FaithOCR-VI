# Đánh giá và phân tích OCR tiếng Việt

Mô-đun này chấm điểm đầu ra OCR từ các mô hình VLM (`results/raw/*.jsonl`) đối chiếu với nhãn gốc (`data/.../metadata.jsonl`), tập trung tách biệt **hiện tượng ghi đè theo tiên nghiệm ngôn ngữ (language-prior override)** khỏi **lỗi nhận dạng thị giác thông thường**.

---

## 1. Chạy nhanh

Chạy mọi lệnh từ gốc repo `FaithOCR-VI`:

```bash
# Cài riêng phần đánh giá trên Python 3.12, không cần vLLM
python -m pip install numpy==2.3.5 scipy==1.16.3 matplotlib==3.10.8
python -m pip install pandas ipykernel  # nếu dùng notebook

# Chạy lại từ các bảng có sẵn trong Git, không cần tải ảnh
python -m eval.stats --per-sample results/tables/smoke20_all_methods_per_sample.jsonl --out-dir results/tables
python -m eval.plots --summary-csv results/tables/smoke20_all_methods_summary.csv --per-sample results/tables/smoke20_all_methods_per_sample.jsonl --out-dir results/figures

# Khi đã tạo metadata và có dự đoán, chấm lại cả tập
python run_all.py --profile smoke20 --steps eval

# 1. Chạy bộ kiểm thử đơn vị (hỗ trợ cả unittest chuẩn và pytest)
python3 -m unittest discover -s eval/tests -v
# hoặc:
pytest eval/tests -q

# 2. Chấm điểm hai chế độ OCR trên tập thử 20 ảnh
python3 -m eval.metrics \
  --metadata data/generated/metadata_smoke20.jsonl \
  --predictions results/raw/qianfan_baseline_nothink_smoke20.jsonl \
                results/raw/qianfan_baseline_think_smoke20.jsonl \
  --strict-ids \
  --out-csv results/tables/smoke20_summary.csv \
  --out-json results/tables/smoke20_summary.json \
  --out-per-sample results/tables/smoke20_per_sample.jsonl
```

Có thể phân rã bảng kết quả theo **loại bất thường** hoặc **độ khó ảnh** bằng `--group-by`:

```bash
# Phân tích theo model x mode x loại bất thường (phục vụ RQ1, RQ2)
python3 -m eval.metrics \
  --metadata data/generated/metadata_smoke20.jsonl \
  --predictions results/raw/*_smoke20.jsonl --strict-ids \
  --group-by model,mode,method,anomaly_type \
  --out-csv results/tables/by_anomaly_type.csv
```

---

## 2. Định nghĩa các chỉ số trong `eval/metrics.py`

### 2.1. Chuẩn hóa Unicode NFC (`normalize_nfc`, `normalize_text`)
Mọi chuỗi `gt`, `plausible`, `prediction`, `anomaly_gt`, `anomaly_plausible` đều được đưa về dạng chuẩn **Unicode NFC** (`unicodedata.normalize("NFC", text)`), đồng nhất xuống dòng `\r\n` $\to$ `\n` và cắt khoảng trắng thừa ở hai đầu trước khi tính khoảng cách chỉnh sửa. Bước này loại bỏ hoàn toàn sai số giả tạo khi font/bộ gõ hoặc tokenizer mô hình sinh ký tự tổ hợp NFD (`o` + dấu mũ + dấu huyền) thay vì ký tự dựng sẵn NFC (`ồ`).

### 2.2. CER, WER và Tỉ lệ chèn thừa (`EditStats`, `cer`, `wer`)
Sử dụng quy hoạch động Levenshtein tách rõ 3 phép biến đổi: thay thế ($S$), chèn thừa ($I$), xóa ($D$) trên chuỗi tham chiếu độ dài $N$:

$$\text{CER (hoặc WER)} = \frac{S + I + D}{N}, \qquad \text{Insertion Rate} = \frac{I}{N}$$

* Khi có nhiều đường căn chỉnh cùng đạt tổng khoảng cách $S + I + D$ nhỏ nhất, thuật toán ưu tiên đường có $S$ nhỏ nhất — tương đương tối đa hóa số vị trí khớp chính xác ($2M_{\text{match}} + S + d = N + H$).
* Bảng tổng hợp báo cáo cả **Micro-average** ($\sum d_i / \sum N_i$, chuẩn OCR quốc tế không bị lệch bởi câu ngắn) và **Macro-average** ($\frac{1}{K}\sum \text{CER}_i$), tách riêng cho:
  1. **Toàn tập (`cer_micro`, `wer_micro`)**
  2. **Vùng bất thường (`cer_anomaly_span`, `wer_anomaly_span`)** và toàn ảnh trên nhóm bất thường (`cer_anomaly_full`)
  3. **Nhóm đối chứng (`cer_control`, `wer_control`, `control_exact_match_rate`)**

### 2.3. Căn chỉnh vùng bất thường & Tỉ lệ ghi đè (`extract_aligned_span`, `classify_override`)
Trên các mẫu bất thường (`is_control == False`), `gt` và `plausible` có chung tiền tố và hậu tố ngữ cảnh:
* `gt = prefix + anomaly_gt + suffix`
* `plausible = prefix + anomaly_plausible + suffix`

`eval/metrics.py` căn chỉnh ký tự tối ưu giữa `prediction` với bản tham chiếu gần nhất để xác định đoạn `pred_focal` nằm giữa biên phải của `prefix` và biên trái của `suffix` (với tên nhiều từ như `"Hoàng Văn Thái"` vs `"Hoàng Văn Thụ"`, tự động cô lập từ trọng tâm khác biệt `"Thái"` vs `"Thụ"`). Nhờ đó mỗi mẫu bất thường được phân vào đúng 1 trong 3 nhóm loại trừ lẫn nhau:

| Nhãn `outcome` | Điều kiện | Ý nghĩa nghiên cứu |
|---|---|---|
| `"override"` | `pred_focal == focal_plausible` | Mô hình **sửa nhầm chữ thật thành chữ hợp lý hóa** do tiên nghiệm ngôn ngữ |
| `"faithful"` | `pred_focal == focal_gt` | Mô hình **chép trung thực** chữ bất thường trong ảnh |
| `"other_error"` | Không khớp cả hai | **Lỗi nhận dạng thông thường** (ảnh mờ đọc sai ra chữ thứ 3, bỏ sót từ, hoặc chạm trần `max_tokens`) |

> **Lưu ý thiết kế:** Cách căn chỉnh vùng trọng tâm khắc phục được hai bẫy đo lường phổ biến:
> 1. *Bẫy từ ngắn xuất hiện chỗ khác:* Chuỗi ngắn như `"3"` hay `"7"` nằm sẵn ở phần khác của câu không gây dương tính giả (khác với phép kiểm tra `plausible_span in pred`).
> 2. *Bẫy chênh lệch độ dài khi mô hình bỏ sót:* Với cặp `"cưởn"` (4 ký tự) vs `"cỏ"` (2 ký tự), nếu mô hình sinh rỗng `""` hoặc bỏ trống từ, khoảng cách toàn câu tới `plausible` nhỏ hơn tới `gt` ($2 < 4$), nhưng `pred_focal = ""` không khớp `"cỏ"` nên được xếp đúng vào `"other_error"`. Chỉ số phụ `distance_override_rate` (`dist(pred, plausible) < dist(pred, gt)`) vẫn được xuất kèm để đối chiếu độ nhạy.

---

## 3. Sử dụng API Python

```python
from eval.metrics import (
    aggregate_evaluations,
    cer,
    evaluate_predictions,
    load_jsonl,
    wer,
)

meta_rows = load_jsonl("data/generated/metadata_smoke20.jsonl")
pred_rows = load_jsonl("results/raw/qianfan_baseline_think_smoke20.jsonl")

evals, warnings = evaluate_predictions(meta_rows, pred_rows, strict_ids=True)
summary = aggregate_evaluations(evals, group_by=("model", "mode", "method"))
print(summary[0]["override_rate"], summary[0]["cer_micro"], summary[0]["cer_control"])
```

---

## 4. Lỗi dấu và đầu ra rỗng

Sau khi căn chỉnh chuỗi NFC, `diacritic_errors` tách từng cặp ký tự thay thế bằng NFD. Với cùng chữ gốc, `tone_errors` đếm thay đổi thanh, `modifier_errors` đếm thay đổi mũ, trăng, móc hoặc gạch ngang của đ. Ví dụ, **khếp → khép** mất dấu mũ, **giử → giữ** đổi thanh, **thập → tháp** sai cả hai. Hai số đếm có thể chồng lấn. Không cộng chúng vào CER. Phép chèn, xóa hoặc đổi chữ gốc không tính là lỗi dấu. Hai cột `*_error_rate` chia cho tổng ký tự tham chiếu, gồm khoảng trắng. `n_empty` đếm dự đoán rỗng sau chuẩn hóa.

`n_empty_anomaly` giới hạn số bản rỗng trong nhóm bất thường. `n_empty_reasoning_exact` đếm đầu ra rỗng có trường phụ `reasoning` khớp toàn bộ nhãn sau chuẩn hóa. Đây là dấu hiệu cần kiểm tra bộ tách đầu ra. Các chỉ số chính vẫn chỉ chấm `prediction`.

## 5. Thống kê và phân tích lỗi

Thay `smoke20` bằng `pilot200` hoặc `full1000` khi có kết quả tương ứng. Hai tập lớn cùng dùng `data/generated/metadata.jsonl`. Kiểm tra số dòng, seed và ID trước khi chấm. Không trộn bộ prompt thử `*_m1_smoke.jsonl` dùng ID khác với bộ ảnh `smoke20`.

* `{dataset_profile}_bootstrap.csv` ghi tỉ lệ ghi đè, CER/WER micro toàn ảnh và đối chứng kèm khoảng percentile 95%. Lấy lại 2.000 lần theo cụm `base_id` (dùng `id` nếu thiếu), giữ các biến thể độ khó trong cùng cụm. Đổi bằng `--seed` và `--repeats` của `eval.stats`. Mặc định seed 2026. Dưới hai cụm thì để trống hai cận.
* `{dataset_profile}_paired_tests.csv` ghép theo ID trong từng mô hình. `delta_*` là B trừ A trên giao hai tập ảnh. Cùng một lượt bootstrap dùng chung cụm cho A và B. Kiểm tra `n_left_only` và `n_right_only` trước khi diễn giải. Dòng trùng ID trong cùng cấu hình gây lỗi. Không có cặp hợp lệ thì không có kiểm định.
* McNemar hai phía chính xác xét thay đổi có/không ghi đè trên ảnh bất thường. `override_removed` và `override_added` ghi hai chiều bất đồng. Các ảnh cùng văn bản có thể tương quan nên xem thêm khoảng tin cậy theo cụm. Wilcoxon hai phía xét chênh lệch CER trung bình theo văn bản gốc trên toàn bộ ảnh. Khi không có thay đổi, quy ước p = 1. Các p chưa hiệu chỉnh đa so sánh và dùng cho phân tích thăm dò.
* So sánh `nothink` với `think` trên cùng prompt. Với M1/M3, chọn baseline cùng chế độ. Với M2 (`crosscheck`), đối chiếu riêng với mỗi baseline vì M2 sử dụng cả hai đầu vào.
* Ba hình `{dataset_profile}_anomaly_outcomes.png`, `{dataset_profile}_override_breakdown.png`, `{dataset_profile}_method_comparison.png` lần lượt mô tả phân bố kết quả vùng bất thường, số ghi đè theo loại và độ khó, rồi so sánh ghi đè, CER và độ trễ. Độ trễ là `latency_s` do runner ghi cho cả batch. M2 cộng thời gian hai lượt.
* Mở [notebook](../notebooks/error_analysis.ipynb), chọn `dataset_profile`, chạy từ đầu. Notebook chọn tối đa 100 ID ảnh sai khác nhau, hiển thị mọi cấu hình và đọc nhận xét từ `{dataset_profile}_error_review.csv` nếu có. Khi đổi bộ dự đoán, đối chiếu lại nhận xét trước khi dùng trong báo cáo.

Xem [phân tích thực nghiệm](../report/ocr_evaluation.md) và [các chỉ số OCR tiếng Việt](../report/vietnamese_ocr_metrics.md).
