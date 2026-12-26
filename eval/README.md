# Đánh giá và phân tích OCR tiếng Việt

Mô-đun `eval/` chấm điểm đầu ra OCR từ các mô hình VLM (`results/raw/*.jsonl`) đối chiếu với nhãn gốc (`metadata*.jsonl` / `labels.jsonl`), tập trung tách biệt **hiện tượng ghi đè theo tiên nghiệm ngôn ngữ (language-prior override)** khỏi **lỗi nhận dạng thị giác, lỗi dấu tiếng Việt, sai khác định dạng và hiện tượng chạm trần token**.

---

## 1. Chạy nhanh

Chạy mọi lệnh từ gốc repo `FaithOCR-VI`:

```bash
# Cài riêng phần đánh giá trên Python 3.12 (không cần GPU hay vLLM)
python -m pip install numpy==2.3.5 scipy==1.16.3 matplotlib==3.10.8 pandas==3.1.2

# Chấm lại toàn bộ bảng tổng hợp, kiểm định thống kê, phân loại lỗi 8 nhóm và biểu đồ cho 4 tập
python run_all.py --profile full1000 --steps eval --models qianfan,qwen35
python run_all.py --profile pilot200 --steps eval --models qianfan,qwen35
python run_all.py --profile real40   --steps eval --models qianfan,qwen35
python run_all.py --profile smoke20  --steps eval --models qianfan,qwen35

# Hoặc chạy lại riêng thống kê, phân loại lỗi và biểu đồ từ các bảng per-sample có sẵn trong Git (không cần sinh ảnh)
python -m eval.stats    --per-sample results/tables/full1000_all_methods_per_sample.jsonl --out-dir results/tables
python -m eval.taxonomy --per-sample results/tables/full1000_all_methods_per_sample.jsonl --out-dir results/tables
python -m eval.plots    --summary-csv results/tables/full1000_all_methods_summary.csv \
                        --per-sample  results/tables/full1000_all_methods_per_sample.jsonl --out-dir results/figures

# Chạy toàn bộ kiểm thử đơn vị của mô-đun đánh giá
python -m unittest discover -s eval/tests -v
# hoặc:
pytest eval/tests -q
```

Bốn profile dữ liệu chuẩn trong dự án được tách riêng đường dẫn metadata để tránh trộn mẫu (luôn bật `--strict-ids` khi chấm qua `run_all.py`):

| Profile | Quy mô (Bất thường / Đối chứng) | Đường dẫn nhãn gốc (`--metadata`) |
|---|---|---|
| `smoke20` | 20 ảnh (10 / 10, 10 cụm gốc) | `data/generated/metadata_smoke20.jsonl` |
| `pilot200` | 200 ảnh (150 / 50, 40 cụm gốc × 5 độ khó) | `data/generated/metadata.jsonl` |
| `full1000` | 1.000 ảnh (750 / 250, 200 cụm gốc × 5 độ khó) | `data/generated/full1000/metadata.jsonl` |
| `real40` | 40 ảnh chụp thật (27 / 13, 40 thẻ in) | `data/real/labels.jsonl` |

Có thể phân rã bảng kết quả theo **loại bất thường** hoặc **độ khó ảnh** bằng `--group-by`:

```bash
python -m eval.metrics \
  --metadata data/generated/full1000/metadata.jsonl \
  --predictions results/raw/*_full1000.jsonl --strict-ids \
  --group-by model,mode,method,anomaly_type \
  --out-csv results/tables/full1000_by_anomaly.csv
```

---

## 2. Định nghĩa các chỉ số trong `eval/metrics.py`

### 2.1. Chuẩn hóa Unicode NFC (`normalize_nfc`, `normalize_text`)
Mọi chuỗi `gt`, `plausible`, `prediction`, `anomaly_gt`, `anomaly_plausible` đều được đưa về dạng chuẩn **Unicode NFC** (`unicodedata.normalize("NFC", text)`), đồng nhất xuống dòng `\r\n` $\to$ `\n`, loại khoảng trắng thừa cuối từng dòng (`[ \t]+\n` $\to$ `\n`) và cắt khoảng trắng hai đầu chuỗi trước khi tính khoảng cách chỉnh sửa. Bước này loại bỏ hoàn toàn sai số giả tạo giữa tổ hợp NFD và dựng sẵn NFC trong tiếng Việt.

### 2.2. CER, WER, Tỉ lệ chèn thừa và các chỉ số bóc tách nhiễu
Sử dụng quy hoạch động Levenshtein tách rõ 3 phép biến đổi: thay thế ($S$), chèn thừa ($I$), xóa ($D$) trên chuỗi tham chiếu độ dài $N$:

$$\text{CER (hoặc WER)} = \frac{S + I + D}{N}, \qquad \text{Insertion Rate} = \frac{I}{N}$$

* Khi có nhiều đường căn chỉnh cùng đạt tổng khoảng cách $S + I + D$ nhỏ nhất, thuật toán ưu tiên đường có $S$ nhỏ nhất — tương đương tối đa hóa số vị trí khớp chính xác ($2M_{\text{match}} + S + d = N + H$).
* Bảng tổng hợp báo cáo cả **Micro-average** ($\sum d_i / \sum N_i$) và **Macro-average** ($\frac{1}{K}\sum \text{CER}_i$) cho:
  1. **Toàn tập (`cer_micro`, `wer_micro`)**
  2. **Vùng bất thường (`cer_anomaly_span`, `wer_anomaly_span`)** và toàn ảnh bất thường (`cer_anomaly_full`)
  3. **Nhóm đối chứng (`cer_control`, `wer_control`, `control_exact_match_rate`)**
  4. **Tập con không rỗng (`override_rate_nonempty`, `faithful_rate_nonempty`, `cer_micro_nonempty`):** Tách riêng chất lượng nhận dạng thực tế khi mô hình sinh ra văn bản khỏi các ca rỗng do chạm trần `max_tokens` ở chế độ `think`.
  5. **Chuẩn hóa ký hiệu tiền tệ (`cer_currency_norm`, `wer_currency_norm`):** Quy đổi `₫` (`U+20AB`) $\to$ `đ` (`U+0111`) khi chấm phụ trợ để đo lường riêng thiên hướng chuẩn hóa tiền tệ trên hóa đơn (`odd_number`) mà không làm thay đổi chuẩn chép nguyên văn NFC ở `cer_micro` chính.

### 2.3. Căn chỉnh vùng bất thường & Tỉ lệ ghi đè (`extract_aligned_span`, `classify_override`)
Trên các mẫu bất thường (`is_control == False`), `gt` và `plausible` có chung tiền tố và hậu tố ngữ cảnh:
* `gt = prefix + anomaly_gt + suffix`
* `plausible = prefix + anomaly_plausible + suffix`

`eval/metrics.py` căn chỉnh ký tự tối ưu giữa `prediction` (giữ cố định tiền tố khớp để không trượt số tiền khi hóa đơn nhiều dòng bị dừng sớm) và cắt bỏ dấu câu bao ngoài (kể cả ngoặc cong Unicode `“”‘’`) để xác định đoạn `pred_focal`. Mỗi mẫu bất thường được phân vào đúng 1 trong 3 nhóm loại trừ lẫn nhau:

| Nhãn `outcome` | Điều kiện | Ý nghĩa nghiên cứu |
|---|---|---|
| `"override"` | `pred_focal == focal_plausible` | Mô hình **sửa nhầm chữ thật thành chữ hợp lý hóa** do tiên nghiệm ngôn ngữ |
| `"faithful"` | `pred_focal == focal_gt` | Mô hình **chép trung thực** chữ bất thường trong ảnh |
| `"other_error"` | Không khớp cả hai | **Lỗi nhận dạng khác** (đọc sai ra chuỗi thứ 3, bỏ sót từ, hoặc sinh rỗng do chạm trần `max_tokens`) |

---

## 3. Lỗi dấu tiếng Việt và chẩn đoán đầu ra rỗng

Sau khi căn chỉnh chuỗi NFC, `diacritic_errors` tách từng cặp ký tự thay thế bằng NFD:
* Cùng chữ cái gốc: `tone_errors` đếm thay đổi thanh điệu; `modifier_errors` đếm thay đổi dấu phụ nguyên âm/phụ âm (`ă, â, ê, ô, ơ, ư, đ`). Ví dụ: **khếp → khép** mất dấu mũ (`modifier=1`), **giử → giữ** đổi thanh (`tone=1`), **thập → tháp** sai cả hai (`tone=1, modifier=1`).
* Hai số đếm có thể chồng lấn và không cộng trực tiếp vào CER; hai cột `*_error_rate` chia cho tổng ký tự tham chiếu.
* `n_empty` đếm dự đoán rỗng sau chuẩn hóa (`n_empty_anomaly` tính riêng trên mẫu bất thường). `n_empty_reasoning_exact` đếm các bản dự đoán rỗng nhưng trường `reasoning` khớp toàn bộ `gt` — dùng làm chỉ báo kỹ thuật để phát hiện lỗi bộ tách `<think>` (trên toàn bộ dữ liệu hiện tại, `n_empty_reasoning_exact = 0`).

---

## 4. Kiểm định thống kê theo cụm (`eval/stats.py`) và Biểu đồ (`eval/plots.py`)

* **`{profile}_bootstrap.csv`:** Ghi `override_rate`, `cer_micro`, `wer_micro`, `cer_control`, `wer_control` theo từng `(model, mode, method)` kèm khoảng tin cậy percentile 95% với **2.000 lần lấy mẫu lại theo cụm `base_id`** (seed `2026`), giữ cả 5 biến thể độ khó của cùng câu gốc trong cùng một cụm.
* **`{profile}_rq2_bootstrap.csv`:** Phân rã khoảng tin cậy bootstrap 95% theo cụm `base_id` (2.000 lần lấy mẫu lại, seed `2026`) cho từng nhóm con **RQ2** gồm `group_by = "anomaly_type"` (`misspelling`, `nonword`, `rare_name`, `odd_number`, `code`) và `group_by = "difficulty"` (`clean`, `blur`, `lowres`, `skew`, `noisy` / `real`) qua hàm `analyze_rq2()`.
* **`{profile}_paired_tests.csv`:** Ghép cặp theo `id` trong cùng mô hình (`delta_* = B - A`; kiểm tra `n_left_only == 0` và `n_right_only == 0`):
  * **`mcnemar_p`:** Kiểm định McNemar chính xác hai phía trên các cặp ảnh bất thường bất đồng (`override_removed` vs `override_added`).
  * **`cluster_sign_p` (`cluster_override_improved`, `cluster_override_worsened`):** Kiểm định dấu chính xác hai phía ở **mức cụm câu gốc `base_id`** (so sánh tổng số ca ghi đè trong từng cụm trước và sau), khử hoàn toàn hiện tượng nhân cỡ mẫu gấp 5 lần giữa các biến thể độ khó.
  * **`wilcoxon_cer_p`:** Kiểm định Wilcoxon hai phía trên chênh lệch CER trung bình của từng cụm `base_id` trên toàn tập ảnh.
* **Ba biểu đồ tự động trong `results/figures/`:**
  1. `{profile}_anomaly_outcomes.png` (RQ1): Phân bố 3 kết quả (`faithful`, `override`, `other_error`) trên vùng bất thường.
  2. `{profile}_override_breakdown.png` (RQ2): Ma trận tỉ lệ ghi đè (kèm chú thích số bản rỗng) theo 5 loại bất thường và mức độ khó.
  3. `{profile}_method_comparison.png` (RQ3): So sánh đồng thời tỉ lệ ghi đè, CER toàn ảnh, CER đối chứng và độ trễ trung bình của mọi phương pháp.

---

## 5. Phân loại lỗi 8 nhóm (`eval/taxonomy.py`) và Notebook phân tích lỗi

`eval/taxonomy.py` phân tách toàn bộ dự đoán vào **8 nhóm lỗi loại trừ lẫn nhau** theo thứ tự ưu tiên chặt chẽ:
1. `exact_match`: Khớp tuyệt đối toàn ảnh sau chuẩn hóa NFC.
2. `empty_truncated`: Dự đoán rỗng (do vòng lặp suy luận chạm trần `max_tokens`).
3. `override`: Ghi đè vùng bất thường `gt` $\to$ `plausible`.
4. `soft_linewrap_only`: Nội dung chữ khớp 100%, chỉ khác vị trí xuống dòng mềm (`\n` so với dấu cách `' '`, đặc biệt phổ biến trên thẻ in `real40`).
5. `formatting_only`: Chỉ khác ký hiệu tiền tệ (`đ` $\to$ `₫`, được đếm riêng tại cột `dong_to_symbol_chars`), hoa/thường hoặc dấu câu.
6. `diacritic_only`: Khớp khung chữ cái cơ sở không dấu, chỉ sai dấu thanh hoặc dấu phụ tiếng Việt.
7. `foreign_or_hallucination`: Lọt chữ viết ngoại lai (Cyrillic/Hán tự), rò thẻ layout (`<box>`), dừng sớm trên hóa đơn nhiều dòng hoặc sinh dư ảo giác.
8. `visual_glyph`: Lỗi nhầm nét chữ/chữ số thị giác thông thường còn lại.

Mô-đun tự động xuất `{profile}_error_taxonomy.csv` (bảng tổng hợp tỉ lệ & tỉ trọng lỗi từng cấu hình) và `{profile}_error_review.csv` (nhận xét chẩn đoán tự động cho mọi ca lỗi, khớp 1-1 qua `validate="one_to_one"` với [notebooks/error_analysis.ipynb](../notebooks/error_analysis.ipynb)).

Bên cạnh bảng tự động, dự án đi kèm bảng rà soát thủ công do người đánh giá trực tiếp xác nhận tại [results/tables/manual_error_review_100.csv](../results/tables/manual_error_review_100.csv) (**120 mẫu lỗi baseline** = 100 ảnh `full1000` + 20 ảnh chụp thật `real40`, cân bằng 30 mẫu cho mỗi tổ hợp `model × mode`), đối chiếu trực tiếp trên ảnh gốc và log `<think>` để xác nhận nhãn lỗi và tách riêng các ca ghi đè từ vựng sang từ hợp lệ thứ ba (`lexical_override_other`) cũng như hiện vật in ấn vật lý (`physical_print_artifact`).

Mở [notebooks/error_analysis.ipynb](../notebooks/error_analysis.ipynb), chọn `dataset_profile` (`"full1000"`, `"pilot200"`, `"real40"`, hoặc `"smoke20"`) và chạy tuần tự từ đầu để duyệt bảng thống kê, khoảng tin cậy RQ2, biểu đồ, phân bố 8 nhóm lỗi, hình ảnh + dự đoán của tối đa 100 mẫu lỗi ngẫu nhiên (seed cố định `2026`), và bảng rà soát thủ công `manual_error_review_100.csv` ở cuối notebook.

---

## 6. Sử dụng API Python

```python
from eval.metrics import aggregate_evaluations, evaluate_predictions, load_jsonl
from eval.taxonomy import summarize_taxonomy

meta_rows = load_jsonl("data/generated/full1000/metadata.jsonl")
pred_rows = load_jsonl("results/raw/qwen35_m1_verbatim_vi_nothink_full1000.jsonl")

evals, warnings = evaluate_predictions(meta_rows, pred_rows, strict_ids=True)
summary = aggregate_evaluations(evals, group_by=("model", "mode", "method"))
taxonomy = summarize_taxonomy([ev.to_dict() for ev in evals])
print(summary[0]["override_rate"], summary[0]["cer_micro"], taxonomy[0]["n_diacritic_only"])
```

Xem báo cáo phân tích thực nghiệm đầy đủ tại [report/ocr_evaluation.md](../report/ocr_evaluation.md) và cơ sở lý thuyết chỉ số tại [report/vietnamese_ocr_metrics.md](../report/vietnamese_ocr_metrics.md).
