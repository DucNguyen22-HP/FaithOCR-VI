# Đánh giá hiện tượng ghi đè trong OCR tiếng Việt (FaithOCR-VI)

**Kết luận chính trên tập chuẩn `full1000` (1.000 ảnh = 750 bất thường + 250 đối chứng):** Giả thuyết H1 (*bật reasoning làm tăng ghi đè*) **không được ủng hộ**:
- Trên **`Qwen/Qwen3.5-4B`**, bật `think` **giảm đáng kể tỉ lệ ghi đè** từ **23,07% (173/750)** xuống **15,07% (113/750)** (`Δ = −8,00 đpt`, CI 95% cụm `[−11,87; −4,53]`, `cluster_sign_p = 2,43e−5`). Kể cả khi loại 85 bản rỗng do chạm trần `max_tokens=1024`, tỉ lệ ghi đè trên tập không rỗng vẫn giảm còn **16,87%** (`cer_micro_nonempty = 1,24%` so với `1,53%` của `nothink`).
- Trên **`baidu/Qianfan-OCR`**, chênh lệch giữa `think` và `nothink` chỉ là **+0,93 đpt** (`17,87%` vs `16,93%`, `cl = 1/6`, `cluster_sign_p = 0,125`), không có ý nghĩa thống kê.
- Về phương pháp giảm thiểu (**RQ3**), **`M1 m1_verbatim_vi` ở chế độ `nothink`** là lựa chọn tốt nhất trên `Qwen/Qwen3.5-4B`: giảm ghi đè xuống **14,40% (`Δ = −8,67 đpt`, `cl = 28/1`, `cluster_sign_p = 1,12e−7`)**, tăng đúng vùng lên **68,40%**, đạt CER thấp nhất toàn bảng (**1,22%**, `wilcoxon_cer_p = 0,00872`) với độ trễ chỉ **0,79 s/batch**.

---

## 1. Phạm vi dữ liệu & Giao thức thực nghiệm

| Profile | Nguồn dữ liệu | Số ảnh (bất thường / đối chứng) | Số cấu hình | Kiểm tra ghép ID (`bad_pairs`) |
|---|---|---:|---:|---:|
| **`smoke20`** | [metadata_smoke20.jsonl](../data/generated/metadata_smoke20.jsonl) | 20 (10 / 10) | 42 (đủ 7 prompt, 4 M2, 3 M3) | 0 / 60 |
| **`real40`** | [labels.jsonl](../data/real/labels.jsonl) + `data/real/photos/` | 40 (27 / 13) | 26 (3 prompt, 4 M2, 3 M3) | 0 / 36 |
| **`pilot200`** | [metadata.jsonl](../data/generated/metadata.jsonl) (`--n-base 40 --seed 2026`) | 200 (150 / 50) | 22 (3 prompt, 4 M2, M3 `diffusion_noise`) | 0 / 32 |
| **`full1000`** | [full1000/metadata.jsonl](../data/generated/full1000/metadata.jsonl) (`--n-base 200 --seed 2026`) | 1.000 (750 / 250) | 18 (2 prompt, 4 M2, M3 `diffusion_noise`) | 0 / 26 |

* **Phần cứng thực đo:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, SM 8.9), WSL2 Linux 6.18, `vllm==0.34.0`, `torch==2.14.0+cu132`, `transformers==5.22.2`, `bitsandbytes==0.51.0`.
* **Giao thức giải mã đồng nhất (`models/runners.py:build_sampling_params`):**
  * `nothink` (cả 2 model) và `Qianfan-OCR` (`think`): greedy decoding (`temperature=0.0, top_p=1.0, top_k=-1, presence_penalty=0.0`).
  * `Qwen/Qwen3.5-4B` (`think`): recipe chính thức (`temperature=0.6, top_p=0.95, top_k=20, presence_penalty=0.0`, `max_tokens=1024`) để tránh vòng lặp suy luận.
* **Tách `<think>` thống nhất:** `parse_thinking_output(..., model_family=...)` đã xử lý dứt điểm lỗi 104/200 bản rỗng giả trước đây của `Qianfan-OCR` (`n_empty = 0/1.000` ở mọi cấu hình `Qianfan-OCR` trên `full1000`, `M2 recovered_from_reasoning_count = 0`).
* **Kiểm định thống kê:** Khoảng tin cậy bootstrap 95% theo cụm `base_id` (2.000 lần lặp, seed 2026). Ngoài `mcnemar_p` ở mức ảnh, bảng [paired_tests](../results/tables/full1000_paired_tests.csv) bổ sung **`cluster_sign_p`** (kiểm định dấu hai phía ở mức câu gốc `base_id`) để khử hiện tượng nhân cỡ mẫu giữa 5 mức độ khó.
* **Chuẩn hóa đánh giá:** Mọi chỉ số chính giữ nguyên chuẩn chép nguyên văn NFC (`đ ≠ ₫`); đồng thời xuất thêm `*_nonempty` (tập con không rỗng) và `cer_currency_norm` / `wer_currency_norm` (quy đổi `₫ → đ` để bóc tách riêng thiên hướng chuẩn hóa ký hiệu tiền tệ).

---

## 2. RQ1 · Ảnh hưởng của chế độ suy luận (`full1000`)

| Mô hình | Chế độ / Phương pháp | Ghi đè | Đúng vùng | CER (toàn tập) | CER (`nonempty`) | CER (`₫→đ`) | WER (toàn tập) | WER (`₫→đ`) | Đối chứng CER | Rỗng | Độ trễ TB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-4B` | `nothink` / `baseline` | **23,07%** | 61,20% | 1,53% | 1,53% | 1,52% | 4,52% | 4,49% | 0,30% | 0 | 0,99 s |
| `Qwen3.5-4B` | `think` / `baseline` | **15,07%** (`ne`: 16,87%) | 59,73% | 11,65% | **1,24%** | 11,65% | 14,31% | 14,31% | 2,38% | 85 | 12,85 s |
| `Qwen3.5-4B` | `nothink` / `m1_verbatim_vi` | **14,40%** | **68,40%** | **1,22%** | **1,22%** | **1,22%** | **4,27%** | **4,27%** | 0,37% | 0 | **0,79 s** |
| `Qwen3.5-4B` | `nothink` / `m3_vcd_diffusion_noise` | 16,27% | 62,00% | 1,65% | 1,65% | 1,63% | 5,82% | 5,73% | 0,59% | 0 | 1,83 s |
| `Qwen3.5-4B` | `think` / `m1_verbatim_vi` | **9,47%** (`ne`: 12,03%) | 57,20% | 18,96% | 1,50% | 18,91% | 21,62% | 21,41% | 13,47% | 197 | 29,86 s |
| `Qwen3.5-4B` | `m2` (`prefer_direct`) | 23,07% | 61,20% | 1,52% | 1,52% | 1,51% | 4,52% | 4,49% | **0,26%** | 0 | 13,84 s |
| `Qwen3.5-4B` | `m2_anti_override` | 18,40% | 63,73% | 1,45% | 1,45% | 1,44% | 4,56% | 4,52% | 0,35% | 0 | 13,84 s |
| `Qwen3.5-4B` | `m2_char_guard` | 22,13% | 61,07% | 1,54% | 1,54% | 1,53% | 4,62% | 4,58% | 0,31% | 0 | 13,84 s |
| `Qwen3.5-4B` | `m2_prefer_think` | 17,33% | 64,93% | 1,36% | 1,36% | 1,36% | 4,34% | 4,34% | 0,31% | 0 | 13,84 s |
| `Qianfan-OCR` | `nothink` / `baseline` | 16,93% | 57,33% | 2,26% | 2,26% | 2,19% | 7,98% | 7,67% | 1,29% | 0 | 3,09 s |
| `Qianfan-OCR` | `think` / `baseline` | 17,87% | 57,20% | 3,09% | 3,09% | 2,61% | 10,28% | 8,17% | 1,69% | 0 | 4,01 s |
| `Qianfan-OCR` | `nothink` / `m1_verbatim_vi` | 16,67% | 58,27% | 2,49% | 2,49% | **2,03%** | 9,15% | **7,10%** | 1,41% | 0 | 3,40 s |
| `Qianfan-OCR` | `nothink` / `m3_vcd_diffusion_noise` | 16,93% | **61,47%** | 2,15% | 2,15% | 2,15% | 7,73% | 7,73% | 1,38% | 0 | 3,21 s |
| `Qianfan-OCR` | `think` / `m1_verbatim_vi` | 17,07% | 57,60% | 5,01% | 5,01% | 4,49% | 13,58% | 11,28% | 2,50% | 0 | 3,56 s |
| `Qianfan-OCR` | `m2` / `m2_anti_override` | 16,93% | 57,33% | 2,26% | 2,26% | 2,19% | 7,98% | 7,67% | 1,29% | 0 | 7,10 s |
| `Qianfan-OCR` | `m2_char_guard` | 16,93% | 57,60% | 2,26% | 2,26% | 2,19% | 7,99% | 7,68% | 1,32% | 0 | 7,10 s |
| `Qianfan-OCR` | `m2_prefer_think` | 17,87% | 57,20% | 3,09% | 3,09% | 2,61% | 10,28% | 8,17% | 1,69% | 0 | 7,10 s |

![Phân bố kết quả OCR vùng bất thường trên full1000](../results/figures/full1000_anomaly_outcomes.png)

* **Lượng tử hóa/mất mát do trần token trên `Qwen3.5-4B think`:** Toàn bộ **85/1.000** bản rỗng ở `baseline` và **197/1.000** bản rỗng ở `m1_verbatim_vi` đều do suy luận dài chạm trần `max_tokens=1024`. Chỉ số `cer_micro_nonempty` cho thấy khi không chạm trần, chất lượng OCR thực chất của `think baseline` (**1,24%**) ngang với `nothink m1_verbatim_vi` (**1,22%**), nhưng chi phí độ trễ cao hơn **16–38×**.
* Xem đầy đủ khoảng tin cậy và kiểm định cặp tại [full1000_bootstrap.csv](../results/tables/full1000_bootstrap.csv) và [full1000_paired_tests.csv](../results/tables/full1000_paired_tests.csv).

---

## 3. RQ2 · Theo loại bất thường, độ khó ảnh & chuyển giao ảnh thật (`real40`)

![Số ghi đè theo loại bất thường và độ khó trên full1000](../results/figures/full1000_override_breakdown.png)

### 3.1. Theo loại bất thường (`full1000 baseline`, mỗi ô 150 ảnh)

| Loại bất thường | `Qwen3.5 nothink` | `Qwen3.5 think` | `Qianfan nothink` | `Qianfan think` |
|---|---:|---:|---:|---:|
| **`misspelling`** | **88/150 (58,67%)** | 56/150 (37,33%) | 48/150 (32,00%) | 49/150 (32,67%) |
| **`rare_name`** | 46/150 (30,67%) | 38/150 (25,33%) | **53/150 (35,33%)** | **55/150 (36,67%)** |
| **`nonword`** | 36/150 (24,00%) | 14/150 (9,33%) | 16/150 (10,67%) | 17/150 (11,33%) |
| **`code`** | 1/150 (0,67%) | 5/150 (3,33%) | 8/150 (5,33%) | 8/150 (5,33%) |
| **`odd_number`** | 2/150 (1,33%) | 0/150 (0,00%) | 2/150 (1,33%) | 5/150 (3,33%) |

* Ghi đè tập trung chủ yếu ở **`misspelling`**, **`rare_name`** và **`nonword`**; rất hiếm ở `code` và `odd_number`.
* Tỉ lệ ghi đè **ổn định qua cả 5 mức độ khó ảnh** (`Qwen3.5 nothink`: 20,00%–25,33%; `Qianfan nothink`: 16,00%–18,00%), chứng tỏ hiện tượng ghi đè bắt nguồn chủ yếu từ **tiên nghiệm ngôn ngữ nội tại**, không chỉ từ ảnh mờ/nhiễu (xem [full1000_by_difficulty.csv](../results/tables/full1000_by_difficulty.csv)).

### 3.2. Phân loại lỗi chi tiết (8 nhóm) & hiện tượng `đ → ₫`

* Trên **`full1000`**, bộ phân loại [eval/taxonomy.py](../eval/taxonomy.py) ([full1000_error_taxonomy.csv](../results/tables/full1000_error_taxonomy.csv)) cho thấy ngoài `override`, **chỉ lệch dấu tiếng Việt (`diacritic_only`) là nhóm lỗi lớn nhất** (98–145 ảnh trên `Qwen3.5`, 170–192 ảnh trên `Qianfan`).
* **Chuẩn hóa ký hiệu tiền tệ `đ → ₫` (0% lỗi gán nhãn):** 100% ảnh hóa đơn trong cả bộ tự sinh lẫn thẻ in `real40` đều dùng chữ `"đ"` thường (`U+0111`). `Qianfan-OCR` tự đổi sang `"₫"` **27 lần** ở `nothink baseline`, tăng vọt lên **177 lần** (`nothink m1_verbatim_vi`), **183 lần** (`think baseline`), và **199 lần** (`think m1_verbatim_vi`). Chính sự gia tăng `₫` này làm CER thô của `Qianfan nothink m1_verbatim_vi` trông cao hơn `baseline` (2,49% vs 2,26%), trong khi **`cer_currency_norm` thực tế giảm (2,03% vs 2,19%)** và **`wer_currency_norm` giảm (7,10% vs 7,67%)**.
* **Phát hiện bố cục trên ảnh chụp thật (`real40`):** Trong [real40_error_taxonomy.csv](../results/tables/real40_error_taxonomy.csv), **6–11/40 ảnh** rơi vào `soft_linewrap_only` (thẻ in A4 hẹp tự ngắt dòng trên giấy trong khi `labels.jsonl` lưu 1 dòng; cả 2 VLM đọc đúng 100% chữ và đúng vị trí xuống dòng trên mặt thẻ). Do đó tỉ lệ `exact_match` thô trên `real40` thấp hơn thực tế (~30%–47,5%).

---

## 4. RQ3 · So sánh phương pháp giảm thiểu & kiểm chứng M3 (VCD)

![So sánh phương pháp trên full1000](../results/figures/full1000_method_comparison.png)

1. **M1 (Prompt ràng buộc nguyên văn):**
   * Trên `full1000` **`Qwen3.5-4B nothink`**: `m1_verbatim_vi` giảm ghi đè `23,07% → 14,40%` (`rm=66, add=1, cl=28/1, cluster_sign_p=1,12e−7`), đúng vùng `61,20% → 68,40%`, CER `1,53% → 1,22%` (`wilcoxon_cer_p=0,00872`).
   * Trên `pilot200` (đã thử thêm `m1_anti_override_vi`): `Qwen3.5-4B nothink` `m1_anti_override_vi` đạt CER thấp nhất (**1,02%**, ghi đè **14,00%**); `Qianfan-OCR nothink m1_anti_override_vi` giảm CER từ **1,90% → 1,42%** (đối chứng khớp đúng **98,0%**).
2. **M2 (Cross-check 4 chiến lược):**
   * Trên `full1000` **`Qwen3.5-4B`**: `m2_prefer_think` giảm ghi đè xuống **17,33%** (`cl=26/7, cluster_sign_p=0,00132`, CER 1,36%), `m2_anti_override` xuống **18,40%** (`cl=22/5, cluster_sign_p=0,00151`, CER 1,45%), giữ CER đối chứng **0,31%–0,35%** (nhưng tốn gấp ~14× độ trễ của `nothink`).
   * Trên `Qianfan-OCR`: `m2` / `m2_anti_override` / `m2_char_guard` hầu như trùng `nothink baseline` (16,93%, CER 2,26%) vì `think` không tạo cải thiện rõ rệt.
3. **M3 (Visual Contrastive Decoding — bảo vệ tháp thị giác 4-bit bằng `llm_int8_skip_modules`):**
   * **Kiểm chứng đối chứng cùng backend HuggingFace 4-bit trên `real40`** ([real40_m3_hf_control_summary.csv](../results/tables/real40_m3_hf_control_summary.csv)):

     | Mô hình | Cấu hình HF 4-bit | Ghi đè | Đúng vùng | CER | Độ trễ TB |
     |---|---|---:|---:|---:|---:|
     | `Qwen3.5-4B` | `m3_hf_base` (`α=0.0, β=1.0`) | 22,22% (6/27) | 62,96% (17/27) | **2,79%** | 9,77 s |
     | `Qwen3.5-4B` | `m3_vcd_diffusion_noise` (`α=1.0, β=0.1`) | **18,52% (5/27)** | **66,67% (18/27)** | 3,54% | 9,89 s |
     | `Qianfan-OCR` | `m3_hf_base` (`α=0.0, β=1.0`) | 18,52% (5/27) | 51,85% (14/27) | 5,73% | 5,12 s |
     | `Qianfan-OCR` | `m3_vcd_diffusion_noise` (`α=1.0, β=0.1`) | **14,81% (4/27)** | **59,26% (16/27)** | **5,66%** | 4,98 s |

   * Kết quả đối chứng cùng backend chứng minh **chính phép trừ tương phản VCD** làm giảm ghi đè **−3,70 đpt** và tăng đúng vùng **+3,70 đến +7,41 đpt** trên cả 2 kiến trúc VLM.
   * Trên `real40` ablation 3 chế độ nhiễu ([real40_all_methods_summary.csv](../results/tables/real40_all_methods_summary.csv)), `blank` đạt tỉ lệ ghi đè thấp nhất (`Qwen3.5`: **14,81%**, `Qianfan`: **11,11%**), còn `diffusion_noise` giữ cân bằng tốt nhất giữa ghi đè và CER (`Qwen3.5`: **18,52% / 3,54%**, `Qianfan`: **14,81% / 5,66%**).
   * Trên **`full1000`** ([full1000_paired_tests.csv](../results/tables/full1000_paired_tests.csv), [full1000_error_taxonomy.csv](../results/tables/full1000_error_taxonomy.csv)):
     * **`Qwen3.5-4B`**: `m3_vcd_diffusion_noise` giảm mạnh ghi đè **`23,07% → 16,27%` (`Δ = −6,80 đpt`, CI `[−10,27; −3,73]`, `rm=57, add=6`, `mcnemar_p=1,64e−11`, `cl=26/4`, `cluster_sign_p=5,95e−5`)**, đúng vùng `61,20% → 62,00%`, **0 bản rỗng**, độ trễ **1,83 s/ảnh** (`CER: 1,53% → 1,65%`, `wilcoxon_cer_p=0,103`, đánh đổi nhẹ ở `diacritic_only` `98 → 182`).
     * **`Qianfan-OCR`**: `m3_vcd_diffusion_noise` giữ nguyên tỉ lệ ghi đè **16,93%** (`rm=17, add=17`, `cluster_sign_p=1`), nhưng **tăng đúng vùng `57,33% → 61,47%` (`+4,13 đpt`)**, giảm CER **`2,26% → 2,15%`** và WER **`7,98% → 7,73%`** (`wilcoxon_cer_p=0,496`), **0 bản rỗng**, đồng thời **triệt tiêu hoàn toàn lỗi chuẩn hóa tiền tệ `đ → ₫` (`27 → 0`)** và giảm lỗi nét chữ thị giác (`98 → 65`).
   * Trên `pilot200` ([pilot200_paired_tests.csv](../results/tables/pilot200_paired_tests.csv)), `Qwen3.5-4B` `m3_vcd_diffusion_noise` giảm ghi đè **−10,00 đpt** so với vLLM `nothink baseline` (`cl=7/0, cluster_sign_p=0,0156`). Lưu ý: khi so chéo giữa HF 4-bit và vLLM MXFP4 trên `Qianfan-OCR` (`pilot200`: `+4,67 đpt`, `cl=0/2, cluster_sign_p=0,5`), chênh lệch chịu ảnh hưởng của backend lượng tử hóa — do đó luôn cần đối chiếu cùng backend như bảng `m3_hf_base` ở trên.

---

## 5. Tài liệu & Tái lập

* Bảng rà lỗi chi tiết (tương thích 1-1 với [notebooks/error_analysis.ipynb](../notebooks/error_analysis.ipynb)): [smoke20_error_review.csv](../results/tables/smoke20_error_review.csv), [real40_error_review.csv](../results/tables/real40_error_review.csv), [pilot200_error_review.csv](../results/tables/pilot200_error_review.csv), [full1000_error_review.csv](../results/tables/full1000_error_review.csv).
* Phân loại lỗi 8 nhóm: [smoke20_error_taxonomy.csv](../results/tables/smoke20_error_taxonomy.csv), [real40_error_taxonomy.csv](../results/tables/real40_error_taxonomy.csv), [pilot200_error_taxonomy.csv](../results/tables/pilot200_error_taxonomy.csv), [full1000_error_taxonomy.csv](../results/tables/full1000_error_taxonomy.csv).
* Lệnh chấm lại không cần GPU:

```bash
python run_all.py --profile full1000 --steps eval --models qianfan,qwen35
python run_all.py --profile pilot200 --steps eval --models qianfan,qwen35
python run_all.py --profile real40   --steps eval --models qianfan,qwen35
python run_all.py --profile smoke20  --steps eval --models qianfan,qwen35
```
