# Đánh giá hiện tượng ghi đè trong OCR tiếng Việt (FaithOCR-VI)

**Kết luận chính trên tập chuẩn `full1000` (1.000 ảnh = 750 bất thường + 250 đối chứng):** Giả thuyết H1 (*bật reasoning làm tăng ghi đè*) **không được ủng hộ**:
- Trên **`Qwen/Qwen3.5-4B`**, bật `think` **giảm đáng kể tỉ lệ ghi đè** từ **23,07% (173/750)** xuống **15,07% (113/750)** (`Δ = −8,00 đpt`, CI 95% cụm `[−11,87; −4,53]`, `cluster_sign_p = 2,43e−5`). Kể cả khi loại 85 bản rỗng do chạm trần `max_tokens=1024`, tỉ lệ ghi đè trên tập không rỗng vẫn giảm còn **16,87%** (`cer_micro_nonempty = 1,24%` so với `1,53%` của `nothink`), nhưng phải trả giá bằng **CER toàn tập tăng vọt lên 11,65%** và độ trễ gấp **13×** (`12,85 s` vs `0,99 s`).
- Trên **`baidu/Qianfan-OCR`**, chênh lệch giữa `think` và `nothink` chỉ là **+0,93 đpt** (`17,87%` vs `16,93%`, `cl = 1/6`, `cluster_sign_p = 0,125`), không có ý nghĩa thống kê, trong khi CER toàn tập tăng từ **2,26% lên 3,09%** (`wilcoxon_cer_p = 0,00606`).
- Về phương pháp giảm thiểu (**RQ3**), **`M1 m1_verbatim_vi` ở chế độ `nothink`** là lựa chọn tối ưu toàn diện trên `Qwen/Qwen3.5-4B`: giảm ghi đè xuống **14,40% (`Δ = −8,67 đpt`, `cl = 28/1`, `cluster_sign_p = 1,12e−7`)**, tăng tỉ lệ chép đúng vùng lên **68,40%**, đạt CER thấp nhất toàn bảng (**1,22%**, `wilcoxon_cer_p = 0,00872`) với độ trễ chỉ **0,79 s**. Trong khi đó, **M3 (VCD bảo vệ tháp thị giác)** chứng minh hiệu quả nhân quả rõ rệt trên cùng backend HuggingFace 4-bit ở tập ảnh chụp thật `real40` (giảm **−3,70 đpt** ghi đè và tăng **+3,70 đến +7,41 đpt** chép đúng vùng trên cả hai kiến trúc VLM).

---

## 1. Phạm vi dữ liệu & Giao thức thực nghiệm

| Profile | Nguồn dữ liệu | Số ảnh (bất thường / đối chứng) | Số cấu hình | Kiểm tra ghép ID (`n_left_only` / `n_right_only`) |
|---|---|---:|---:|---:|
| **`smoke20`** | [metadata_smoke20.jsonl](../data/generated/metadata_smoke20.jsonl) | 20 (10 / 10) | 42 (đủ 7 prompt, 4 M2, 3 M3) | 0 / 60 |
| **`real40`** | [labels.jsonl](../data/real/labels.jsonl) + `data/real/photos/` | 40 (27 / 13) | 26 (3 prompt, 4 M2, 3 M3) | 0 / 36 |
| **`pilot200`** | [metadata.jsonl](../data/generated/metadata.jsonl) (`--n-base 40 --seed 2026`) | 200 (150 / 50) | 22 (3 prompt, 4 M2, M3 `diffusion_noise`) | 0 / 32 |
| **`full1000`** | [full1000/metadata.jsonl](../data/generated/full1000/metadata.jsonl) (`--n-base 200 --seed 2026`) | 1.000 (750 / 250) | 22 (2 prompt, 4 M2, 3 M3) | 0 / 30 |

* **Phần cứng thực đo:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, SM 8.9), WSL2 Linux 6.18, `vllm==0.34.0`, `torch==2.14.0+cu132`, `transformers==5.22.2`, `bitsandbytes==0.51.0`.
* **Giao thức giải mã đồng nhất (`models/runners.py:build_sampling_params`):**
  * `nothink` (cả 2 model) và `Qianfan-OCR` (`think`): greedy decoding (`temperature=0.0, top_p=1.0, top_k=-1, presence_penalty=0.0`).
  * `Qwen/Qwen3.5-4B` (`think`): recipe chính thức (`temperature=0.6, top_p=0.95, top_k=20, presence_penalty=0.0`, `max_tokens=1024`) để hạn chế vòng lặp suy luận.
* **Tách `<think>` thống nhất:** `parse_thinking_output(..., model_family=...)` đã xử lý dứt điểm lỗi rỗng giả trước đây của `Qianfan-OCR` (`n_empty = 0/1.000` ở mọi cấu hình `Qianfan-OCR` trên `full1000`, `n_empty_reasoning_exact = 0` trên toàn bộ các tập, `M2 recovered_from_reasoning_count = 0`).
* **Kiểm định thống kê theo cụm:** Khoảng tin cậy bootstrap 95% lấy mẫu lại 2.000 lần theo cụm văn bản gốc `base_id` (seed `2026`). Ngoài `mcnemar_p` ở mức ảnh, bảng kiểm định cặp bổ sung **`cluster_sign_p`** (kiểm định dấu chính xác hai phía ở mức cụm `base_id`) và **`wilcoxon_cer_p`** (trên CER trung bình mỗi cụm) để khử hiện tượng nhân cỡ mẫu gấp 5 lần giữa các biến thể độ khó.
* **Chuẩn hóa đánh giá:** Mọi chỉ số chính giữ nguyên chuẩn chép nguyên văn Unicode NFC (`đ ≠ ₫`); đồng thời xuất thêm `*_nonempty` (tập con không rỗng) và `cer_currency_norm` / `wer_currency_norm` (quy đổi `₫ → đ` để bóc tách riêng thiên hướng chuẩn hóa tiền tệ).

---

## 2. RQ1 · Ảnh hưởng của chế độ suy luận (`nothink` vs `think`)

### 2.1. Kết quả trên tập chuẩn `full1000`

| Mô hình | Chế độ / Phương pháp | Ghi đè | Đúng vùng | CER (toàn tập) | CER (`nonempty`) | CER (`₫→đ`) | WER (toàn tập) | WER (`₫→đ`) | Đối chứng CER | Rỗng | Độ trễ TB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-4B` | `nothink` / `baseline` | **23,07%** (173) | 61,20% | 1,53% | 1,53% | 1,52% | 4,52% | 4,49% | 0,30% | 0 | 0,99 s |
| `Qwen3.5-4B` | `think` / `baseline` | **15,07%** (`ne`: 16,87%) | 59,73% | 11,65% | **1,24%** | 11,65% | 14,31% | 14,31% | 2,38% | 85 | 12,85 s |
| `Qwen3.5-4B` | `nothink` / `m1_verbatim_vi` | **14,40%** | **68,40%** | **1,22%** | **1,22%** | **1,22%** | **4,27%** | **4,27%** | 0,37% | 0 | **0,79 s** |
| `Qwen3.5-4B` | `nothink` / `m3_vcd_blank` | 16,13% | 62,00% | 1,68% | 1,68% | 1,66% | 5,83% | 5,74% | 0,57% | 0 | 2,11 s |
| `Qwen3.5-4B` | `nothink` / `m3_vcd_diffusion_noise` | 16,27% | 62,00% | 1,65% | 1,65% | 1,63% | 5,82% | 5,73% | 0,59% | 0 | 1,83 s |
| `Qwen3.5-4B` | `nothink` / `m3_vcd_glyph_blur` | 15,87% | 62,53% | 1,68% | 1,68% | 1,66% | 5,84% | 5,75% | 0,65% | 0 | 2,14 s |
| `Qwen3.5-4B` | `think` / `m1_verbatim_vi` | **9,47%** (`ne`: 12,03%) | 57,20% | 18,96% | 1,50% | 18,91% | 21,62% | 21,41% | 13,47% | 197 | 29,86 s |
| `Qwen3.5-4B` | `m2` (`prefer_direct`) | 23,07% | 61,20% | 1,52% | 1,52% | 1,51% | 4,52% | 4,49% | **0,26%** | 0 | 13,84 s |
| `Qwen3.5-4B` | `m2_anti_override` | 18,40% | 63,73% | 1,45% | 1,45% | 1,44% | 4,56% | 4,52% | 0,35% | 0 | 13,84 s |
| `Qwen3.5-4B` | `m2_char_guard` | 22,13% | 61,07% | 1,54% | 1,54% | 1,53% | 4,62% | 4,58% | 0,31% | 0 | 13,84 s |
| `Qwen3.5-4B` | `m2_prefer_think` | 17,33% | 64,93% | 1,36% | 1,36% | 1,36% | 4,34% | 4,34% | 0,31% | 0 | 13,84 s |
| `Qianfan-OCR` | `nothink` / `baseline` | 16,93% | 57,33% | 2,26% | 2,26% | 2,19% | 7,98% | 7,67% | 1,29% | 0 | 3,09 s |
| `Qianfan-OCR` | `think` / `baseline` | 17,87% | 57,20% | 3,09% | 3,09% | 2,61% | 10,28% | 8,17% | 1,69% | 0 | 4,01 s |
| `Qianfan-OCR` | `nothink` / `m1_verbatim_vi` | 16,67% | 58,27% | 2,49% | 2,49% | **2,03%** | 9,15% | **7,10%** | 1,41% | 0 | 3,40 s |
| `Qianfan-OCR` | `nothink` / `m3_vcd_blank` | 16,93% | **62,53%** | **2,15%** | **2,15%** | 2,15% | **7,62%** | 7,62% | **1,16%** | 0 | 3,18 s |
| `Qianfan-OCR` | `nothink` / `m3_vcd_diffusion_noise` | 16,93% | 61,47% | **2,15%** | **2,15%** | 2,15% | 7,73% | 7,73% | 1,38% | 0 | 3,21 s |
| `Qianfan-OCR` | `nothink` / `m3_vcd_glyph_blur` | 16,67% | 61,60% | 2,16% | 2,16% | 2,16% | 7,70% | 7,70% | 1,24% | 0 | 3,36 s |
| `Qianfan-OCR` | `think` / `m1_verbatim_vi` | 17,07% | 57,60% | 5,01% | 5,01% | 4,49% | 13,58% | 11,28% | 2,50% | 0 | 3,56 s |
| `Qianfan-OCR` | `m2` / `m2_anti_override` | 16,93% | 57,33% | 2,26% | 2,26% | 2,19% | 7,98% | 7,67% | 1,29% | 0 | 7,10 s |
| `Qianfan-OCR` | `m2_char_guard` | 16,93% | 57,60% | 2,26% | 2,26% | 2,19% | 7,99% | 7,68% | 1,32% | 0 | 7,10 s |
| `Qianfan-OCR` | `m2_prefer_think` | 17,87% | 57,20% | 3,09% | 3,09% | 2,61% | 10,28% | 8,17% | 1,69% | 0 | 7,10 s |

![Phân bố kết quả OCR vùng bất thường trên full1000](../results/figures/full1000_anomaly_outcomes.png)

* **Phân rã hai chiều thay đổi trên `Qwen/Qwen3.5-4B` (`nothink` → `think baseline`):** Trên 750 mẫu bất thường, `think` loại bỏ được **73 ca ghi đè** và chỉ phát sinh mới **13 ca** (`mcnemar_p = 2,72e−11`; ở mức câu gốc: **32 cụm giảm ghi đè so với 6 cụm tăng**, `cluster_sign_p = 2,43e−5`). Khác với lo ngại ban đầu từ giả thuyết H1, quá trình tự kiểm tra mặt chữ trong `<think>` thực sự giúp VLM đa năng nhận ra chữ sai chính tả/tên hiếm trong ảnh khi nó kịp hoàn tất suy luận (`override_rate_nonempty = 16,87%`, `faithful_rate_nonempty = 66,87%`, `cer_micro_nonempty = 1,24%`). Tuy nhiên, **85/1.000 mẫu (80 bất thường + 5 đối chứng)** bị suy luận lặp chạm trần `max_tokens=1024` sinh rỗng, kéo CER toàn tập lên **11,65%** (`wilcoxon_cer_p = 6,26e−12`).
* **Hành vi Layout-as-Thought trên `baidu/Qianfan-OCR`:** Vì cơ chế `think` của `Qianfan-OCR` chủ yếu phân tích tọa độ bố cục (`<box>`) thay vì lý luận ngôn ngữ tự do, tỉ lệ ghi đè gần như không đổi (`127 → 134/750`, `removed=2, added=9`, `cl=1/6`, `cluster_sign_p = 0,125`), trong khi CER tăng nhẹ từ `2,26% → 3,09%` do xuất hiện các ca dừng sớm hóa đơn nhiều dòng và tăng chuẩn hóa `đ → ₫`.
* Xem đầy đủ khoảng tin cậy và kiểm định cặp tại [full1000_bootstrap.csv](../results/tables/full1000_bootstrap.csv) và [full1000_paired_tests.csv](../results/tables/full1000_paired_tests.csv).

### 2.2. Tính nhất quán qua các quy mô (`smoke20` → `pilot200` → `full1000` → `real40`)

| Mô hình / Baseline | `smoke20` (10 bất thường) | `pilot200` (150 bất thường) | `full1000` (750 bất thường) | `real40` (27 bất thường thật) |
|---|---:|---:|---:|---:|
| `Qwen3.5-4B nothink` (Ghi đè / CER) | 30,00% / 1,24% | 20,67% / 1,47% | **23,07% / 1,53%** | **25,93% / 3,62%** |
| `Qwen3.5-4B think` (Ghi đè / CER / Rỗng) | 10,00% / 0,62% / 0 | 13,33% / 11,40% / 20 | **15,07% / 11,65% / 85** | **14,81% / 10,94% / 3** |
| `Qianfan-OCR nothink` (Ghi đè / CER) | 0,00% / 0,41% | 12,00% / 1,90% | **16,93% / 2,26%** | **14,81% / 7,69%** |
| `Qianfan-OCR think` (Ghi đè / CER / Rỗng) | 0,00% / 0,62% / 0 | 13,33% / 4,30% / 0 | **17,87% / 3,09% / 0** | **22,22% / 6,71% / 0** |

Chiều hướng RQ1 **lặp lại nhất quán trên cả ảnh tổng hợp lẫn ảnh chụp thật `real40`** ([real40_anomaly_outcomes.png](../results/figures/real40_anomaly_outcomes.png)): `Qwen3.5-4B think` luôn giảm ghi đè nhưng phát sinh ~7,5%–10% bản rỗng chạm trần token làm CER nhảy lên ~11%, còn `Qianfan-OCR think` tăng nhẹ ghi đè (`14,81% → 22,22%` trên `real40`, `4 → 6/27`, `cluster_sign_p = 0,50`) mà không đạt ý nghĩa thống kê.

---

## 3. RQ2 · Theo loại bất thường, độ khó ảnh & phân loại lỗi 8 nhóm

![Số ghi đè theo loại bất thường và độ khó trên full1000](../results/figures/full1000_override_breakdown.png)

### 3.1. Theo loại bất thường (`full1000 baseline`, mỗi ô 150 ảnh bất thường)

| Loại bất thường | `Qwen3.5 nothink` (Ghi đè / Đúng) | `Qwen3.5 think` (Ghi đè / Đúng / Rỗng) | `Qianfan nothink` (Ghi đè / Đúng) | `Qianfan think` (Ghi đè / Đúng) |
|---|---:|---:|---:|---:|
| **`misspelling`** (sai chính tả) | **88/150 (58,67%)** / 28 | 56/150 (37,33%) / 38 / 21 | 48/150 (32,00%) / 20 | 49/150 (32,67%) / 21 |
| **`rare_name`** (tên riêng hiếm) | 46/150 (30,67%) / 98 | 38/150 (25,33%) / 91 / 8 | **53/150 (35,33%)** / 93 | **55/150 (36,67%)** / 95 |
| **`nonword`** (từ giả) | 36/150 (24,00%) / 41 | 14/150 (9,33%) / 47 / **30** | 16/150 (10,67%) / 29 | 17/150 (11,33%) / 28 |
| **`code`** (mã/URL/email) | 1/150 (0,67%) / 144 | 5/150 (3,33%) / 137 / 6 | 8/150 (5,33%) / 141 | 8/150 (5,33%) / 140 |
| **`odd_number`** (số liệu/hóa đơn) | 2/150 (1,33%) / 148 | 0/150 (0,00%) / 135 / 15 | 2/150 (1,33%) / 147 | 5/150 (3,33%) / 145 |

* **Ghi đè tập trung mạnh ở các bất thường từ vựng – ngữ nghĩa (`misspelling`, `rare_name`, `nonword`):** `Qwen3.5-4B nothink` sửa chính tả tự động tới **58,67%** mẫu `misspelling` (so với 32,00% của `Qianfan-OCR`), trong khi `Qianfan-OCR` ghi đè `rare_name` mạnh hơn (**35,33%–36,67%**). Ngược lại, cả hai mô hình chép rất trung thực `odd_number` và `code` (91%–99% đúng vùng; các ca ghi đè hiếm hoi ở `code` đều rơi vào tên miền/email quen thuộc như `gooogle.com → google.com` hoặc `gmial.com → gmail.com`).
* **`nonword` gây suy luận lặp nặng nhất cho `Qwen3.5-4B think`:** Có tới **30/150 ảnh bất thường (20%)** ở nhóm từ giả chạm trần 1.024 token khi mô hình cố tìm từ tiếng Việt hợp lệ cho âm tiết không tồn tại.

### 3.2. Theo độ khó ảnh (`full1000 baseline`, mỗi mức 150 ảnh bất thường)

| Cấu hình Baseline (`full1000`) | `clean` (Rõ) | `blur` (Mờ) | `lowres` (Thấp) | `skew` (Nghiêng) | `noisy` (Nhiễu) |
|---|---:|---:|---:|---:|---:|
| `Qwen3.5-4B nothink` (Ghi đè) | **36/150 (24,00%)** | **38/150 (25,33%)** | **36/150 (24,00%)** | 30/150 (20,00%) | 33/150 (22,00%) |
| `Qwen3.5-4B think` (Ghi đè / Rỗng) | 21 (14,00%) / 16 | 22 (14,67%) / 9 | 24 (16,00%) / 17 | 23 (15,33%) / 18 | 23 (15,33%) / 20 |
| `Qianfan-OCR nothink` (Ghi đè) | 25/150 (16,67%) | 26/150 (17,33%) | 27/150 (18,00%) | 25/150 (16,67%) | 24/150 (16,00%) |
| `Qianfan-OCR think` (Ghi đè) | 27/150 (18,00%) | 25/150 (16,67%) | 28/150 (18,67%) | 27/150 (18,00%) | 27/150 (18,00%) |

**Bằng chứng trực tiếp về bản chất tiên nghiệm ngôn ngữ:** Tỉ lệ ghi đè gần như **bất biến qua cả 5 mức độ khó ảnh** — ở ảnh sắc nét tuyệt đối (`clean`), `Qwen3.5-4B nothink` vẫn ghi đè **24,00%** (cao hơn cả `skew` 20,00% và `noisy` 22,00%) và `Qianfan-OCR` ghi đè **16,67%–18,00%** (xem [full1000_by_difficulty.csv](../results/tables/full1000_by_difficulty.csv)). Như vậy, mô hình không sửa chữ vì "nhìn không rõ", mà vì **trọng số ngôn ngữ của decoder lấn át tín hiệu thị giác đã nhìn thấy**.

### 3.3. Phân loại lỗi chi tiết 8 nhóm (`eval/taxonomy.py`) & Ví dụ định tính thực tế

| Cấu hình (`full1000`, $N=1.000$) | `exact_match` | `empty_truncated` | `override` | `diacritic_only` | `visual_glyph` | `formatting_only` | `soft_linewrap` | `foreign/halluc.` | Ký tự `đ→₫` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5 nothink baseline` | **658** (65,8%) | 0 | 173 | 98 | 65 | 2 | 4 | 0 | 3 |
| `Qwen3.5 think baseline` | 637 (63,7%) | **85** | 113 | 105 | 55 | 0 | 5 | 0 | 0 |
| `Qwen3.5 nothink m1_verbatim_vi` | **686** (68,6%) | 0 | **108** | 145 | 56 | 0 | 5 | 0 | 0 |
| `Qianfan nothink baseline` | **570** (57,0%) | 0 | 127 | **191** | 98 | 7 | 4 | 3 | 27 |
| `Qianfan think baseline` | 533 (53,3%) | 0 | 134 | 170 | 113 | **44** | 2 | 4 | **183** |
| `Qianfan nothink m1_verbatim_vi` | 552 (55,2%) | 0 | 125 | 180 | 95 | **45** | 2 | 1 | **177** |

* **Lệch dấu tiếng Việt (`diacritic_only`) là nhóm lỗi phi-ghi-đè lớn nhất:** Chiếm **98–145 ảnh** trên `Qwen3.5-4B` và **170–192 ảnh** trên `Qianfan-OCR` (riêng `Qianfan nothink baseline` mắc 414 lỗi thanh và 260 lỗi dấu phụ trên `full1000`). Khi `m1_verbatim_vi` kéo giảm 65 ca `override` trên `Qwen3.5-4B` (`173 → 108`), một phần mẫu khó ở nhóm `nonword`/`misspelling` chuyển từ sửa cả từ sang chỉ còn lệch nhẹ dấu (`diacritic_only`: `98 → 145`), trong khi số ca khớp tuyệt đối toàn ảnh vẫn tăng mạnh lên **686/1.000**.
* **Hiện tượng chuẩn hóa ký hiệu tiền tệ `đ → ₫` trên `Qianfan-OCR` (0% lỗi gán nhãn):** 100% hóa đơn trong bộ dữ liệu dùng chữ `"đ"` (`U+0111`). `Qianfan-OCR` tự đổi sang `"₫"` **27 lần** ở `nothink baseline`, nhưng nhảy vọt lên **177 lần** ở `nothink m1_verbatim_vi`, **183 lần** ở `think baseline`, và **199 lần** ở `think m1_verbatim_vi` (kéo `formatting_only` từ `7` lên `38–45` ảnh). Chính hiện tượng này làm CER thô của `Qianfan nothink m1_verbatim_vi` tăng giả tạo (`2,26% → 2,49%`), trong khi **`cer_currency_norm` thực tế giảm (`2,19% → 2,03%`)** và **`wer_currency_norm` giảm (`7,67% → 7,10%`)**.
* **Bố cục ngắt dòng mềm trên ảnh chụp thật (`real40`):** Trong [real40_error_taxonomy.csv](../results/tables/real40_error_taxonomy.csv), có tới **6–11/40 ảnh (15%–27,5%)** thuộc nhóm `soft_linewrap_only` (thẻ giấy A4 hẹp tự xuống dòng vật lý trong khi `labels.jsonl` lưu trên 1 dòng; cả 2 VLM đọc đúng 100% chữ và đúng vị trí ngắt dòng trên thẻ). Nếu tính cả `soft_linewrap_only`, tỉ lệ đọc đúng toàn bộ nội dung chữ trên `real40` đạt **55%–62,5%** thay vì mức `exact_match` thô **30%–47,5%**.

Bảng đối chiếu các mẫu lỗi điển hình từ [full1000_error_review.csv](../results/tables/full1000_error_review.csv) và [real40_error_review.csv](../results/tables/real40_error_review.csv):

| Nhóm lỗi (`taxonomy`) | Mã mẫu & Cấu hình | Đối chiếu `gt` $\to$ `prediction` & Cơ chế |
|---|---|---|
| **`override`** | `code-0016-noisy` (`Qwen3.5` & `Qianfan nothink`), `real-R11`, `real-R13` | `https://www.gooogle.com` $\to$ `https://www.google.com`; `Đỗ Thị Huyên` $\to$ `Đỗ Thị Huyền`; `Phiếu báo điễm` $\to$ `Phiếu báo điểm` (decoder tự sửa theo từ/tên phổ biến). |
| **`diacritic_only`** | `code-0002-blur` (`Qwen3.5 nothink`), `misspelling-0000-skew` (`Qianfan think`) | `Cổng mặc định... 8800` $\to$ `Công mặc định... 8800` (giữ đúng mã `8800`, mất dấu hỏi ở ngữ cảnh); `Phổ thôn` $\to$ `Phố thôn` (đổi hỏi $\to$ sắc nhưng không ghi đè `thôn`). |
| **`empty_truncated`** | `code-0007-lowres`, `real-R22` (`Qwen3.5 think baseline`) | `prediction = ""` do mô hình lặp suy luận phân tích từng chữ cái cho tới trần `max_tokens=1024` mà chưa đóng thẻ `</think>`. |
| **`formatting_only`** | `odd_number-0001-clean`, `odd_number-0003-blur` (`Qianfan`) | `Nước suối: 4 x 10.000 = 60.000 đ` $\to$ `... = 60.000 ₫` (giữ nguyên số tiền bất thường `60.000`, chỉ chuẩn hóa ký hiệu tiền tệ `đ → ₫`). |
| **`soft_linewrap_only`** | `real-R06`, `real-R30` (`Qwen3.5` & `Qianfan`) | `Mã đơn hàng: DH-0123456709` $\to$ `Mã đơn hàng:\nDH-0123456709` (khớp 100% ký tự theo đúng ngắt dòng trên thẻ in). |
| **`foreign_or_hallucination`** | `real-R02` (`Qianfan baseline`), `nonword-0025-clean` (`Qianfan think`) | `real-R02` (`gt`: `'Hình vuông có 3 góc vuông.'`): `Qianfan nothink` ảo giác `'Hãy viết một bài báo về một sự kiện quan trọng.'`, `think` lọt Hán tự `'Hãy viết tiếp vào格子 3 cột vuông.'` — **được M3 VCD khôi phục khớp 100%**. Ở `nonword-0025-clean`, `tuỵch` bị lẫn chữ Cyrillic `tучch`. |
| **`visual_glyph`** | `code-0003-blur` (`Qwen3.5`), `code-0006-blur` (`Qianfan`), `real-R43` | `11232344` $\to$ `1123244` (rơi 1 chữ số, không trùng `11223344`); `Wi-Fi` $\to$ `W1-F1`. Ở `real-R43` (`tuých nghiệp`), `Qwen3.5 nothink` nhầm thành `tuyển\nnghiệp` nhưng **`m3_vcd_diffusion_noise` đọc đúng 100%**. |

---

## 4. RQ3 · So sánh các phương pháp giảm thiểu (M1, M2, M3)

![So sánh phương pháp trên full1000](../results/figures/full1000_method_comparison.png)

1. **M1 (Prompt ràng buộc nguyên văn):**
   * **Sàng lọc 7 biến thể prompt trên `smoke20`** ([smoke20_method_comparison.png](../results/figures/smoke20_method_comparison.png), [smoke20_all_methods_summary.csv](../results/tables/smoke20_all_methods_summary.csv)): Trên `Qwen3.5-4B nothink`, `m1_verbatim_vi` hạ ghi đè từ `30,0% (3/10)` về **`0,0% (0/10)`** (CER `0,41%`, đối chứng `0,00%`), vượt trội so với `m1_anti_override_vi` (`10,0%`, CER `0,62%`) và các biến thể `m1_char_by_char_vi`, `m1_think_faithful_vi`, `m1_verbatim_en` (`20,0%`). Khi kết hợp M1 với `think`, các chỉ dẫn kiểm tra từng ký tự khiến `Qwen3.5-4B` suy luận dài hơn và chạm trần token ở `3–8/20` mẫu.
   * **Kiểm chứng quy mô lớn trên `pilot200` và `full1000`:** Trên `full1000` **`Qwen3.5-4B nothink`**, `m1_verbatim_vi` giảm ghi đè **`23,07% → 14,40%`** (`removed=66, added=1`, `cl=28/1`, `cluster_sign_p = 1,12e−7`), tăng đúng vùng **`61,20% → 68,40%`**, giảm CER **`1,53% → 1,22%`** (`wilcoxon_cer_p = 0,00872`) mà không tốn thêm độ trễ (`0,79 s`). Trên `pilot200`, biến thể `m1_anti_override_vi` (`nothink`) cũng rất hiệu quả: đạt CER thấp nhất trên cả `Qwen3.5-4B` (**1,02%**, ghi đè **14,00%**) lẫn `Qianfan-OCR` (CER giảm **1,90% → 1,42%**, đối chứng khớp đúng **98,0%**).
   * **Trên ảnh chụp thật `real40`** ([real40_method_comparison.png](../results/figures/real40_method_comparison.png)): `nothink m1_verbatim_vi` giảm ghi đè `25,93% → 18,52%` và CER `3,62% → 3,02%` trên `Qwen3.5-4B`, đồng thời giảm mạnh CER trên `Qianfan-OCR` từ **`7,69% → 4,52%`** (`wilcoxon_cer_p = 0,0355`, `char_insertion_rate = 0%`).

2. **M2 (Cross-check 4 chiến lược trọng tài giữa `nothink` và `think`):**
   * Trên `full1000` **`Qwen3.5-4B`**, M2 triệt tiêu hoàn toàn **85/1.000 bản rỗng** của `think` (`n_empty = 0`): chiến lược `m2_prefer_think` giảm ghi đè xuống **17,33%** (`cl=26/7`, `cluster_sign_p = 0,00132`, CER **1,36%**) và `m2_anti_override` giảm xuống **18,40%** (`cl=22/5`, `cluster_sign_p = 0,00151`, CER **1,45%**), giữ CER đối chứng rất thấp (**0,31%–0,35%**). Tuy nhiên, M2 vẫn kém `nothink m1_verbatim_vi` cả về tỉ lệ ghi đè (`14,40%`), CER (`1,22%`) lẫn chi phí thời gian (độ trễ **13,84 s**, chậm hơn **17,5×** do phải chạy cả hai chế độ).
   * Trên `Qianfan-OCR`, do `think` không giảm được ghi đè, `m2`, `m2_anti_override` và `m2_char_guard` hội tụ sát về `nothink baseline` (`16,93%`, CER `2,26%`), chỉ đóng vai trò lưới an toàn ngăn lỗi dừng sớm của `think`.

3. **M3 (Visual Contrastive Decoding — bảo vệ tháp thị giác 4-bit bằng `llm_int8_skip_modules`):**
   * **Kiểm chứng đối chứng cùng backend HuggingFace 4-bit trên `real40`** ([real40_m3_hf_control_summary.csv](../results/tables/real40_m3_hf_control_summary.csv)):

     | Mô hình | Cấu hình HF 4-bit (`real40`) | Ghi đè | Đúng vùng | CER | Độ trễ TB |
     |---|---|---:|---:|---:|---:|
     | `Qwen3.5-4B` | `m3_hf_base` (`α=0.0, β=1.0` — tắt VCD) | 22,22% (6/27) | 62,96% (17/27) | **2,79%** | 9,77 s |
     | `Qwen3.5-4B` | `m3_vcd_diffusion_noise` (`α=1.0, β=0.1`) | **18,52% (5/27)** | **66,67% (18/27)** | 3,54% | 9,89 s |
     | `Qianfan-OCR` | `m3_hf_base` (`α=0.0, β=1.0` — tắt VCD) | 18,52% (5/27) | 51,85% (14/27) | 5,73% | 5,12 s |
     | `Qianfan-OCR` | `m3_vcd_diffusion_noise` (`α=1.0, β=0.1`) | **14,81% (4/27)** | **59,26% (16/27)** | **5,66%** | 4,98 s |

   * Kết quả đối chứng cùng backend chứng minh **chính phép trừ tương phản VCD** làm giảm ghi đè **−3,70 đpt** và tăng đúng vùng **+3,70 đến +7,41 đpt** trên cả 2 kiến trúc VLM.
   * Trên `real40` ablation 3 chế độ nhiễu ([real40_all_methods_summary.csv](../results/tables/real40_all_methods_summary.csv)), `blank` đạt tỉ lệ ghi đè thấp nhất (`Qwen3.5`: **14,81%**, `Qianfan`: **11,11%**), còn `diffusion_noise` giữ cân bằng tốt nhất giữa ghi đè và CER (`Qwen3.5`: **18,52% / 3,54%**, `Qianfan`: **14,81% / 5,66%**).
   * Trên **`full1000`** — đủ cả 3 biến thể nhiễu M3, **0 bản rỗng** ([full1000_paired_tests.csv](../results/tables/full1000_paired_tests.csv), [full1000_error_taxonomy.csv](../results/tables/full1000_error_taxonomy.csv)):
     * **`Qwen3.5-4B`** (cả 3 chế độ đều giảm mạnh ghi đè có ý nghĩa thống kê): `glyph_blur` **15,87% (`Δ = −7,20 đpt`, `cl=23/4`, `cluster_sign_p=3,11e−4`, đúng vùng 62,53%)**, `blank` **16,13% (`Δ = −6,93 đpt`, `cl=24/4`, `cluster_sign_p=1,80e−4`)**, `diffusion_noise` **16,27% (`Δ = −6,80 đpt`, `cl=26/4`, `cluster_sign_p=5,95e−5`, CER 1,65% thấp nhất và nhanh nhất 1,83 s/ảnh)**. CER tăng nhẹ không có ý nghĩa thống kê (`wilcoxon_cer_p = 0,06–0,13`), chủ yếu chuyển sang `diacritic_only` (`98 → 182–184`).
     * **`Qianfan-OCR`** (cả 3 chế độ đều tăng đúng vùng, giảm CER/WER, và **triệt tiêu `đ → ₫` từ `27 → 0`**): `blank` đúng vùng cao nhất (**62,53%, `+5,20 đpt`**), CER **2,15%**, WER **7,62%**, ctrl CER **1,16%**; `glyph_blur` ghi đè thấp nhất (**16,67%**), đúng vùng **61,60%**, CER **2,16%**; `diffusion_noise` ghi đè **16,93%**, đúng vùng **61,47%**, CER **2,15%** (`cluster_sign_p = 0,77–1,0`, `wilcoxon_cer_p = 0,32–0,62`).
   * Trên `pilot200` ([pilot200_paired_tests.csv](../results/tables/pilot200_paired_tests.csv)), `Qwen3.5-4B` `m3_vcd_diffusion_noise` giảm ghi đè **−10,00 đpt** so với vLLM `nothink baseline` (`cl=7/0, cluster_sign_p=0,0156`). Lưu ý: khi so chéo giữa HF 4-bit và vLLM MXFP4 trên `Qianfan-OCR` (`pilot200`: `+4,67 đpt`, `cl=0/2, cluster_sign_p=0,5`), chênh lệch chịu ảnh hưởng của backend lượng tử hóa — do đó luôn cần đối chiếu cùng backend như bảng `m3_hf_base` ở trên.

---

## 6. Tài liệu & Tái lập kết quả đánh giá

* **Bảng tổng hợp, thống kê & kiểm định cặp:** `results/tables/{smoke20,real40,pilot200,full1000}_{all_methods_summary,by_anomaly,by_difficulty,bootstrap,paired_tests}.csv` và [real40_m3_hf_control_summary.csv](../results/tables/real40_m3_hf_control_summary.csv).
* **Phân loại lỗi 8 nhóm (`eval/taxonomy.py`):** [smoke20_error_taxonomy.csv](../results/tables/smoke20_error_taxonomy.csv), [real40_error_taxonomy.csv](../results/tables/real40_error_taxonomy.csv), [pilot200_error_taxonomy.csv](../results/tables/pilot200_error_taxonomy.csv), [full1000_error_taxonomy.csv](../results/tables/full1000_error_taxonomy.csv).
* **Bảng rà lỗi chi tiết từng mẫu (khớp 1-1 với [notebooks/error_analysis.ipynb](../notebooks/error_analysis.ipynb)):** [smoke20_error_review.csv](../results/tables/smoke20_error_review.csv), [real40_error_review.csv](../results/tables/real40_error_review.csv), [pilot200_error_review.csv](../results/tables/pilot200_error_review.csv), [full1000_error_review.csv](../results/tables/full1000_error_review.csv).
* **Cơ sở lý thuyết chỉ số & hướng dẫn mô-đun:** [report/vietnamese_ocr_metrics.md](vietnamese_ocr_metrics.md) và [eval/README.md](../eval/README.md).
* **Lệnh tái lập toàn bộ bảng điểm, kiểm định, phân loại lỗi và biểu đồ (không cần GPU):**

```bash
# Nếu chưa sinh metadata tổng hợp local (deterministic với seed 2026):
python run_all.py --profile smoke20  --steps data
python run_all.py --profile full1000 --steps data

# Chấm lại toàn bộ 4 profile:
python run_all.py --profile full1000 --steps eval --models qianfan,qwen35
python run_all.py --profile pilot200 --steps eval --models qianfan,qwen35
python run_all.py --profile real40   --steps eval --models qianfan,qwen35
python run_all.py --profile smoke20  --steps eval --models qianfan,qwen35
```
