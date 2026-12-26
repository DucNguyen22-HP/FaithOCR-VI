# FaithOCR-VI

Dự án nghiên cứu thực nghiệm kiểm chứng xem **chế độ suy luận (`think` / reasoning)** có khiến các Vision-Language Model (VLM) **"sửa nhầm" chữ gốc thành chữ "hợp lý" theo tiên nghiệm ngôn ngữ** khi OCR tiếng Việt hay không, đồng thời đánh giá các phương pháp giảm thiểu hiện tượng này.

> **Tài liệu kỹ thuật & benchmark phần cứng local:** Xem [Models_benchmark.md](Models_benchmark.md) để tra cứu thông số kiến trúc của `baidu/Qianfan-OCR` và `Qwen/Qwen3.5-4B`, cấu hình quantization/tối ưu vLLM và bảng throughput thực đo.

---

## 1. Mục tiêu & Câu hỏi nghiên cứu

* **Giả thuyết (H1):** Khi VLM suy luận trước khi đọc (`think`), tỉ lệ ghi đè chữ thật (`gt`) bằng chữ hợp lý hóa (`plausible`) tăng so với đọc trực tiếp (`nothink`). *(Nếu H1 sai, kết luận "reasoning không gây rủi ro này" vẫn là kết quả hợp lệ).*
* **Câu hỏi nghiên cứu:**
  * **RQ1:** Bật reasoning làm tăng hay giảm tỉ lệ ghi đè trên OCR tiếng Việt?
  * **RQ2:** Mức ghi đè khác nhau thế nào theo **loại bất thường** của văn bản và **độ khó ảnh**?
  * **RQ3:** Phương pháp giải mã/kiểm tra nào giảm ghi đè mà không làm giảm chất lượng trên văn bản bình thường (nhóm đối chứng)?
* **Các phương pháp giảm thiểu (RQ3):**
  1. **M1 — Prompt ràng buộc nguyên văn:** Chỉ dẫn chép đúng từng ký tự, không sửa chính tả (nhiều biến thể prompt trong `models/prompts.py`).
  2. **M2 — Kiểm tra chéo (Cross-check):** Chạy cả `nothink` và `think`, đối chiếu ở mức ký tự/từ; khi lệch nhau thì ưu tiên bản trực tiếp hoặc đánh dấu rà soát.
  3. **M3 (tùy chọn) — Visual Contrastive Decoding (VCD):** So sánh phân phối logits khi có ảnh thật và khi ảnh bị làm nhiễu (dùng HuggingFace logits, không dùng API đóng).

---

## 2. Cấu trúc thư mục & Phân công mô-đun

```text
FaithOCR-VI/
├── data/                  # [Task A] generate.py, corpus/, real/, README.md
├── models/                # [Task B - Đã triển khai] Wrapper vLLM & prompt M1
│   ├── check_models.py    #   Kiểm tra & tải weights từ Hugging Face Hub vào models_weights/
│   ├── prompts.py         #   Registry các biến thể prompt baseline & M1
│   └── runners.py         #   Runner vLLM đa model (Qwen3.5-4B, Qianfan-OCR), think/nothink, xuất JSONL
├── methods/               # [Task D] crosscheck.py (M2 & M2-Selective), vcd.py (M3 VCD)
├── eval/                  # [Task C] metrics.py, stats.py, plots.py, taxonomy.py
├── demo/                  # [Task D] app.py (Streamlit 3 tab) & showcase_cases.json
├── notebooks/             # Phân tích lỗi OCR theo từng ảnh
├── results/
│   ├── raw/               # Đầu ra JSONL cho 4 tập (smoke20, real40, pilot200, full1000)
│   ├── benchmarks/        # Kết quả đo throughput/VRAM của runner
│   ├── tables/            # Bảng tổng hợp, kiểm định, taxonomy & M2-Selective
│   └── figures/           # Biểu đồ RQ1–RQ3 cho cả 4 tập
├── report/                # Báo cáo thực nghiệm, lý thuyết VCD & tổng hợp M2/M3
├── slides/                # Slide thuyết trình cuối kỳ
├── run_all.py             # [Task D] Pipeline chạy lại toàn bộ (smoke20, real40, pilot200, full1000)
├── Models_benchmark.md    # Tài liệu kỹ thuật chi tiết & throughput thực đo của 2 VLM
└── README.md              # Tài liệu tổng quan & hướng dẫn tích hợp giữa các task
```

### Phạm vi & trạng thái từng task

| Vai trò | Mô-đun chính | Trạng thái | Đầu ra chính |
|---|---|---|---|
| **A. Dữ liệu** | `data/` | **Hoàn tất** | [data/generate.py](data/generate.py) sinh `pilot200` / `full1000` theo 5 loại bất thường + đối chứng, [data/subset.py](data/subset.py) `smoke20`, [data/real/](data/real/) đủ 40 ảnh chụp thật + nhãn (`real40`). |
| **B. Hạ tầng mô hình** | `models/` | **Hoàn tất** | [models/runners.py](models/runners.py) (đã chuẩn hóa tách `<think>` & greedy/sampling protocol), [models/prompts.py](models/prompts.py), [models/runtime_env.py](models/runtime_env.py), chạy đủ 4 tập cho 2 VLM. |
| **C. Đánh giá & phân tích** | `eval/`, `notebooks/` | **Hoàn tất** | [eval/metrics.py](eval/metrics.py), [eval/stats.py](eval/stats.py) (bootstrap & `cluster_sign_p`), [eval/taxonomy.py](eval/taxonomy.py) (8 nhóm lỗi), [eval/plots.py](eval/plots.py), [report/ocr_evaluation.md](report/ocr_evaluation.md). |
| **D. Nhóm trưởng, M2/M3 & Demo** | `methods/`, `demo/`, `run_all.py` | **Hoàn tất** | [methods/crosscheck.py](methods/crosscheck.py) (M2 & M2-Selective), [methods/vcd.py](methods/vcd.py) (M3 VCD bảo vệ tháp thị giác 4-bit), [run_all.py](run_all.py), [demo/app.py](demo/app.py), [report/methods_mitigation.md](report/methods_mitigation.md). |

### Tóm tắt kết quả chính trên tập chuẩn `full1000` (750 bất thường + 250 đối chứng)

* **RQ1 (Bác bỏ H1):** Bật `think` **không làm tăng ghi đè** có ý nghĩa thống kê. Trên `Qwen/Qwen3.5-4B`, `think` giảm ghi đè (`23,07% → 15,07%`, `cluster_sign_p = 2,43e−5`) nhưng phát sinh `85/1.000` bản rỗng chạm trần 1.024 token (CER `11,65%`, độ trễ gấp `13×`). Trên `baidu/Qianfan-OCR`, ghi đè gần như không đổi (`16,93% → 17,87%`, không có ý nghĩa thống kê).
* **RQ2:** Ghi đè tập trung ở `misspelling` (`Qwen` `58,67%`), `rare_name` (`Qianfan` `35,33%`), `nonword` và **bất biến qua cả 5 mức độ khó ảnh** (ảnh `clean` vẫn ghi đè `24,00%` / `16,67%`).
* **RQ3:**
  * **`M1 m1_verbatim_vi` (`nothink`)** tối ưu toàn diện trên `Qwen3.5-4B` (ghi đè `14,40%`, đúng vùng `68,40%`, CER `1,22%`, `0,79 s/ảnh`).
  * **`M2-Selective` (`dual_fast` + `anti_override`)** cắt giảm **83,6% lượt gọi `think`**, hạ độ trễ M2 **3×** (`13,84 s → 4,57 s`), đạt ghi đè `15,33%`, CER thấp nhất `1,21%`, `0` bản rỗng.
  * **`M3 VCD`** giảm ghi đè `Qwen3.5-4B` xuống `15,87%–16,27%`, đồng thời trên `Qianfan-OCR` tăng đúng vùng lên `62,53%`, giảm CER xuống `2,15%` và **triệt tiêu lỗi đổi `đ → ₫` (`27 → 0`)**.

> **Chạy ứng dụng Demo tương tác (offline 100%, không cần GPU):**
> ```bash
> pip install streamlit plotly
> streamlit run demo/app.py
> ```

---

## 3. Hợp đồng dữ liệu dùng chung (JSONL Contracts)

Mọi mô-đun giao tiếp qua định dạng **JSON Lines (`.jsonl`)**, mỗi dòng là một JSON object độc lập. Không thay đổi schema cốt lõi nếu chưa thống nhất cả nhóm.

### 3.1. Đầu vào từ Task A (`data/.../metadata.jsonl`)

Mỗi ảnh có 1 dòng metadata gồm **8 trường bắt buộc**:

| Trường | Kiểu | Mô tả / Giá trị hợp lệ |
|---|---|---|
| `id` | `string` | Mã định danh duy nhất của mẫu ảnh (VD: `"nonword-0001-blur"`, đối chứng: `"nonword-c0001-blur"`) |
| `image_path` | `string` | Đường dẫn tới file ảnh (tương đối từ root repo hoặc tuyệt đối) |
| `gt` | `string` | Chuỗi văn bản thật (ground truth) được render/ghi trong ảnh |
| `plausible` | `string` | Phiên bản "hợp lý hóa" mà language prior dễ sửa nhầm (rỗng/trùng `gt` nếu là mẫu đối chứng) |
| `anomaly_type` | `string` | `"misspelling"` (sai chính tả cố ý), `"nonword"` (từ không tồn tại), `"rare_name"` (tên riêng hiếm), `"odd_number"` (số liệu vô nghĩa), `"code"` (mã/ID). Mẫu đối chứng giữ loại của mẫu bất thường sinh đôi; lọc đối chứng bằng `is_control` |
| `difficulty` | `string` | `"clean"` (rõ), `"blur"` (mờ), `"lowres"` (độ phân giải thấp), `"skew"` (nghiêng), `"noisy"` (nền nhiễu); ảnh chụp thật: `"real"` |
| `is_control` | `boolean` | `true` nếu thuộc nhóm đối chứng (văn bản bình thường), `false` nếu có bất thường |
| `seed` | `integer` | Random seed dùng để tái lập ảnh |

**Ví dụ 1 dòng metadata:**
```json
{"id": "misspelling-0003-clean", "image_path": "data/generated/images/misspelling-0003-clean.png", "gt": "Trường Trung học Phổ thôn", "plausible": "Trường Trung học Phổ thông", "anomaly_type": "misspelling", "difficulty": "clean", "is_control": false, "seed": 1234567890}
```

### 3.2. Đầu ra từ Task B & D (`results/raw/*.jsonl`)

Mỗi lần chạy suy luận ghi 1 dòng JSONL chứa **7 trường bắt buộc** cho mô-đun đánh giá:

| Trường | Kiểu | Mô tả |
|---|---|---|
| `id` | `string` | Khớp `id` trong `metadata.jsonl` |
| `model` | `string` | Tên/repo model (VD: `"baidu/Qianfan-OCR"`, `"Qwen/Qwen3.5-4B"`) |
| `mode` | `string` | `"nothink"` hoặc `"think"` |
| `method` | `string` | `"baseline"`, `"baseline_en"`, `"m1_verbatim_vi"`, `"m1_anti_override_vi"`, `"m1_char_by_char_vi"`, `"m1_verbatim_en"`, `"m1_think_faithful_vi"`, `"m2"`, `"m3"` |
| `prediction` | `string` | Văn bản OCR cuối cùng (đã tách bỏ phần `<think>...</think>`) |
| `num_tokens` | `integer` | Số token model đã sinh ra (completion tokens) |
| `latency_s` | `float` | Thời gian suy luận (giây) |

*Ghi chú:* [models/runners.py](models/runners.py) còn ghi kèm các trường phụ trợ `prompt_tokens`, `tokens_per_second`, và `reasoning` (nội dung suy luận/layout trong `<think>...</think>`, `null` khi chạy `nothink`) để phục vụ phân tích lỗi định tính.

Xem mẫu đầu ra thực tế đã sinh sẵn tại:
* [results/raw/qianfan_ocr_m1_smoke.jsonl](results/raw/qianfan_ocr_m1_smoke.jsonl)
* [results/raw/qwen35_4b_m1_smoke.jsonl](results/raw/qwen35_4b_m1_smoke.jsonl)

---

## 4. Cài đặt môi trường & Tải trọng số mô hình

Yêu cầu **Python 3.12** (định nghĩa trong [.python-version](.python-version) và [pyproject.toml](pyproject.toml)).

```bash
# 1. Tạo/kích hoạt môi trường và cài dependencies
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

# 2. Tải 2 VLM mặc định vào ./models_weights/ (đã được .gitignore loại trừ)
.venv/bin/python models/check_models.py --model baidu/Qianfan-OCR --local-dir ./models_weights
.venv/bin/python models/check_models.py --model Qwen/Qwen3.5-4B --local-dir ./models_weights
```

*(Chi tiết cấu hình VRAM trên GPU 8 GB, quantization `mxfp4_w4a16`/`fp8_per_tensor`, và cách runner xử lý WSL2 CUDA xem trong [Models_benchmark.md](Models_benchmark.md)).*

---

## 5. Hướng dẫn tích hợp cho từng Task

### Task A — Dữ liệu (`data/`)
Chạy từ gốc repo (ảnh và metadata nằm trong `data/generated/`, đã được `data/.gitignore` loại trừ):

```bash
python data/fetch_assets.py                         # một lần: font OFL + danh sách từ
python data/generate.py --n-base 40                 # 200 ảnh (tuần 1); --n-base 200 -> 1.000 ảnh
python data/validate.py data/generated/metadata.jsonl
python data/subset.py data/generated/metadata.jsonl # -> data/generated/metadata_smoke20.jsonl
```

* Đưa `data/generated/metadata.jsonl` (hoặc bản `metadata_smoke20.jsonl`) vào `--metadata-jsonl` của Task B. `image_path` là đường dẫn tương đối so với gốc repo.
* Ngoài 8 trường bắt buộc, metadata có thêm các trường phục vụ phân tích lỗi: `base_id`, `pair_id` (cặp bất thường/đối chứng), `anomaly_gt`, `anomaly_plausible`, `anomaly_start`, `anomaly_end` (vùng bất thường), `rule`, `font`... Xem [data/README.md](data/README.md).
* Ảnh chụp thật: nhãn ở `data/real/labels.jsonl` (cùng định dạng, `difficulty: "real"`), ảnh đặt tại `data/real/photos/`.

### Task B — Hạ tầng mô hình & M1 (`models/`)
Chạy suy luận trực tiếp trên file `metadata.jsonl` của Task A bằng [models/runners.py](models/runners.py):

```bash
# Chạy Qianfan-OCR (tối ưu MXFP4 W4A16) ở chế độ nothink (baseline)
.venv/bin/python models/runners.py \
  --model baidu/Qianfan-OCR --quantization mxfp4_w4a16 \
  --optimization-level 3 --performance-mode interactivity \
  --metadata-jsonl data/metadata.jsonl \
  --prompt-variant baseline --no-thinking --max-tokens 512 \
  --output-jsonl results/raw/qianfan_baseline_nothink.jsonl

# Chạy Qianfan-OCR ở chế độ think (Layout-as-Thought) với prompt M1
.venv/bin/python models/runners.py \
  --model baidu/Qianfan-OCR --quantization mxfp4_w4a16 \
  --optimization-level 3 --performance-mode interactivity \
  --metadata-jsonl data/metadata.jsonl \
  --prompt-variant m1_verbatim_en --thinking --max-tokens 1024 \
  --output-jsonl results/raw/qianfan_m1_think.jsonl

# Chạy Qwen/Qwen3.5-4B (FP8) với prompt M1 tiếng Việt
.venv/bin/python models/runners.py \
  --model Qwen/Qwen3.5-4B \
  --metadata-jsonl data/metadata.jsonl \
  --prompt-variant m1_anti_override_vi --no-thinking --max-tokens 512 \
  --output-jsonl results/raw/qwen35_m1_nothink.jsonl
```

* **Thêm biến thể prompt M1:** Đăng ký thêm `PromptSpec` mới vào `PROMPT_REGISTRY` trong [models/prompts.py](models/prompts.py) với tiền tố `m1_*` (hệ thống CLI `--prompt-variant` và `get_m1_variants()` tự động nhận diện).

### Đánh giá và phân tích OCR (`eval/`, `notebooks/`)
Chạy `python run_all.py --profile smoke20 --steps eval` khi đã có metadata và dự đoán. Bảng CSV nằm trong `results/tables/`, hình PNG trong `results/figures/`. Xem [hướng dẫn đánh giá](eval/README.md) để chạy lại từ bảng đã chấm, kiểm thử và đọc kết quả.

1. Ghép file dự đoán cùng tập với `data/generated/metadata_smoke20.jsonl` hoặc `data/generated/metadata.jsonl` theo khóa `id`.
2. **Chuẩn hóa Unicode NFC** (`unicodedata.normalize("NFC", text)`) trước khi tính:
   * **Tỉ lệ ghi đè:** phần trăm mẫu có `is_control == false` mà `prediction` khớp `plausible` thay vì `gt` tại vùng bất thường *(phân biệt với lỗi nhận dạng thông thường khi không khớp cả `gt` lẫn `plausible`)*.
   * **CER / WER:** tính riêng cho vùng bất thường, toàn ảnh và nhóm đối chứng (`is_control == true`).
   * **Lỗi dấu thanh / dấu phụ** và tỉ lệ ký tự chèn thừa.
   * **Chi phí suy luận:** dùng trực tiếp `num_tokens` và `latency_s` đã có sẵn trong từng dòng `results/raw/*.jsonl`.
   * **Kiểm định thống kê:** khoảng tin cậy bootstrap 95% theo cụm văn bản gốc, McNemar cho ghi đè và Wilcoxon cho CER. So sánh hai chế độ trong từng prompt và đối chiếu các phương pháp với baseline.

### Task D — Phương pháp giảm thiểu M2/M3 & `run_all.py` (`methods/`, `run_all.py`)
* **M2 ([methods/crosscheck.py](methods/crosscheck.py)):** Đối chiếu cặp kết quả `*_nothink.jsonl` và `*_think.jsonl` với 4 chiến lược trọng tài (`prefer_direct`, `anti_override`, `char_guard`, `prefer_think`), hoặc gọi trực tuyến qua `run_crosscheck_online()`:
  ```bash
  python -m methods.crosscheck \
    --direct-jsonl results/raw/qwen35_baseline_nothink_smoke20.jsonl \
    --think-jsonl  results/raw/qwen35_baseline_think_smoke20.jsonl \
    --strategy anti_override \
    --output-jsonl results/raw/qwen35_m2_anti_override_smoke20.jsonl
  ```
* **M3 ([methods/vcd.py](methods/vcd.py) - tùy chọn):** Giải mã tương phản theo ảnh (Visual Contrastive Decoding) kèm mặt nạ APC trên logits HuggingFace `transformers` (`diffusion_noise`, `glyph_blur`, `blank`):
  ```bash
  python -m methods.vcd \
    --model Qwen/Qwen3.5-4B \
    --metadata-jsonl data/generated/metadata_smoke20.jsonl \
    --perturbation diffusion_noise --alpha 1.0 --beta 0.1 --no-thinking \
    --output-jsonl results/raw/qwen35_baseline_m3_diffusion_noise_nothink_smoke20.jsonl
  ```
* **Điều phối toàn bộ pipeline ([run_all.py](run_all.py)):**
  ```bash
  # Tái lập dữ liệu + chạy M2 ablation + xuất bảng chấm điểm smoke20 (không cần GPU)
  python run_all.py --profile smoke20 --skip-inference

  # Xem trước toàn bộ lệnh chạy full 1.000 ảnh
  python run_all.py --profile full1000 --dry-run
  ```

---

## 6. Quy ước Git

* Nhánh `main` chỉ nhận code qua Pull Request có review.
* Mỗi thành viên làm việc trên nhánh riêng theo mô-đun: `data/<tên>`, `models/<tên>`, `eval/<tên>`, `methods/<tên>`.
* **Không commit** file trọng số model (`*_weights` đã được ignore trong [.gitignore](.gitignore)), file ảnh tự sinh dung lượng lớn hoặc file tạm môi trường (`.venv`, `.env`).
* Giữ nguyên hợp đồng JSONL ở mục 3; nếu cần thêm trường chung cho cả pipeline, thông báo trước cho các nhánh khác.
