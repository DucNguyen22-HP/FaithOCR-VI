# Hạ tầng Mô hình VLM, Giao thức Giải mã & Tối ưu M3 4-bit (Task B)

Tài liệu này tổng hợp kiến trúc kỹ thuật của hai mô hình VLM ~4B, giao thức giải mã đồng nhất, cấu hình tối ưu trên GPU 8 GB, kỹ thuật bảo vệ tháp thị giác cho M3 (VCD) và mô-đun Demo Live GPU — phục vụ ghép trực tiếp vào Báo cáo cuối kỳ (`report/final_report.md`).

---

## 1. Kiến trúc hai mô hình VLM ~4B

Hai mô hình mã nguồn mở (giấy phép Apache 2.0) đều hỗ trợ chuyển đổi chế độ suy luận `think` / `nothink` qua `chat_template_kwargs={"enable_thinking": True/False}`, nhưng đại diện cho **hai triết lý kiến trúc khác nhau**:

| Thành phần | `Qwen/Qwen3.5-4B` | `baidu/Qianfan-OCR` ([arXiv:2603.13398v1](https://arxiv.org/html/2603.13398v1)) |
|---|---|---|
| **Triết lý & Họ kiến trúc** | `Qwen3_5ForConditionalGeneration` (Early-fusion VLM đa năng + 1 lớp MTP) | `QianfanOCRForConditionalGeneration` (InternViT + MLP 2 lớp + Qwen3-4B chuyên OCR tài liệu) |
| **Trọng số gốc (BF16)** | `9,32 GB` (`8,68 GiB`, 738 tensors: 426 LM, 297 Vision, 15 MTP) | `9,46 GB` (`8,81 GiB`, 745 tensors: 340 `vision_model`, 6 `mlp1`, 399 LM) |
| **Language Model** | 32 lớp (`8 × [3 × Gated DeltaNet → 1 × Gated Attention]`), `hidden=2560`, `intermediate=9216`, `head_dim=256` (GQA 16Q/4KV), `vocab=248.320` (**tied embeddings**) | Qwen3-4B: 36 lớp, `hidden=2560`, `intermediate=9728`, `head_dim=128` (GQA 32Q/8KV), `vocab=153.678` (**untied `lm_head`**) |
| **Vision Encoder** | ViT 24 lớp, `hidden=1024`, `patch=16`, `spatial_merge=2` (native max ~1 MP ở local) | `QianfanOCRVisionModel` 24 lớp, `hidden=1024`, `image_size=448`, `patch=14`, `downsample=0.5`, AnyResolution (`max_dynamic_patch=4` ở local) |
| **Context Length** | `262.144` native (`4096` local) | `32.768` native (`4096` local) |
| **Cơ chế `think`** | **Chain-of-Thought (CoT) tự do** bằng ngôn ngữ tự nhiên trong `<think>...</think>` | **Layout-as-Thought**: sinh tọa độ `<box>...</box><label>...</label><brief>...</brief>` trước khi trích xuất văn bản |
| **Điểm OCR tham khảo** | `OCRBench: 85,0`, `CC-OCR: 76,7` | `OmniDocBench v1.5: 93,12`, `OCRBench: 880`, `CCOCR: 79,3` |

### Chuẩn hóa bộ tách `<think>` theo `model_family` (`models/runners.py:parse_thinking_output`)
Trong quá trình thử nghiệm `pilot200`, chúng tôi phát hiện **`baidu/Qianfan-OCR` bị 104/200 dự đoán rỗng giả** ở chế độ `think` (CER nhảy lên `44,23%`) dù nội dung đáp án thật nằm trong `reasoning`. Nguyên nhân nằm ở sự khác biệt trong `chat_template.jinja`:
* **`Qwen3.5-4B`:** template gắn `<think>\n` vào lượt `assistant` → đầu ra thiếu thẻ đóng `</think>` là suy luận bị cắt ngang chạm trần `max_tokens=1024` (trả về `prediction=""`).
* **`Qianfan-OCR`:** template gắn `<think>` vào lượt `user` → mô hình hợp lệ bỏ qua thẻ layout và xuất trực tiếp văn bản OCR thuần không có `<think>`/`</think>`.

Hàm `parse_thinking_output(..., model_family=...)` đã thống nhất quy tắc tách ngay tại `models/runners.py` (kèm unit test tại `models/tests/test_parse_thinking.py`), đưa số bản rỗng giả của `Qianfan-OCR` về **0/20** (`smoke20`), **0/200** (`pilot200`) và **0/1.000** (`full1000`), đồng thời giữ M2 không phải khôi phục hộ parser (`recovered_from_reasoning_count = 0`).

---

## 2. Giao thức giải mã đồng nhất & Bộ Prompt M1

### Giao thức giải mã (`models/runners.py:build_sampling_params`)
Để loại bỏ nhiễu do lấy mẫu ngẫu nhiên hoặc phạt lặp (`presence_penalty=1.5`) và đảm bảo công bằng giữa vLLM với M3 (VCD), toàn bộ thực nghiệm `smoke20`, `pilot200`, `real40` và `full1000` tuân theo **1 giao thức duy nhất**:
* **`nothink` (cả 2 mô hình) và `Qianfan-OCR` (`think`):** giải mã tham lam tất định (**greedy decoding**): `temperature=0.0`, `top_p=1.0`, `top_k=-1`, `presence_penalty=0.0`, `repetition_penalty=1.0`, `max_tokens=512` (`nothink`) / `1024` (`think`).
* **`Qwen/Qwen3.5-4B` (`think`):** giữ recipe suy luận chính thức (`temperature=0.6`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0`, `max_tokens=1024`) để tránh kẹt vòng lặp CoT khi dùng greedy.

> **Xác minh cảnh báo tokenizer `fix_mistral_regex=True` trên `Qianfan-OCR`:** Đã kiểm chứng trực tiếp trên 491 chuỗi prompt/nhãn + 240 dự đoán (731 mẫu): **0/731 khác biệt token ID** (cảnh báo dương tính giả của `transformers` vì Qianfan dùng regex gốc của Qwen3), do đó **không bật** `fix_mistral_regex=True`.

### Bộ prompt M1 (`models/prompts.py`)
7 biến thể được đăng ký qua `PROMPT_REGISTRY`: `baseline` (VI), `baseline_en` (EN), `m1_verbatim_vi` (ngắn gọn, cấm sửa chính tả/từ lạ/tên/số/mã), `m1_anti_override_vi` (`system` + `user` cảnh báo tường minh ảnh có bất thường cố ý), `m1_char_by_char_vi` (nhấn mạnh dấu thanh/dấu phụ tiếng Việt), `m1_verbatim_en` (tiếng Anh nghiêm ngặt), và `m1_think_faithful_vi` (ràng buộc CoT bám sát bằng chứng thị giác).

---

## 3. Cấu hình phần cứng, Tối ưu vLLM V1 trên GPU 8 GB & Live Demo

### Cấu hình thực đo
* **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (`8,00 GiB` VRAM, Ada Lovelace `sm_89`).
* **CPU / RAM / OS:** AMD Ryzen 9 7945HX (16C/32T), `23 GiB` RAM, WSL2 Ubuntu Linux `6.18`, Driver `596.49` / CUDA `13.2`.
* **Phần mềm:** Python `3.12`, `vllm==0.34.0`, `torch==2.14.0+cu132`, `flashinfer-python==0.7.3`, `transformers==5.22.2`, `bitsandbytes==0.51.0`, `accelerate==1.16.0`, `fla==0.6.2`.

### Kỹ thuật tối ưu bộ nhớ & tốc độ (`models/runners.py` & `models/runtime_env.py`)
1. **Quantization thích ứng theo kiến trúc:**
   * `Qwen/Qwen3.5-4B` dùng **`fp8_per_tensor`** online (trọng số còn **`5,03 GiB`**, `0,91 GiB` KV cache).
   * `baidu/Qianfan-OCR` dùng **`mxfp4_w4a16`** online (giữ nguyên `vision_model*`, `mlp1*` và untied `language_model.lm_head` ở BF16), giảm trọng số từ `5,73 GiB` (FP8) xuống **`3,90 GiB`**, mở rộng KV cache lên **`2,22–2,29 GiB` (~33k tokens)**.
2. **FP8 KV Cache & tối ưu vLLM V1:** bật `kv_cache_dtype="fp8_e4m3"`, `enable_prefix_caching=True`, `enable_chunked_prefill=True`, `async_scheduling=True`, CUDA Graphs (`enforce_eager=False`), tắt `enable_extensible_kv_cache=False` (bỏ margin `1,00 GiB` của `vllm 0.34.0`), và tự kẹp `gpu_memory_utilization = min(0.83, free_ratio - 0.05)` chừa vùng đệm WDDM trên WSL2.
3. **Giới hạn ngân sách thị giác:** `qwen3_5` giới hạn `longest_edge=1.003.520` (~1 MP, video=0); `qianfan_ocr` giới hạn `max_dynamic_patch=4` (image-only).
4. **Đa nền tảng & chống mất dữ liệu:** [models/runtime_env.py](../models/runtime_env.py) tự nhận diện Windows / Linux / WSL / macOS, nạp `libnvidia-ptxjitcompiler.so.1` trước khi import `torch`/`vllm` (tránh `SIGSEGV` WSL2), chuyển cache JIT (Triton, TorchInductor, vLLM, FlashInfer, TileLang, Matplotlib) sang `tempfile.gettempdir()`. `run_metadata_jsonl()` và `methods/vcd.py` ghi checkpoint từng batch/ảnh kèm cờ `--resume`.

### Tóm tắt throughput thực đo trên RTX 4060 Laptop 8 GB (`Models_benchmark.md`)

| Mô hình / Cấu hình | VRAM (`nvidia-smi`) | KV Cache | OCR `nothink` (tok/s) | OCR `think` (tok/s) | Batch 4 `nothink` (tok/s) |
|---|---:|---:|---:|---:|---:|
| `Qianfan-OCR` MXFP4 W4A16 (`opt=3`, `interactivity`) | `7,44 / 8,00 GiB` | `2,22 GiB` | **47,58** | **56,74** | **193,95** decode (`240,94` tổng) |
| `Qianfan-OCR` FP8 `fp8_per_tensor` (`opt=2`) | `7,16 / 8,00 GiB` | `0,25 GiB` | 31,89 | 39,41 | 171,17 decode (`204,90` tổng) |
| `Qwen3.5-4B` FP8 `fp8_per_tensor` (`opt=2`, mặc định) | `7,34 / 8,00 GiB` | `0,91 GiB` | **41,14** | **42,21** | **156,41** decode (`172,29` tổng) |
| `Qwen3.5-4B` FP8 + MTP (`spec_tokens=2`) | `7,49 / 8,00 GiB` | `0,52 GiB` | **55,01** | **57,98** | 37,56 decode |

### Tích hợp Demo Live GPU & Phương án dự phòng (`demo/live_inference.py`)
* Hàm `run_live_single_image(image, model=...)` được gắn vào Tab 3 của `demo/app.py`, giữ 1 runner cache trong bộ nhớ (tự đóng runner cũ khi đổi mô hình/backend để tránh OOM trên 8 GB VRAM) để chạy liên tiếp `Baseline (nothink)`, `M1 Verbatim (nothink)`, `Baseline (think)`, `M2 Anti-Override` và `M2-Selective (dual_fast)`.
* **Không import `torch`/`vllm`/`transformers` ở top-level** và áp dụng **cơ chế fallback tự động 3 tầng** an toàn cho WSL2/máy trình chiếu:
  1. **`vllm`** khi GPU CUDA có `nvidia-smi` free VRAM `≥ 6,4 GiB` (nhanh nhất).
  2. **`hf_4bit`** (`transformers` + `bitsandbytes` 4-bit NF4 kèm `llm_int8_skip_modules` bảo vệ tháp thị giác) khi free VRAM thực tế thấp (`< 6,4 GiB`, ví dụ Windows desktop đang chiếm ~2 GiB trên WSL2) để tránh lỗi overcommit lúc nạp shard gây reset WSL2.
  3. **`Offline-Safe`** + video chạy live GPU dự phòng (`demo/live_demo_backup.mp4`) khi máy thi không có GPU hoặc thiếu backend suy luận.

---

## 4. Kỹ thuật bảo vệ tháp thị giác 4-bit NF4 cho M3 VCD (`methods/vcd.py`)

Do vLLM không mở phân phối logits song song của hai ảnh (`v` gốc và `v'` nhiễu) trên cùng bước giải mã theo công thức Visual Contrastive Decoding (CVPR 2024), phương pháp **M3 (`methods/vcd.py`)** chạy trực tiếp qua HuggingFace `transformers==5.22.2` với lượng tử hóa `bitsandbytes` 4-bit NF4 (`double_quant=True`).

### 4 kỹ thuật cốt lõi giúp M3 chạy đúng và sạch trên 8 GB VRAM
1. **Bảo vệ tháp thị giác khỏi nén NF4 (`llm_int8_skip_modules`):** Nếu lượng tử hóa 4-bit cả bộ mã hóa ảnh và `lm_head`, chất lượng nhận dạng dấu tiếng Việt bị suy giảm rõ. Nhờ `llm_int8_skip_modules`, các khối nhạy cảm giữ nguyên độ chính xác BF16 giống cấu hình `ignore` trên vLLM:
   * `Qianfan-OCR`: `["vision_model", "mlp1", "lm_head"]`
   * `Qwen3.5-4B`: `["visual", "lm_head", "mtp"]`
   * Cả hai mô hình đều chạy xuyên suốt 1.000 ảnh × 3 chế độ nhiễu trên RTX 4060 Laptop 8 GB với **0 lỗi OOM** và **0 đầu ra rỗng**.
2. **Sửa lỗi `use_cache: false` trên `Qianfan-OCR`:** `config.json` gốc đặt `text_config.use_cache = false`; `methods/vcd.py` buộc bật lại `use_cache=True` cho cả `model.config` và `model.config.text_config`.
3. **Cô lập nhánh M-RoPE cho `Qwen3.5-4B` trên `transformers==5.22.2`:** Tự động tính `position_ids` 3D (`_build_decode_position_ids`), truyền tường minh `cache_position` và lưu/khôi phục `rope_deltas` riêng biệt cho nhánh ảnh gốc `v` và nhánh ảnh nhiễu `v'`, tránh lỗi lệch kích thước tensor trong `apply_rotary_pos_emb`.
4. **Tối ưu bộ nhớ bước decode:** Truyền `logits_to_keep=1` để chỉ tính softmax/APC trên token cuối cùng và đồng nhất giới hạn vision token (`longest_edge=1.003.520` / `max_dynamic_patch=4`).

### Kết quả xác thực kỹ thuật bảo vệ tháp thị giác
* **Đối chứng nhân quả cùng backend HF 4-bit trên `real40` (`results/tables/real40_m3_hf_control_summary.csv`):** So với mốc tắt VCD (`m3_hf_base`: $\alpha=0,0, \beta=1,0$), bật VCD `diffusion_noise` ($\alpha=1,0, \beta=0,1$) giảm ghi đè đúng **−3,70 đpt** trên cả hai mô hình (`Qwen3.5-4B`: `22,22% → 18,52%`, đúng vùng `62,96% → 66,67%`; `Qianfan-OCR`: `18,52% → 14,81%`, đúng vùng `51,85% → 59,26%`, CER `5,73% → 5,66%`).
* **Quy mô đầy đủ `full1000` (3 chế độ nhiễu, 0 bản rỗng):** Trên `Qwen3.5-4B`, cả 3 chế độ đều giảm mạnh ghi đè (`23,07% → 15,87%–16,27%`, `cluster_sign_p ≤ 3,11e−4`, tốc độ `1,83–2,14 s/ảnh`). Trên `Qianfan-OCR`, cả 3 chế độ tăng đúng vùng (`57,33% → 61,47%–62,53%`), giảm CER (`2,26% → 2,15%`) và **triệt tiêu hoàn toàn lỗi chuẩn hóa tiền tệ `đ → ₫` (`27 → 0`)**.
