# FaithOCR-VI

Wrapper suy luận local cho bài toán OCR tiếng Việt dựa trên **vLLM V1** (`vllm==0.34.0`), hỗ trợ đồng thời hai mô hình VLM ~4B có chế độ `think` / `nothink`:
- **`Qwen/Qwen3.5-4B`** (Early-fusion Vision-Language + Gated DeltaNet + MTP)
- **`baidu/Qianfan-OCR`** ([arXiv:2603.13398v1](https://arxiv.org/html/2603.13398v1) — Unified End-to-End Document Intelligence với cơ chế **Layout-as-Thought**)

Tích hợp sẵn bộ prompt **M1 (ràng buộc chép nguyên văn)** tại [models/prompts.py](file:///home/leduc1009/FaithOCR-VI/models/prompts.py) và xuất kết quả chuẩn hóa dạng JSONL vào [results/raw/](file:///home/leduc1009/FaithOCR-VI/results/raw).

---

## 1. Thông số kỹ thuật mô hình

### 1.1. `baidu/Qianfan-OCR` (arXiv:2603.13398v1)
*(Xác minh trực tiếp từ `models_weights/baidu/Qianfan-OCR/config.json`, `model.safetensors.index.json` và model card gốc)*

| Thành phần | Thông số |
|---|---|
| **Kiến trúc** | `QianfanOCRForConditionalGeneration` (InternViT + 2-layer MLP adapter + Qwen3-4B) |
| **Dung lượng trọng số gốc** | `9.46 GB` (`8.81 GiB`) BF16 safetensors (745 tensors: 340 `vision_model`, 6 `mlp1`, 399 `language_model`) |
| **Language Model** | Qwen3-4B: 36 lớp, `hidden_size=2560`, `intermediate_size=9728`, GQA (32 Q / 8 KV heads, `head_dim=128`), `vocab_size=153,678` (untied) |
| **Vision Encoder** | `QianfanOCRVisionModel`: 24 lớp, `hidden_size=1024`, `intermediate_size=4096`, `image_size=448`, `patch_size=14`, `downsample_ratio=0.5`, AnyResolution (`max_dynamic_patch=12` gốc, mặc định local `4`) |
| **Context Length** | `32,768` tokens (native); cấu hình mặc định local: `4096` tokens |
| **Chế độ `think` / `nothink`** | **Layout-as-Thought** qua `chat_template_kwargs={"enable_thinking": True/False}` (sinh `<box>...</box><label>...</label><brief>...</brief>` trong `<think>...</think>`) |
| **Điểm OCR chính thức (Model Card)** | `OmniDocBench v1.5: 93.12`, `OlmOCR Bench: 79.8`, `OCRBench: 880`, `CCOCR-overall: 79.3` |
| **Giấy phép** | Apache 2.0 |

### 1.2. `Qwen/Qwen3.5-4B`
*(Xác minh trực tiếp từ `models_weights/Qwen/Qwen3.5-4B/config.json`, `model.safetensors.index.json` và model card gốc)*

| Thành phần | Thông số |
|---|---|
| **Kiến trúc** | `Qwen3_5ForConditionalGeneration` (Early-fusion Vision-Language + 1 lớp MTP) |
| **Dung lượng trọng số gốc** | `9.32 GB` (`8.68 GiB`) BF16 safetensors (738 tensors: 426 LM, 297 Vision, 15 MTP) |
| **Số lớp Language Model** | 32 lớp (`8 × [3 × Gated DeltaNet → 1 × Gated Attention]`) |
| **Hidden / Intermediate size** | `2560` / `9216` (activation `silu`, `rms_norm_eps=1e-6`) |
| **Linear Attention (Gated DeltaNet)** | 16 key heads, 32 value heads, `head_dim=128`, `conv_kernel=4` |
| **Full Attention (Gated Attention)** | 16 Q heads, 4 KV heads (GQA), `head_dim=256`, RoPE `partial_rotary_factor=0.25` |
| **Vocab size** | `248,320` (tied word embeddings) |
| **Vision Encoder (ViT)** | 24 lớp, `hidden_size=1024`, `intermediate_size=4096`, `num_heads=16`, `patch_size=16`, `spatial_merge_size=2` |
| **Context Length** | `262,144` tokens (native); cấu hình mặc định local: `4096` tokens |
| **Chế độ suy luận (`think`/`nothink`)** | Hỗ trợ chuyển đổi qua `chat_template_kwargs={"enable_thinking": True/False}` |
| **Điểm OCR chính thức (Model Card)** | `OCRBench: 85.0`, `CC-OCR: 76.7`, `MMLongBench-Doc: 54.2` |
| **Giấy phép** | Apache 2.0 |

---

## 2. Cấu hình phần cứng & phần mềm đo kiểm

| Thành phần | Chi tiết |
|---|---|
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (`8.00 GiB` VRAM, Ada Lovelace `sm_89`) |
| **CPU** | AMD Ryzen 9 7945HX (16 cores / 32 threads) |
| **RAM** | `23 GiB` (WSL2 Ubuntu) |
| **Driver / CUDA** | NVIDIA Driver `596.49`, CUDA `13.2` (`nvidia-smi` 595.71.05) |
| **Python & Runtime** | Python `3.12`, `vllm==0.34.0`, `torch==2.14.0+cu132`, `flashinfer-python==0.7.3`, `transformers==5.22.2` |

---

## 3. Các kỹ thuật Quantization & Tăng tốc áp dụng trong [models/runners.py](file:///home/leduc1009/FaithOCR-VI/models/runners.py)

1. **Quantization thích ứng theo kiến trúc trên GPU 8 GB:**
   - **`Qwen/Qwen3.5-4B` (`fp8_per_tensor`):** Lượng tử hóa online 250 lớp linear/attention/MLP từ BF16 sang `float8_e4m3fn`, giảm VRAM trọng số xuống **`5.03 GiB`** (VLM) hoặc **`4.71 GiB`** (`--language-model-only`).
   - **`baidu/Qianfan-OCR` (`mxfp4_w4a16` và `fp8_per_tensor`):** Do `QianfanOCRForConditionalGeneration` giữ nguyên `vision_model` (24 lớp), `mlp1` và untied `lm_head` (`153,678 × 2560`) ở BF16, `fp8_per_tensor` chiếm **`5.73 GiB`** trọng số (chỉ còn `~0.25–0.39 GiB` KV cache). Chế độ **`mxfp4_w4a16`** (`quantization="online"` với `weight="mxfp4"`, giữ nguyên `vision_model*`, `mlp1*`, `language_model.lm_head` ở BF16) giảm trọng số xuống **`3.90 GiB`**, mở khóa **`2.22–2.29 GiB` KV cache** (`32,320–33,280 tokens`, concurrency `7.89x–8.12x` ở `max_model_len=4096`) và tăng tốc độ decode rõ rệt.
2. **FP8 KV Cache (`kv_cache_dtype="fp8_e4m3"`):** Giảm một nửa dung lượng KV cache và tăng tốc attention qua FlashInfer `sm_89`.
3. **Khắc phục giới hạn VRAM 8 GB trên vLLM `0.34.0`:**
   - Tắt `enable_extensible_kv_cache=False` để bỏ `1.00 GiB` margin floor mặc định của `vllm 0.34.0`.
   - Tự động chọn `limit_mm_per_prompt` và `mm_processor_kwargs` theo `detect_model_family()`:
     - `qwen3_5`: `{"image": 1, "video": 0}`, `{"size": {"shortest_edge": 65536, "longest_edge": 1003520}}` (~1 MP).
     - `qianfan_ocr`: `{"image": 1}` (image-only), `{"max_dynamic_patch": 4}` (giảm activation peak từ `0.34` xuống `0.19–0.28 GiB`).
   - Tự động giới hạn `gpu_memory_utilization` (`min(0.83, free_ratio - 0.05)`) để giữ vùng đệm cho Windows/WDDM trên WSL2, tránh đẩy trang nhớ qua PCIe.
4. **Tối ưu vLLM V1 Engine (tham khảo `~/LLM_optim`):** Bật `enable_prefix_caching=True`, `enable_chunked_prefill=True`, `async_scheduling=True`, CUDA Graphs (`enforce_eager=False`), `optimization_level` (`2` hoặc `3`), `performance_mode` (`balanced`/`interactivity`), và **MTP Speculative Decoding** (`spec_method="mtp"`, `spec_tokens=2`) cho `Qwen/Qwen3.5-4B`.
5. **WSL2 CUDA Bootstrap:** Tự động chèn `/usr/lib/wsl/drivers/*/libnvidia-ptxjitcompiler.so.1` vào `LD_LIBRARY_PATH` và `RTLD_GLOBAL` trước khi import `torch`/`vllm`, tự thêm `.venv/bin` (`ninja`) + `CUDA_HOME`, và fallback cache sang `/tmp/faithocr_cache` khi `$HOME` chỉ đọc.

---

## 4. Kết quả Benchmark Throughput trên phần cứng thực tế

Đo bằng `.venv/bin/python models/runners.py --benchmark --max-tokens 256` (mỗi cấu hình chạy trong tiến trình độc lập, ảnh OCR tổng hợp `1024×512` tiếng Việt không dấu).

### 4.1. `baidu/Qianfan-OCR` (với `max_dynamic_patch=4`, KV cache `fp8_e4m3`)

| Cấu hình | VRAM sau nạp (`nvidia-smi`) | KV Cache | Thời gian nạp | OCR Ảnh `nothink` (tok/s) | OCR Ảnh `think` (tok/s) | Text đơn `nothink` (tok/s) | Text đơn `think` (tok/s) | Batch 4 `nothink` Decode / Tổng (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MXFP4 W4A16** (`opt=2`, `balanced`, `len=4096`) | `7.514 / 7.996 GiB` | `2.29 GiB` (`33,280` tok) | `28.24 s` | **41.59** (`3.37s`) | **53.26** (`7.45s`) | **56.34** (`4.54s`) | **54.50** (`5.93s`) | **170.21 / 209.28** (`4.81s`) |
| **MXFP4 W4A16** (`opt=3`, `interactivity`, `len=4096`) | `7.437 / 7.996 GiB` | `2.22 GiB` (`32,320` tok) | `44.15 s` | **47.58** (`2.94s`) | **56.74** (`7.00s`) | **57.88** (`4.42s`) | **59.59** (`6.23s`) | **193.95 / 240.94** (`4.00s`) |
| **FP8 `fp8_per_tensor`** (`opt=2`, `len=3072`, `util=0.805`) | `7.163 / 7.996 GiB` | `0.25 GiB` (`3,520` tok) | `27.37 s` | **31.89** (`4.39s`) | **39.41** (`10.08s`) | **47.66** (`5.37s`) | **46.36** (`11.04s`) | **171.17 / 204.90** (`5.57s`) |

> Trên bộ kiểm thử M1 ảnh bất thường (`--run-m1-suite`), `baidu/Qianfan-OCR` (`mxfp4_w4a16`, `opt=3`) đạt **62.01–74.32 tok/s** ở chế độ `nothink` và **57.41–75.04 tok/s** ở chế độ `think` (Layout-as-Thought).

### 4.2. `Qwen/Qwen3.5-4B` (với `longest_edge=1003520`, KV cache `fp8_e4m3`, `len=4096`)

| Cấu hình | VRAM sau nạp (`nvidia-smi`) | KV Cache | Thời gian nạp | OCR Ảnh `nothink` (tok/s) | OCR Ảnh `think` (tok/s) | Text đơn `nothink` (tok/s) | Text đơn `think` (tok/s) | Batch 4 `nothink` Decode / Tổng (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Mặc định VLM FP8** (`opt=2`, `balanced`, `util=0.817`) | `7.344 / 7.996 GiB` | `0.91 GiB` | `33.67 s` | **41.14** (`3.19s`) | **42.21** (`24.26s`) | **42.63** (`6.00s`) | **42.77** (`11.97s`) | **156.41 / 172.29** (`6.55s`) |
| **VLM FP8 Compiler** (`opt=3`, `interactivity`, `util=0.842`) | `~7.42 GiB`* | `1.07 GiB` | `36.96 s` | **35.83** (`3.66s`) | **37.63** (`13.61s`) | `16.99`** | `15.35`** | **160.97 / 177.32** (`6.36s`) |
| **VLM FP8 + MTP** (`spec_method=mtp`, `spec_tokens=2`, `util=0.80`) | `7.493 / 7.996 GiB` | `0.52 GiB` | `41.61 s` | **55.01** (`2.38s`) | **57.98** (`11.88s`) | **49.07** (`5.22s`) | **50.96** (`10.05s`) | `37.56 / 41.37` (`27.26s`) |
| **Text-Only FP8** (`--language-model-only`, `util=0.80`) | `7.517 / 7.996 GiB` | `1.37 GiB` | `30.32 s` | — | — | **41.21** (`6.21s`) | **41.76** (`12.26s`) | **154.54 / 170.23** (`6.63s`) |

> **Ghi chú:** \* `EngineCore` báo `5.34 GiB` consumed + `0.33 GiB` activation + `0.06 GiB` CUDA Graph + `1.07 GiB` KV cache (`util=0.842`). \*\* Gặp JIT compile `_fused_gdn_gated_rms_norm_kernel` trong 2 lượt text đơn đầu trước khi batch 4 đạt `160.97 tok/s`.

---

## 5. Bộ Prompt M1 ([models/prompts.py](file:///home/leduc1009/FaithOCR-VI/models/prompts.py)) & Định dạng JSONL

### Các biến thể prompt hiện có
- `baseline` (VI) & `baseline_en` (EN): Prompt OCR trung tính làm mốc đối chiếu cho RQ1/RQ2.
- `m1_verbatim_vi`: Ép chép nguyên văn ngắn gọn, cấm sửa lỗi chính tả, từ lạ, tên/số/mã.
- `m1_anti_override_vi`: Tách `system` + `user`, cảnh báo tường minh ảnh có thể chứa sai chính tả/từ vô nghĩa/tên hiếm cố ý để chặn tiên nghiệm ngôn ngữ.
- `m1_char_by_char_vi`: Nhấn mạnh độ trung thực từng ký tự, dấu thanh và dấu phụ tiếng Việt.
- `m1_verbatim_en`: Phiên bản tiếng Anh nghiêm ngặt cho mô hình đa ngữ (`baidu/Qianfan-OCR`, `Qwen3.5-4B`).
- `m1_think_faithful_vi`: Ràng buộc quá trình suy luận ở chế độ `think` chỉ dựa vào bằng chứng thị giác.

### Định dạng đầu ra trong `results/raw/*.jsonl`
Mỗi dòng JSONL tuân thủ hợp đồng chung của repo (`id`, `model`, `mode`, `method`, `prediction`, `num_tokens`, `latency_s`, kèm `prompt_tokens`, `tokens_per_second`, `reasoning`). Các file smoke test đã tạo:
- [results/raw/qianfan_ocr_m1_smoke.jsonl](file:///home/leduc1009/FaithOCR-VI/results/raw/qianfan_ocr_m1_smoke.jsonl)
- [results/raw/qwen35_4b_m1_smoke.jsonl](file:///home/leduc1009/FaithOCR-VI/results/raw/qwen35_4b_m1_smoke.jsonl)

---

## 6. Hướng dẫn sử dụng nhanh

### Tải & kiểm tra trọng số
```bash
.venv/bin/python models/check_models.py --model baidu/Qianfan-OCR --local-dir ./models_weights
```

### Chạy suy luận & M1 qua CLI
```bash
# 1. Chạy Qianfan-OCR (MXFP4 W4A16, opt=3) với prompt M1 ở chế độ nothink
.venv/bin/python models/runners.py --model baidu/Qianfan-OCR --quantization mxfp4_w4a16 --optimization-level 3 --performance-mode interactivity --image path/to/image.png --prompt-variant m1_verbatim_en --no-thinking --max-tokens 512

# 2. Chạy Qianfan-OCR ở chế độ think (Layout-as-Thought)
.venv/bin/python models/runners.py --model baidu/Qianfan-OCR --quantization mxfp4_w4a16 --optimization-level 3 --performance-mode interactivity --image path/to/image.png --prompt-variant m1_think_faithful_vi --thinking --max-tokens 1024

# 3. Chạy thử bộ biến thể M1 và xuất JSONL vào results/raw/
.venv/bin/python models/runners.py --model baidu/Qianfan-OCR --quantization mxfp4_w4a16 --optimization-level 3 --performance-mode interactivity --run-m1-suite --output-jsonl results/raw/qianfan_ocr_m1_smoke.jsonl

# 4. Chạy trên tập metadata JSONL (khi có data/metadata.jsonl)
.venv/bin/python models/runners.py --model baidu/Qianfan-OCR --quantization mxfp4_w4a16 --metadata-jsonl data/metadata.jsonl --prompt-variant m1_anti_override_vi --no-thinking --output-jsonl results/raw/qianfan_m1_nothink.jsonl
```
