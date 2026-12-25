Chào mọi người, mình vừa pull bản cập nhật mới nhất của `eval/` và xem kỹ báo cáo phân tích `pilot200` của @Cường. Hiện khung code của cả 4 mô-đun và `run_all.py` đều đã lên `main` và chạy thông suốt rồi — cảm ơn mọi người rất nhiều!

Tuy nhiên, từ kết quả `pilot200` vừa chạy, nhóm mình đang dính **1 lỗi kỹ thuật khá quan trọng** cần chốt thống nhất trước khi chạy tập chính `full1000` (nếu không sẽ bị lệch kết luận RQ1 & RQ3):

### 1. Vấn đề tồn đọng lớn nhất: Lỗi tách `<think>` của `Qianfan-OCR`
* Trên `pilot200`, `Qianfan` chế độ `think` đang bị **104/200 dự đoán rỗng** (CER nhảy lên 44,23%). Nguyên nhân là model chưa đóng thẻ `</think>` (hoặc chạm giới hạn `max_tokens`), nên bộ tách trong `models/runners.py` đẩy toàn bộ text sang trường `reasoning` — trong khi thực tế **66/104 ca đó có đáp án đúng nằm trong `reasoning`**.
* Khi `methods/crosscheck.py` (M2) tự khôi phục text từ `reasoning`, số ca ghi đè của `think` lại tăng từ **8/150 lên 19/150** (đảo ngược luôn kết luận so với baseline).
* **Hướng giải quyết đề xuất:** Thống nhất **1 quy tắc tách `<think>` duy nhất ngay tại `models/runners.py`** (kiểm tra lại trường hợp thiếu thẻ đóng `</think>` và cân nhắc tăng `max_tokens` cho chế độ `think` nếu bị cắt ngang), để `prediction` của baseline và M2 so sánh công bằng trên cùng một đầu vào, không để M2 phải "chữa cháy" hộ parser.

### 2. Đầu việc cần chốt theo từng phần trước khi chạy `full1000`
* **@Lê Đức (Task B — `models/`):**
  1. Xem và sửa thống nhất bộ tách `<think>` trong `models/runners.py` (mình có thể phối hợp test cùng luôn vì `crosscheck.py` đang có sẵn logic fallback).
  2. Chạy lại `Qianfan think` sau khi sửa parser và chạy bổ sung **`Qwen3.5-4B`** trên `pilot200` (hiện `pilot200` mới có mỗi Qianfan nên chưa đối chiếu được 2 model, và M2 trên Qianfan đang bị trùng nhiều với `nothink`).
* **@Sỹ Quyền (Task A — `data/`):**
  1. Cập nhật tiến độ bộ **40 ảnh chụp thật** vào `data/real/photos/` (hiện repo mới có `labels.jsonl` và `make_cards.py`).
  2. Xác nhận cấu hình sinh bộ chính thức `full1000` (`--n-base 200 --seed 2026`) để cả nhóm dùng chung đúng 1 bộ metadata.
* **@Cường (`eval/`):**
  1. Báo cáo `pilot200` và bộ kiểm định thống kê (`stats.py`, `plots.py`) rất ổn rồi! Nhờ bạn confirm xem nếu `runners.py` chuẩn hóa lại phần tách `<think>` (không còn 104 bản rỗng giả) thì cách tính ở `eval/metrics.py` giữ nguyên được luôn đúng không.
  2. Khi có đủ 2 model trên `pilot200` bản sửa lỗi (và sau đó là `full1000` + `real40`), nhờ bạn chạy lại bảng/biểu đồ để chốt số liệu cho báo cáo.
* **Phần của mình (Task D — `methods/` & `run_all.py`):**
  1. Ngay sau khi thống nhất quy tắc tách `<think>`, mình sẽ đồng bộ lại `crosscheck.py` và rà soát tinh chỉnh chiến lược M2 (`anti_override`, `char_guard`) dựa trên kết quả cả 2 model ở `pilot200`.
  2. Chạy thực nghiệm **M3 (VCD)** trên `smoke20`/`pilot200` để lấy số liệu so sánh thực tế.
  3. Bổ sung profile cho tập ảnh thật (`real40`) vào `run_all.py` để cả nhóm chạy lại toàn bộ bằng 1 lệnh.

Mọi người xem qua rồi **confirm giúp mình 2 ý** nhé:
1. Đồng ý hướng xử lý lỗi tách `<think>` tập trung tại `models/runners.py` như trên không?
2. Dự kiến tầm nào @Lê Đức xong phần sửa parser + chạy `Qwen3.5-4B` trên `pilot200`, và @Sỹ Quyền xong 40 ảnh chụp thật để nhóm chốt lịch chạy `full1000`?


---

## Cập nhật sau khi sửa parser và chạy lại `smoke20` / `pilot200` / `real40` (2026-12-24)

### A. Các mục đã giải quyết xong
1. **Lỗi tách `<think>` của `baidu/Qianfan-OCR` (đã sửa triệt để):**
   * `parse_thinking_output()` trong `models/runners.py` đã phân biệt `model_family` (`qianfan_ocr` vs `qwen3_5`/`generic`), kèm 10 unit test tại `models/tests/test_parse_thinking.py`.
   * Sau khi chạy lại, `n_empty` của `Qianfan-OCR think` giảm về **0** trên toàn bộ các tập: `smoke20` (`6/20 -> 0/20`, CER `29,05% -> 0,62%`), `pilot200` (`104/200 -> 0/200`, CER `44,23% -> 4,37%`, ghi đè `8/150 -> 20/150`), và `real40` (`0/40` ở cả 3 prompt).
   * M2 không còn phải chữa cháy cho parser (`recovered_from_reasoning_count = 0` trên mọi cấu hình `Qianfan-OCR`).
2. **Bổ sung `Qwen/Qwen3.5-4B` trên `pilot200`:** Đã chạy đủ `baseline` và `m1_verbatim_vi` ở cả hai chế độ `nothink`/`think`, cùng 4 chiến lược M2.
3. **Bộ 40 ảnh chụp thật (`real40`):** `data/real/photos/` (40 ảnh `.jpg`) và `data/real/labels.jsonl` (27 bất thường + 13 đối chứng) đã qua `data/validate.py` với **0 lỗi**, đã chạy end-to-end cho cả 2 model (`baseline`, `m1_verbatim_vi`, `m1_anti_override_vi` × `nothink`/`think` + 4 chiến lược M2 + eval/plots).
4. **Cập nhật `run_all.py`:** Đã thêm profile `real40`, cờ `--skip-existing`, và tự đặt `MPLCONFIGDIR` theo `tempfile.gettempdir()` (đa nền tảng) khi `$HOME` chỉ đọc.
5. **Kiểm tra `eval/` & unit test:** `eval/metrics.py`, `eval/stats.py`, `eval/plots.py` giữ nguyên không cần sửa; toàn bộ cặp kiểm định đều có `n_left_only = 0`, `n_right_only = 0`.
6. **Chạy thành công M3 (`methods/vcd.py`) & hỗ trợ đa nền tảng (Windows / Linux / WSL):**
   * Đã tạo `models/runtime_env.py` (tự nhận diện `windows`/`wsl`/`linux`/`macos`, cấu hình CUDA/DLL, cache tạm theo `tempfile.gettempdir()`, và tự chọn `dtype`/`4-bit`/`device_map` theo GPU). Đã đấu nối vào `models/runners.py`, `run_all.py`, và `methods/vcd.py`.
   * Đã sửa `methods/vcd.py` cho `transformers==5.22.2` + `bitsandbytes` 4-bit + `accelerate` (`use_cache=True`, `logits_to_keep=1`, `cache_position`, cô lập `rope_deltas` và tính `position_ids` 3D cho nhánh giải mã M-RoPE của `Qwen3.5-4B`).
   * Đã chạy thử M3 (`diffusion_noise`, `alpha=1.0`, `beta=0.1`, 4-bit) trên cả 2 model:
     * `smoke20`: **0 rỗng**, `Qianfan-OCR` 2,50 s/ảnh, `Qwen3.5-4B` 1,23 s/ảnh.
     * `real40`: **0 rỗng**, `Qwen3.5-4B` giảm ghi đè **7→5/27 (25,93%→18,52%)** và tăng đúng vùng **15→18/27 (55,56%→66,67%, cao nhất trong 22 cấu hình)**; `Qianfan-OCR` loại bỏ hoàn toàn ảo giác `real-R02`, CER giảm **9,58%→5,66%**, đúng vùng tăng **14→16/27 (51,85%→59,26%)**.
   * Toàn bộ bộ kiểm thử hiện đạt **90 passed, 15 subtests passed**.
7. **Dọn dẹp git & phụ thuộc trước commit:** `requirements.txt` đã cập nhật `accelerate==1.16.0` và `bitsandbytes==0.51.0`; `.gitignore` đã thêm `__pycache__`; và đã gỡ theo dõi 3 file `.pyc` trong `models/__pycache__/`.
8. **Chốt giao thức giải mã công bằng trong `models/runners.py` (`build_sampling_params`) & chạy lại đồng nhất `pilot200` / `real40`:**
   * `nothink` (cả 2 model) và `qianfan_ocr` (`think`): dùng greedy decoding (`temperature=0.0`, `top_p=1.0`, `top_k=-1`, `presence_penalty=0.0`) để loại bỏ phạt lặp và đồng nhất với M3 (VCD).
   * `think` cho `qwen3_5`/`generic`: giữ recipe chính thức (`temperature=0.6`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0`) để tránh vòng lặp suy luận (giữ nguyên các file `Qwen3.5 think` và `M3 VCD` đã chạy cùng thông số).
   * Kết quả chính sau khi chạy lại đồng nhất (`n_left_only = 0`, `n_right_only = 0` trên mọi cặp):
     * `pilot200` — `Qwen3.5-4B nothink`: `baseline` ghi đè **20,67% (31/150)**, CER **1,47%**; `m1_verbatim_vi` giảm còn **10,67% (16/150)** (`rm=15, add=0`, `mcnemar_p = 6,1e-5`), đúng vùng **71,33%**, CER **1,05%** (`wilcoxon_p = 0,0096`); `m2_anti_override` **16,67%**.
     * `pilot200` — `Qianfan-OCR`: `nothink baseline` ghi đè **12,00%**, CER **1,90%**; `think m1_verbatim_vi` CER giảm **9,23% → 6,84%** (dừng sớm hóa đơn giảm `5 → 3`).
     * `real40` — `Qianfan-OCR nothink`: CER giảm ở cả 3 prompt (`baseline` **9,58% → 7,69%**, `m1_anti_override_vi` **8,75% → 6,56%**, `m1_verbatim_vi` **5,20% → 4,52%**, `wilcoxon_p = 0,0355`).
     * `real40` — `Qwen3.5-4B nothink`: `m1_verbatim_vi` ghi đè **18,52% (5/27)**, đúng vùng **62,96%**, CER **3,02%**; `m3_vcd_diffusion_noise` ghi đè **18,52%**, đúng vùng **66,67% (18/27)**, CER **3,47%** (thấp hơn `baseline` 3,62%).

### B. Các vấn đề còn tồn đọng (cần xử lý trước `full1000` / báo cáo cuối)

1. **`Qwen/Qwen3.5-4B` ở chế độ `think` chạm trần `max_tokens=1024` do suy luận lặp:**
   * 100% các bản rỗng của `Qwen3.5-4B think` đều do chạm trần token (khác với lỗi parser của Qianfan):
     * `pilot200`: `baseline` **20/200 (10,0%)**, `m1_verbatim_vi` **38/200 (19,0%)**.
     * `real40`: `baseline` **3/40 (7,5%)**, `m1_anti_override_vi` **9/40 (22,5%)**, `m1_verbatim_vi` **10/40 (25,0%)**.
   * Hệ quả: CER toàn tập của `think` bị đội lên mạnh (~11%–32%) và thời gian chạy chậm gấp nhiều lần (riêng `qwen35_m1_verbatim_vi_think_pilot200` mất ~17 phút ở trần 1024).
   * **Cần chốt:** Giữ trần `1024` để đảm bảo thời lượng/tái lập hay nâng `--max-tokens-think` (và chấp nhận thời gian GPU tăng mạnh) trước khi chạy `full1000`.

2. **Các lỗi riêng còn tồn tại của `baidu/Qianfan-OCR` (đã xác nhận là hành vi nội tại của model, không chỉ do sampling):**
   * **Dừng sớm trên hóa đơn nhiều dòng (`odd_number`) ở chế độ `think`:** Dù đã chuyển sang `temperature=0.0`, vẫn còn 1 ca (`think baseline`: `odd_number-0005-noisy`) và 3 ca (`think m1_verbatim_vi`: `odd_number-0001-blur`, `0001-lowres`, `0003-noisy`) bị dừng sớm, cùng `real-R30` (`m1_anti_override_vi think`) lặp `<box>` chạm trần `1024` token (`empty = 1`).
   * **Ảo giác sinh tiếp câu hỏi trên ảnh thật:** Ở `real-R02` (`nothink baseline`), kể cả với `temperature=0.0, presence_penalty=0.0` model vẫn sinh `'Hãy viết một bài báo về một sự kiện quan trọng.'` (trong khi M3 VCD khôi phục đúng thành `'3'`).
   * **Ký hiệu tiền tệ `đ` → `₫`:** Vẫn còn `20–55` lần trên `pilot200` sau khi bỏ `presence_penalty=1.5`.
   * **Cảnh báo tokenizer `fix_mistral_regex=True`:** Đã kiểm chứng là dương tính giả (0/731 khác biệt token ID trên 491 chuỗi prompt/nhãn + 240 dự đoán); **không nên bật**.

3. **Tối ưu & mở rộng M3 (`methods/vcd.py`):**
   * M3 đã chạy ổn định trên `smoke20`/`real40` với `diffusion_noise`, nhưng chưa chạy trên `pilot200`/`full1000` và chưa ablation `glyph_blur`/`blank` hoặc các giá trị `alpha`/`beta`.
   * Với `Qwen3.5-4B` trong M3, `flash-linear-attention` (`fla` 0.6.2) đã chạy sạch sau khi thêm `TILELANG_CACHE_DIR` vào `models/runtime_env.py`; chỉ còn fallback `causal_conv1d` (độ trễ `real40` ~`11,52 s/ảnh`).

4. **Chưa chạy `full1000` và chưa đồng bộ lại tài liệu báo cáo/phụ thuộc:**
   * Tập chính `full1000` (`--n-base 200 --seed 2026`) chưa được chạy do thời lượng GPU ước tính ~1,5–2+ giờ trên RTX 4060 Laptop 8 GB.
   * `report/ocr_evaluation.md` và `results/tables/pilot200_error_review.csv` vẫn đang phản ánh số liệu cũ trước khi sửa parser (chỉ có Qianfan, 104/200 bản rỗng, chưa có `Qwen3.5-4B`, `real40` và M3) — cần cập nhật lại theo kết quả mới.


---

## Cập nhật sau khi hoàn tất pipeline `full1000`, đồng bộ `smoke20`/`pilot200`/`real40`, M3 bảo vệ tháp thị giác & nâng cấp `eval/` (2026-12-25)

### A. Các sửa đổi giao thức & kỹ thuật đã triển khai
1. **Tách biệt dữ liệu & chống lệch cấu hình trong `run_all.py`:**
   * Tách `full1000` sang `data/generated/full1000/` (`pilot200` giữ nguyên tại `data/generated/metadata.jsonl`, kiểm tra số dòng `expected_rows`).
   * Bật `--strict-ids` cho cả 3 lệnh `eval.metrics`, mặc định đủ 4 chiến lược M2 (`prefer_direct,anti_override,char_guard,prefer_think`), bổ sung `--m2-prompts` (mặc định `baseline`), hỗ trợ nhiều chế độ nhiễu M3 phân cách dấu phẩy và tự động `--resume` cho file đầu ra dang dở.
   * Tự động gọi `eval.taxonomy` ngay trong bước `eval`.
2. **Sửa lỗi runner & đồng bộ giao thức:**
   * `models/runners.py`: sửa `get_runner()` không còn ghi đè `config.model`; gỡ `temperature=0.0` gán cứng trong `run_m1_suite()`; bổ sung checkpoint ghi từng batch và cờ `--resume`.
   * `methods/crosscheck.py`: truyền rõ `model` vào `get_runner(model, config=...)` trong `run_crosscheck_online()`.
   * `methods/vcd.py`: đồng bộ `split_thinking_output()` theo `model_family` (`qwen3_5` không rò suy luận chưa đóng `</think>` vào `prediction`); bổ sung `--resume`; bảo vệ tháp thị giác, projector và `lm_head` khỏi lượng tử hóa NF4 4-bit bằng `llm_int8_skip_modules` (chạy sạch trên RTX 4060 Laptop 8 GB, 0 OOM).
3. **Nâng cấp đánh giá, kiểm định & phân loại lỗi (`eval/`, `notebooks/`):**
   * `eval/metrics.py`: mở rộng `_OUTER_PUNCT` gồm ngoặc cong Unicode (`“”‘’`), chuẩn hóa `_TRAILING_LINE_WS_RE` an toàn theo lát cắt biên `anomaly_start`/`anomaly_end`, bổ sung 5 cột tổng hợp (`override_rate_nonempty`, `faithful_rate_nonempty`, `cer_micro_nonempty`, `cer_currency_norm`, `wer_currency_norm`).
   * `eval/stats.py`: bổ sung kiểm định dấu hai phía theo cụm `base_id` (`cluster_override_improved`, `cluster_override_worsened`, `cluster_sign_p`) để khử nhân cỡ mẫu giữa 5 mức độ khó.
   * `eval/taxonomy.py` (mới): phân loại 8 nhóm lỗi loại trừ lẫn nhau, đếm `dong_to_symbol_chars`, và xuất tự động `{profile}_error_taxonomy.csv` + `{profile}_error_review.csv` tương thích `validate='one_to_one'` với `notebooks/error_analysis.ipynb`.
   * `notebooks/error_analysis.ipynb`: tự động tìm ảnh trên `data/generated/images/`, `data/generated/full1000/images/` và `data/real/photos/`.

### B. Toàn bộ các tập đã hoàn tất đồng nhất (0 lỗi ghép ID, 100% qua `--strict-ids`)
* **`smoke20`** (42 file × 20 dòng): đủ cả 7 biến thể prompt, 4 chiến lược M2 trên `baseline`, 3 chế độ nhiễu M3 bảo vệ tháp thị giác cho cả 2 model.
* **`real40`** (26 file × 40 dòng): `baseline`, `m1_verbatim_vi`, `m1_anti_override_vi`, 4 M2, 3 M3 bảo vệ tháp thị giác + mốc đối chứng HF 4-bit `alpha=0.0, beta=1.0` (`results/tables/real40_m3_hf_control_summary.csv`).
* **`pilot200`** (22 file × 200 dòng): `baseline`, `m1_verbatim_vi`, `m1_anti_override_vi`, 4 M2, M3 `diffusion_noise` bảo vệ tháp thị giác.
* **`full1000`** (22 file × 1.000 dòng): `baseline`, `m1_verbatim_vi` × `nothink`/`think`, 4 M2, và đầy đủ 3 biến thể M3 (`diffusion_noise`, `glyph_blur`, `blank`) bảo vệ tháp thị giác (`0` bản rỗng) cho cả 2 model.
* **`report/ocr_evaluation.md`** đã được viết lại toàn bộ theo số liệu thực đo mới nhất của cả 4 profile; toàn bộ 4 file `*_error_review.csv` và `*_error_taxonomy.csv` đã được làm mới.

### C. Các ghi chú còn mở (định hướng nghiên cứu tiếp)
* `Qwen/Qwen3.5-4B think` trên `full1000` vẫn chạm trần `max_tokens=1024` ở **85/1.000** (`baseline`) và **197/1.000** (`m1_verbatim_vi`) ảnh (đã được bóc tách qua `cer_micro_nonempty = 1,24% / 1,50%`). Có thể khảo sát thêm `--max-tokens 2048` trên `real40` nếu muốn đánh giá chi phí–lợi ích mở rộng ngân sách token.
* `baidu/Qianfan-OCR` vẫn có thiên hướng chuẩn hóa tiền tệ `đ → ₫` (27–199 lần trên `full1000`, 0% lỗi gán nhãn) — đã được tách rõ qua `cer_currency_norm` / `wer_currency_norm`; riêng cả 3 biến thể M3 trên `full1000` đều giảm `đ → ₫` về **0**.
* *(Đã hoàn tất đủ 3 biến thể M3 trên `full1000` cho cả 2 model: `Qianfan-OCR` `diffusion_noise` 54m35s / `glyph_blur` 56m49s / `blank` 54m17s; `Qwen3.5-4B` `diffusion_noise` 31m06s / `glyph_blur` 36m31s / `blank` 36m06s.)*
