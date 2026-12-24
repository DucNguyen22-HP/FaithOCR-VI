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

### B. Các vấn đề còn tồn đọng (cần xử lý trước `full1000` / báo cáo cuối)

1. **`Qwen/Qwen3.5-4B` ở chế độ `think` chạm trần `max_tokens=1024` do suy luận lặp:**
   * 100% các bản rỗng của `Qwen3.5-4B think` đều do chạm trần token (khác với lỗi parser của Qianfan):
     * `pilot200`: `baseline` **20/200 (10,0%)**, `m1_verbatim_vi` **38/200 (19,0%)**.
     * `real40`: `baseline` **3/40 (7,5%)**, `m1_anti_override_vi` **9/40 (22,5%)**, `m1_verbatim_vi` **10/40 (25,0%)**.
   * Hệ quả: CER toàn tập của `think` bị đội lên mạnh (~11%–32%) và thời gian chạy chậm gấp nhiều lần (riêng `qwen35_m1_verbatim_vi_think_pilot200` mất ~17 phút ở trần 1024).
   * **Cần chốt:** Giữ trần `1024` để đảm bảo thời lượng/tái lập hay nâng `--max-tokens-think` (và chấp nhận thời gian GPU tăng mạnh) trước khi chạy `full1000`.

2. **Các lỗi riêng còn tồn tại của `baidu/Qianfan-OCR` (không phải lỗi parser):**
   * **Dừng sớm trên hóa đơn nhiều dòng (`odd_number`) ở chế độ `think`:** Dù không rỗng và đã đóng `</think>`, một số mẫu bị cắt chỉ còn 1 dòng (ví dụ `odd_number-0003-skew` ở `m1_verbatim_vi think` chỉ ra `'HÓA ĐỒN'`, kéo CER nhóm `odd_number` lên `18,02%`).
   * **Ảo giác sinh tiếp câu hỏi trên ảnh thật:** Ở `real-R02` (`nothink baseline`), thay vì chép `"Hình vuông có 3 góc vuông."`, model sinh `'Hãy viết một bài báo về một sự kiện xảy ra vào ngày 3 tháng 9 năm 202...'` (`char_distance = 59`, kéo CER `real40` lên `9,58%`; khi bật M3 VCD đã khôi phục đúng thành `'3'`).
   * **Cảnh báo tokenizer chưa kiểm chứng:** vLLM/Transformers liên tục cảnh báo về regex của tokenizer Qianfan (`fix_mistral_regex=True`). Chưa đánh giá riêng xem cờ này có làm thay đổi độ chính xác OCR hay không.

3. **Tối ưu & mở rộng M3 (`methods/vcd.py`):**
   * M3 đã chạy ổn định trên `smoke20`/`real40` với `diffusion_noise`, nhưng chưa chạy trên `pilot200`/`full1000` và chưa ablation `glyph_blur`/`blank` hoặc các giá trị `alpha`/`beta`.
   * Với `Qwen3.5-4B`, M3 đang rơi về cài đặt PyTorch thuần (`causal_conv1d` và `flash-linear-attention` chưa cài), nên độ trễ trên ảnh độ phân giải cao `real40` là `11,52 s/ảnh` (so với `2,38 s/ảnh` của `m1_verbatim_vi` qua vLLM).

4. **Chưa chạy `full1000` và chưa đồng bộ lại tài liệu báo cáo/phụ thuộc:**
   * Tập chính `full1000` (`--n-base 200 --seed 2026`) chưa được chạy do thời lượng GPU ước tính ~1,5–2+ giờ trên RTX 4060 Laptop 8 GB.
   * `report/ocr_evaluation.md` và `results/tables/pilot200_error_review.csv` vẫn đang phản ánh số liệu cũ trước khi sửa parser (chỉ có Qianfan, 104/200 bản rỗng, chưa có `Qwen3.5-4B`, `real40` và M3) — cần cập nhật lại theo kết quả mới.
   * `pyproject.toml` chưa đồng bộ `bitsandbytes`/`accelerate` (mới có trong `requirements.txt`) nếu thành viên khác cài môi trường qua `uv`.
