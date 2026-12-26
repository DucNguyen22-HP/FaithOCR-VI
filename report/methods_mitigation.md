# Phương pháp giảm thiểu ghi đè M2, M2-Selective và M3 (Task D)

Tài liệu này tổng hợp thiết kế kỹ thuật và kết quả thực nghiệm của các phương pháp giảm thiểu thuộc mô-đun `methods/` trên tập chuẩn `full1000` (1.000 ảnh = 750 bất thường + 250 đối chứng) và `real40` (40 ảnh chụp thật), phục vụ ghép vào Báo cáo cuối kỳ FaithOCR-VI.

---

## 1. M2 — Kiểm tra chéo giữa `nothink` và `think` (`methods/crosscheck.py`)

### 1.1. Kiến trúc và 4 chiến lược trọng tài
M2 đối chiếu đầu ra của hai chế độ trên cùng một ảnh sau chuẩn hóa **Unicode NFC**:
1. **Nhánh trực tiếp (`direct` / `nothink`):** Giải mã nhanh, ít bị trôi ngữ nghĩa dài dòng.
2. **Nhánh suy luận (`thought` / `think`):** Tự kiểm chứng lại mặt chữ (CoT tự do trên `Qwen3.5-4B`, Layout-as-Thought trên `Qianfan-OCR`), nhưng trên `Qwen3.5-4B` dễ lặp suy luận chạm trần `max_tokens=1024` dẫn tới đầu ra rỗng (`85/1.000` ở `baseline`, `197/1.000` ở `m1_verbatim_vi`).

Sau khi căn chỉnh quy hoạch động Levenshtein ở mức từ/âm tiết (`align_sequences`), mọi vùng bất đồng (`DisagreementSpan`) được phân loại thành 5 nhóm (`case_or_punct`, `diacritic_only`, `numeric_or_code`, `lexical_change`, `insertion_or_deletion`) và xử lý bằng 4 chiến lược trọng tài:
* `prefer_direct`: Ưu tiên `nothink` tại vùng tranh chấp và bật cờ `flagged_for_review=True`.
* `anti_override`: Chỉ chấp nhận `think` nếu chuỗi `reasoning` chứa bằng chứng kiểm chứng cục bộ đúng từ tranh chấp (`has_isolated_token_verification`); ngược lại giữ `nothink`.
* `char_guard`: Căn chỉnh mức ký tự, chặn phép chèn ký tự làm biến đổi khung âm tiết (`"thôn" → "thông"`) nhưng giữ chỉnh sửa dấu phụ cục bộ.
* `prefer_think`: Ưu tiên `think` trên các mẫu hợp lệ, đồng thời fallback an toàn về `direct` khi `think` bị rỗng do chạm trần token.

### 1.2. Kết quả trên `full1000`
* Trên **`Qwen/Qwen3.5-4B`**: M2 **triệt tiêu hoàn toàn 85/1.000 bản rỗng** của `think` (`n_empty = 0`), đưa CER toàn tập từ `11,65%` về **`1,36%`** (`m2_prefer_think`) và **`1,45%`** (`m2_anti_override`), đồng thời giảm tỉ lệ ghi đè từ `23,07%` xuống **`17,33%`** (`cluster_sign_p = 0,00132`) và **`18,40%`** (`cluster_sign_p = 0,00151`) mà vẫn giữ CER đối chứng `0,31%–0,35%`.
* Trên **`baidu/Qianfan-OCR`**: Do `think` dạng Layout-as-Thought không giảm ghi đè so với `nothink`, `m2`, `m2_anti_override` và `m2_char_guard` hội tụ về `nothink baseline` (`16,93%`, CER `2,26%`), đóng vai trò lưới an toàn ngăn lỗi dừng sớm.
* **Hạn chế của M2 chuẩn:** Phải chạy cả hai lượt `nothink` và `think` cho 100% ảnh, khiến độ trễ trung bình của `Qwen3.5-4B` lên tới **`13,84 s/ảnh`** (gấp `14×` `baseline nothink` và `17,5×` `M1 nothink`).

---

## 2. Cải tiến: M2-Selective — Kiểm tra chéo chọn lọc tiết kiệm chi phí

Để giải quyết bài toán đánh đổi độ trễ của M2, chúng tôi đề xuất cơ chế cổng lọc không giám sát (`selective_crosscheck_rows`, không sử dụng ground truth) chỉ kích hoạt nhánh `think` khi đầu ra nhanh xuất hiện dấu hiệu rủi ro:

1. **Cổng từ điển & tên riêng (`oov_or_name`):** Dùng tập 9.061 âm tiết chuẩn hóa NFC trích từ `Viet74K.txt` (`assess_override_risk`) để phát hiện âm tiết ngoài từ điển (OOV), URL/mã lặp ký tự bất thường (`gooogle`), hoặc cụm ≥ 2 từ viết hoa liên tiếp (nhóm `rare_name`).
2. **Cổng đối chiếu hai lượt nhanh (`dual_fast`):** Chạy 2 lượt `nothink` siêu nhanh (`baseline` `0,99 s` + `m1_verbatim_vi` `0,79 s`). Khi hai lượt trùng khớp (không có dấu hiệu giằng co giữa tiên nghiệm ngôn ngữ và tín hiệu thị giác), hệ thống trả kết quả ngay; **chỉ khi hai lượt bất đồng mới gọi `think` làm trọng tài thứ 3**.

### Bảng so sánh M2 chuẩn và M2-Selective trên `full1000` ([full1000_m2_selective_summary.csv](../results/tables/full1000_m2_selective_summary.csv))

| Mô hình | Cấu hình | Số ca gọi `think` | Ghi đè (%) | Đúng vùng (%) | CER (%) | Đối chứng CER (%) | Rỗng | Độ trễ TB | Tiết kiệm độ trễ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-4B` | M2 chuẩn (`anti_override`) | 1.000/1.000 (100%) | 18,40% | 63,73% | 1,45% | 0,35% | 0 | 13,84 s | — |
| `Qwen3.5-4B` | M2 chuẩn (`prefer_think`) | 1.000/1.000 (100%) | 17,33% | 64,93% | 1,36% | 0,31% | 0 | 13,84 s | — |
| `Qwen3.5-4B` | **M2-Selective (`oov_or_name` / `prefer_think`)** | 457/1.000 (45,7%) | 21,20% | 62,27% | 1,48% | 0,23% | 0 | 7,49 s | **−45,9%** |
| `Qwen3.5-4B` | **M2-Selective (`dual_fast` / `anti_override`)** | **164/1.000 (16,4%)** | **15,33%** | **67,73%** | **1,21%** | 0,30% | **0** | **4,57 s** | **−67,0% (nhanh 3×)** |
| `Qwen3.5-4B` | **M2-Selective (`dual_fast` / `prefer_think`)** | **164/1.000 (16,4%)** | 17,07% | 66,67% | 1,22% | **0,21%** | **0** | **4,57 s** | **−67,0% (nhanh 3×)** |
| `Qianfan-OCR` | M2 chuẩn (`anti_override`) | 1.000/1.000 (100%) | 16,93% | 57,33% | 2,26% | 1,29% | 0 | 7,10 s | — |
| `Qianfan-OCR` | **M2-Selective (`oov_or_name` / `anti_override`)** | 481/1.000 (48,1%) | 16,93% | 57,33% | 2,26% | 1,29% | **0** | **5,18 s** | **−27,1%** |

**Phát hiện quan trọng từ M2-Selective:**
* **Hạn chế của cổng chỉ dùng từ điển (`oov_only` / `oov_or_name`):** Khi `nothink` đã ghi đè thành công (`"thôn" → "thông"`, `"giử" → "giữ"`), đầu ra trở thành từ tiếng Việt hoàn toàn hợp lệ trong `Viet74K` nên cổng từ điển không phát hiện được "ghi đè im lặng".
* **Hiệu quả vượt trội của `dual_fast` trên `Qwen3.5-4B`:** Bất đồng giữa `baseline nothink` và `m1_verbatim_vi nothink` đóng vai trò chỉ báo trực tiếp về xung đột tiên nghiệm ngôn ngữ. Nhờ vậy `dual_fast` **cắt giảm 83,6% số lượt gọi `think`**, giảm độ trễ **3×** (`13,84 s → 4,57 s`), đồng thời đạt **CER toàn tập thấp nhất toàn bộ nghiên cứu (`1,21%`)** và **CER đối chứng thấp kỷ lục (`0,21%` với `prefer_think`)**.
* Ngược lại, trên `Qianfan-OCR` (nơi `nothink` `3,09 s` gần bằng `think` `4,01 s`), cổng `oov_or_name` phù hợp hơn vì không phải trả chi phí cho lượt `nothink` thứ hai (`−27,1%` độ trễ).

---

## 3. M3 — Visual Contrastive Decoding (`methods/vcd.py`)

### 3.1. Cơ sở lý thuyết và kỹ thuật triển khai trên GPU 8 GB
M3 áp dụng giải mã tương phản theo ảnh (Visual Contrastive Decoding, Leng et al., CVPR 2024) trực tiếp trên phân phối logits bước giải mã HuggingFace `transformers`:

$$\ell_{\text{VCD}} = (1 + \alpha)\,\ell(y_t \mid v, x, y_{<t}) - \alpha\,\ell(y_t \mid v', x, y_{<t})$$

kèm mặt nạ tin cậy thích nghi APC ($\beta = 0,1$) để không khuếch đại nhiễu từ các token xác suất thấp. Ba chế độ làm nhiễu ảnh $v'$ được cài đặt và đánh giá ablation:
1. `diffusion_noise` (nhiễu khuếch tán Gaussian),
2. `glyph_blur` (làm mờ nét chữ cục bộ bằng Gaussian blur),
3. `blank` (ảnh trắng thuần — cô lập hoàn toàn tiên nghiệm ngôn ngữ).

**Điểm kỹ thuật quan trọng:** Khi lượng tử hóa 4-bit NF4 trên GPU 8 GB (`RTX 4060 Laptop`), việc lượng tử hóa cả bộ mã hóa thị giác làm suy giảm mạnh chất lượng nhận dạng dấu tiếng Việt. `methods/vcd.py` sử dụng `llm_int8_skip_modules` để **giữ nguyên độ chính xác cao cho tháp thị giác (`visual`), projector và `lm_head`**, đồng thời cô lập `rope_deltas` / `position_ids` 3D cho nhánh M-RoPE của `Qwen3.5-4B`.

### 3.2. Kết quả thực nghiệm trên `real40` và `full1000`
* **Kiểm chứng nhân quả cùng backend HuggingFace 4-bit (`real40`):** So với mốc tắt VCD (`m3_hf_base`, $\alpha=0, \beta=1$), bật VCD (`diffusion_noise`, $\alpha=1, \beta=0.1$) giảm ghi đè **−3,70 đpt** và tăng tỉ lệ chép đúng vùng **+3,70 đến +7,41 đpt** trên cả hai kiến trúc VLM (`Qwen3.5-4B`: đúng vùng `62,96% → 66,67%`; `Qianfan-OCR`: `51,85% → 59,26%`).
* **Trên `full1000` (đủ cả 3 biến thể nhiễu, 0 bản rỗng):**
  * **`Qwen/Qwen3.5-4B`:** Cả 3 chế độ đều giảm mạnh ghi đè có ý nghĩa thống kê (`23,07% → 15,87%–16,27%`, `cluster_sign_p ≤ 3,11e−4`), trong đó `diffusion_noise` cân bằng tốt nhất (CER `1,65%`, tốc độ `1,83 s/ảnh`).
  * **`baidu/Qianfan-OCR`:** Cả 3 chế độ đều tăng tỉ lệ chép đúng vùng (`57,33% → 61,47%–62,53%`), giảm CER/WER xuống thấp nhất toàn bảng (`2,15%` / `7,62%`), loại bỏ ca ảo giác Hán tự trên `real-R02`, và đặc biệt **triệt tiêu 100% thiên hướng tự chuẩn hóa ký hiệu tiền tệ `đ → ₫` (từ `27 → 0`)**.
