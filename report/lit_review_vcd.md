# Tóm tắt tài liệu (Vai trò D): Contrastive Decoding & Visual Contrastive Decoding cho VLM

**Người thực hiện:** Minh Đức (Nhóm trưởng — Mô-đun `methods/` & `run_all.py`)  
**Tài liệu trọng tâm:**
1. Leng et al. (CVPR 2024), *"Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding"* ([arXiv:2311.16922](https://arxiv.org/abs/2311.16922)).
2. Li et al. (ACL 2023), *"Contrastive Decoding: Open-ended Text Generation as Optimization"* ([arXiv:2210.15097](https://arxiv.org/abs/2210.15097)).

---

## 1. Động lực & Bản chất của Hallucination do Tiên nghiệm Ngôn ngữ

Trong các mô hình ngôn ngữ – thị giác lớn (VLM), bộ giải mã ngôn ngữ (LLM backbone quy mô vài tỷ tham số như Qwen3-4B) được huấn luyện trước trên kho văn bản khổng lồ nên tích lũy **tiên nghiệm ngôn ngữ (language prior)** và **thiên lệch đồng xuất hiện thống kê (statistical co-occurrence bias)** rất mạnh.

Khi ảnh mờ, nhiễu hoặc chứa nội dung đi ngược kỳ vọng thống kê, phân phối dự đoán $p_\theta(y_t \mid v, x, y_{<t})$ bị chi phối bởi chuỗi tiền tố $y_{<t}$ thay vì bằng chứng thị giác $v$.
* **Trong VQA/Captioning (Leng et al., 2024):** Mô hình "bịa" vật thể thường đi kèm ngữ cảnh (ví dụ thấy bàn ăn là sinh thêm "dao/dĩa" dù ảnh không có).
* **Trong OCR tiếng Việt (FaithOCR-VI):** Khi văn bản gốc cố ý khác thường — lỗi chính tả thật trên biển hiệu (*"Trường Trung học Phổ thôn"*), từ không tồn tại (*"quý khếp"*), tên riêng hiếm (*"Ngô Thị Hòe"*) hay hóa đơn cộng sai — tiên nghiệm ngôn ngữ tự động "hợp lý hóa" chữ thật thành từ quen thuộc (*"Phổ thông"*, *"quý khách"*, *"Ngô Thị Hoa"*), vi phạm yêu cầu sao chép nguyên văn của OCR.

---

## 2. Cơ chế Visual Contrastive Decoding (VCD)

Khác với Contrastive Decoding cổ điển (Li et al., 2023) đối chiếu mô hình lớn (expert) với mô hình nhỏ (amateur), **VCD** dùng **chính cùng một VLM $\theta$** nhưng đối chiếu hai đầu vào thị giác tại thời điểm suy luận (training-free):
1. **Nhánh gốc ($v$):** Ảnh đầu vào nguyên bản — chứa cả bằng chứng thị giác thật lẫn tiên nghiệm ngôn ngữ.
2. **Nhánh suy giảm thị giác ($v'$):** Ảnh bị làm nhiễu khuếch tán Gaussian $v' = \sqrt{\bar{\alpha}_T}\,v + \sqrt{1 - \bar{\alpha}_T}\,\epsilon$ (hoặc làm mờ nét chữ `glyph_blur`). Khi thông tin nét chữ bị triệt tiêu, $p_\theta(y_t \mid v', x, y_{<t})$ trở thành xấp xỉ trực tiếp cho **tiên nghiệm ngôn ngữ thuần túy**.

Phân phối giải mã tương phản tại bước $t$ được tính bằng hiệu log-xác suất:

$$\tilde{\ell}_{\text{VCD}}(y_t) = (1 + \alpha)\,\log p_\theta(y_t \mid v, x, y_{<t}) - \alpha\,\log p_\theta(y_t \mid v', x, y_{<t})$$

trong đó $\alpha \ge 0$ điều chỉnh cường độ phạt tiên nghiệm ($\alpha = 0$ quay về giải mã chuẩn).

### Ràng buộc hợp lý thích ứng (Adaptive Plausibility Constraint — APC)
Nếu chỉ trừ trực tiếp hai log-xác suất, một token hoàn toàn vô lý ở nhánh gốc ($p = 10^{-5}$) nhưng còn thấp hơn nữa ở nhánh nhiễu ($p' = 10^{-9}$) sẽ được cộng thưởng giả tạo. Để ngăn hiện tượng này, VCD giới hạn không gian ứng viên trong tập $\mathcal{V}_{\text{head}}$ với ngưỡng $\beta \in (0, 1]$ (thường chọn $\beta = 0.1$):

$$\mathcal{V}_{\text{head}}(y_{<t}) = \left\{ y_t \in \mathcal{V} \;\middle|\; p_\theta(y_t \mid v, x, y_{<t}) \ge \beta \max_{w \in \mathcal{V}} p_\theta(w \mid v, x, y_{<t}) \right\}$$

Mọi token ngoài $\mathcal{V}_{\text{head}}$ bị gán $-\infty$. Nhờ APC, VCD chỉ phân xử giữa các token vốn đã có cơ sở thị giác đáng kể trên ảnh thật $v$.

---

## 3. Liên hệ & Triển khai trong FaithOCR-VI (M2 và M3)

| Khía cạnh | M2 — Cross-Check (`methods/crosscheck.py`) | M3 — VCD (`methods/vcd.py`) |
| :--- | :--- | :--- |
| **Mức can thiệp** | Mức chuỗi đầu ra (text-level post-decoding) giữa `nothink` và `think`. | Mức phân phối token (logit-level decoding) tại từng bước sinh. |
| **Yêu cầu hạ tầng** | Chạy offline cực nhanh trên JSONL hoặc qua vLLM tốc độ cao. | Cần truy cập logits trực tiếp qua HuggingFace `transformers` (2 nhánh KV-cache). |
| **Chi phí suy luận** | Tổng thời gian `nothink + think` (tận dụng luôn log baseline có sẵn). | Gấp ~2 lần chi phí forward mỗi token do chạy song song $(v, v')$. |
| **Điểm mạnh riêng cho OCR** | Phát hiện chính xác vị trí bất đồng, gắn cờ rà soát (`flagged_for_review`) và tận dụng bằng chứng kiểm chứng cục bộ trong `reasoning`. | Triệt tiêu thiên lệch ngôn ngữ ngay cả khi cả `nothink` lẫn `think` cùng bị kéo về từ quen thuộc; cho phép khảo sát nhiễu `glyph_blur` đặc thù chữ viết. |
