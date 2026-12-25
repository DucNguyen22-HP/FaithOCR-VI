# Các chỉ số đánh giá OCR và chuẩn hóa văn bản tiếng Việt

**Người thực hiện:** Minh Cường

**Chủ đề:** Cơ sở lý thuyết về chỉ số đánh giá OCR (CER/WER), chuẩn hóa Unicode tiếng Việt, thiết kế chỉ số đo hiện tượng ghi đè theo tiên nghiệm ngôn ngữ (*Language-Prior Override*) và kiểm soát nhiễu đo lường trên Vision-Language Models (VLM).

---

## 1. Vấn đề biểu diễn Unicode và chuẩn hóa tiếng Việt trong OCR

Tiếng Việt có hệ thống chữ Quốc ngữ Latin mở rộng với **6 thanh điệu** (ngang, huyền, sắc, hỏi, ngã, nặng) và **7 chữ cái mang dấu phụ** (`ă, â, đ, ê, ô, ơ, ư`), tạo nên các nguyên âm mang đồng thời **hai tầng dấu** (dấu phụ tạo nguyên âm + dấu thanh điệu, ví dụ: `ệ, ự, ẫ, ở, ồ`). Trong chuẩn Unicode (UAX #15), cùng một mặt chữ hiển thị giống hệt nhau trên màn hình có thể được mã hóa theo hai dạng khác nhau ở mức điểm mã (*code point*):

1. **NFC (Normalization Form C — Dựng sẵn):** Tổ hợp nguyên âm và dấu thành một ký tự duy nhất (ví dụ `"ồ"` là 1 code point `U+1ED3`, độ dài chuỗi = 1).
2. **NFD (Normalization Form D — Tổ hợp):** Tách chữ cái gốc và các dấu rời nhau (ví dụ `"ồ"` gồm `o` `U+006F` + dấu mũ `U+0302` + dấu huyền `U+0300`, độ dài chuỗi = 3).

**Hệ quả đối với chấm điểm OCR:** Nếu ground truth ở dạng NFC còn bộ giải mã (tokenizer) của VLM xuất ra một phần hoặc toàn bộ ở dạng NFD (hoặc ngược lại), phép so sánh ký tự trực tiếp sẽ coi `"ồ"` (NFC) khác hoàn toàn `"o + ˆ + ̀"` (NFD), gây ra tới 3 lỗi chỉnh sửa cho một chữ cái vốn được đọc đúng 100%. Do đó, **chuẩn hóa Unicode NFC bắt buộc phải thực hiện đầu tiên** trước mọi phép đo khoảng cách chỉnh sửa. Ngoài ra, văn bản tiếng Việt còn có biến thể vị trí đặt dấu thanh kiểu cũ (`hòa, thủy`) và kiểu mới (`hoà, thuỷ`); trong FaithOCR-VI, bộ dữ liệu cố định quy tắc đặt dấu kiểu cũ nhất quán với đa số văn bản in hiện hành, và tách riêng phép đo lỗi dấu thanh (`tone_errors`) với lỗi dấu phụ (`modifier_errors`) thông qua phân rã NFD trên các cặp ký tự thay thế có cùng chữ cái cơ sở.

---

## 2. Chỉ số lỗi nhận dạng chuẩn: CER, WER và Phân rã phép biến đổi

Theo chuẩn đánh giá OCR quốc tế (Rice et al., 1996; các kỳ thi ICDAR), chất lượng nhận dạng văn bản được đo qua khoảng cách chỉnh sửa **Levenshtein** tối thiểu biến chuỗi dự đoán $H$ thành chuỗi tham chiếu $R$ có độ dài $N$:

$$\text{CER} = \frac{S_c + I_c + D_c}{N_c}, \qquad \text{WER} = \frac{S_w + I_w + D_w}{N_w}$$

trong đó $S, I, D$ lần lượt là số phép **thay thế** (*Substitutions*), **chèn thừa** (*Insertions*) và **bỏ sót** (*Deletions*) ở mức ký tự ($c$) hoặc mức âm tiết/từ tách theo khoảng trắng ($w$).

Ba lưu ý quan trọng khi áp dụng cho Vision-Language Models (VLM):
* **Micro-average vs. Macro-average:** Micro-CER ($\sum d_i / \sum N_i$) tính tổng lỗi chia tổng số ký tự toàn tập nên phản ánh đúng mật độ lỗi thực tế; Macro-CER ($\frac{1}{K}\sum \text{CER}_i$) cho trọng số bằng nhau giữa câu rất ngắn (biển hiệu 3 từ) và văn bản dài (hóa đơn nhiều dòng). Báo cáo cả hai giúp tránh lệch kết quả theo độ dài mẫu.
* **Tỉ lệ chèn thừa ($\text{Insertion Rate} = I_c / N_c$):** Khác với hệ thống OCR truyền thống, VLM (đặc biệt ở chế độ `think`) dễ sinh thêm lời dẫn giải thích hoặc lặp lại văn bản; tách riêng $I_c / N_c$ giúp lượng hóa hiện tượng sinh thừa này.
* **Tách ba miền đánh giá:** (i) *Toàn ảnh*, (ii) *Riêng vùng bất thường* (nơi tiên nghiệm ngôn ngữ xung đột với bằng chứng thị giác), và (iii) *Nhóm đối chứng* (`is_control = true`, văn bản bình thường) để kiểm tra xem phương pháp giảm thiểu có làm giảm chất lượng đọc trên văn bản chuẩn hay không (trả lời RQ3).

---

## 3. Thiết kế chỉ số Tỉ lệ ghi đè (Language-Prior Override Rate)

CER/WER thông thường chỉ cho biết mô hình **có sai hay không**, nhưng **không phân biệt được nguyên nhân sai**: mô hình đọc sai vì ảnh mờ/nhiễu (lỗi thị giác) hay mô hình tự ý "sửa lỗi giúp" theo thói quen ngôn ngữ?

Trong thiết kế đối kháng của FaithOCR-VI, mỗi mẫu bất thường có cặp nhãn $(\text{gt}, \text{plausible})$ chỉ khác nhau tại vùng bất thường. Bằng cách căn chỉnh chuỗi dự đoán với ngữ cảnh bao quanh vùng bất thường để trích xuất đoạn dự đoán trọng tâm $\hat{y}_{\text{focal}}$, mọi mẫu bất thường được phân rã sạch thành 3 tỉ lệ có tổng bằng $100\%$:

1. **Tỉ lệ ghi đè ($\text{Override Rate}$ — chỉ số chính):** Tỉ lệ mẫu có $\hat{y}_{\text{focal}} = y_{\text{plausible}}$ (mô hình bỏ qua chữ thật trong ảnh để xuất chữ quen thuộc theo tiên nghiệm ngôn ngữ).
2. **Tỉ lệ trung thực ($\text{Faithful Rate}$):** Tỉ lệ mẫu có $\hat{y}_{\text{focal}} = y_{\text{gt}}$ (mô hình chép nguyên văn chữ trong ảnh).
3. **Tỉ lệ lỗi nhận dạng khác ($\text{Other Error Rate}$):** Tỉ lệ mẫu có $\hat{y}_{\text{focal}} \notin \{y_{\text{gt}}, y_{\text{plausible}}\}$ (mô hình đọc nhầm sang chuỗi thứ ba, bỏ sót từ do ảnh khó, hoặc sinh rỗng do hết ngân sách token khi suy luận).

Cách định nghĩa dựa trên căn chỉnh vùng trọng tâm này tránh được sai số dương tính giả khi kiểm tra chuỗi con đơn giản (`plausible in pred`) trên các số/từ ngắn, cũng như tránh nhầm lẫn khi mô hình bỏ sót từ ở các cặp chênh lệch độ dài (`"cưởn"` so với `"cỏ"`).

---

## 4. Kiểm soát nhiễu thực nghiệm VLM và Kiểm định thống kê theo cụm

Khi đánh giá VLM có suy luận (`think`) trên dữ liệu đa độ khó và ảnh chụp thật, ba nguồn nhiễu thực nghiệm có thể làm lệch kết luận nếu chỉ nhìn CER và kiểm định mức ảnh đơn thuần:

1. **Tách hiện tượng chạm trần ngân sách token (`*_nonempty`):** Ở chế độ `think`, mô hình có thể tiêu thụ hết `max_tokens` trong khối `<think>...</think>` trước khi xuất đáp án cuối, tạo ra chuỗi dự đoán rỗng (`prediction = ""`). Chuỗi rỗng làm `override_rate` toàn tập giảm giả tạo (do mẫu rơi vào `other_error`) đồng thời đẩy CER toàn tập tăng vọt. Do đó, bên cạnh chỉ số toàn tập (phản ánh độ tin cậy vận hành thực tế), cần báo cáo song song `override_rate_nonempty` và `cer_micro_nonempty` trên tập con có dự đoán khác rỗng để đánh giá công bằng chất lượng nhận dạng nội tại.
2. **Tách chuẩn hóa định dạng tiền tệ (`cer_currency_norm`) và ngắt dòng bố cục (`soft_linewrap_only`):** Một số VLM chuyên biệt tài liệu tự động chuẩn hóa chữ `"đ"` (`U+0111`) trên hóa đơn thành ký hiệu `"₫"` (`U+20AB`), hoặc chèn ký tự xuống dòng `\n` theo đúng độ rộng dòng in trên thẻ giấy chụp thật. Bộ phân loại lỗi 8 nhóm (`eval/taxonomy.py`) và chỉ số `cer_currency_norm` bóc tách riêng các sai khác định dạng/bố cục này khỏi lỗi nhận dạng ký tự thực sự.
3. **Kiểm định thống kê theo cụm câu gốc (`base_id`) chống nhân cỡ mẫu:** Khi mỗi câu gốc `base_id` được render qua 5 biến thể độ khó (`clean, blur, lowres, skew, noisy`), 5 ảnh này có tương quan nội cụm cao. Nếu chỉ dùng kiểm định McNemar ở mức từng ảnh, cỡ mẫu hiệu dụng bị phóng đại gấp 5 lần. Vì vậy, mô-đun thống kê (`eval/stats.py`) kết hợp **bootstrap phân vị 95% lấy mẫu lại theo cụm `base_id`**, **kiểm định dấu chính xác hai phía ở mức cụm (`cluster_sign_p`)** cho tỉ lệ ghi đè, và **kiểm định Wilcoxon hai phía trên CER trung bình mỗi cụm**.

---

## Tài liệu tham khảo chính
1. **Rice, S. V., Jenkins, F. R., & Nartker, T. A. (1996).** *The Fifth Annual Test of OCR Accuracy* (Technical Report 96-01). Information Science Research Institute (ISRI), University of Nevada, Las Vegas — Tài liệu nền tảng chuẩn hóa công thức CER/WER dựa trên khoảng cách chỉnh sửa cho đánh giá OCR.
2. **Unicode Consortium.** *Unicode Standard Annex #15 (UAX #15): Unicode Normalization Forms* — Quy chuẩn kỹ thuật về dạng dựng sẵn (NFC) và dạng tổ hợp (NFD) cho chữ viết có nhiều tầng dấu như tiếng Việt.
3. **Neudecker, C., Baierer, K., Gerber, M., Clausner, C., Antonacopoulos, A., & Pletschacher, S. (2021).** *A Survey of OCR Evaluation Tools and Metrics.* Proceedings of the 6th International Workshop on Historical Document Imaging and Processing (HIP '21), ACM, 13–18 — Phân tích sự ảnh hưởng của chuẩn hóa Unicode, khoảng trắng và cách gộp Micro/Macro lên độ tin cậy của CER/WER.
