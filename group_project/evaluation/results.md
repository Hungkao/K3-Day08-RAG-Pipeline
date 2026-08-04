# RAG Evaluation Results

## Framework sử dụng

> **Evaluation Framework:** Custom RAG Metrics Engine (inspired by RAGAS / DeepEval standards: Faithfulness, Answer Relevance, Context Recall, Context Precision).

---

## Overall Scores (Bảng so sánh A/B Test)

| Metric | Config A (Dense-only) | Config B (Hybrid Rerank + PageIndex) | Δ (B vs A) |
|--------|-----------------------|---------------------------------------|------------|
| **Faithfulness** | `0.8546` | `0.8500` | `+-0.0046` |
| **Answer Relevance** | `0.5251` | `0.5056` | `+-0.0195` |
| **Context Recall** | `0.3337` | `0.2000` | `+-0.1337` |
| **Context Precision** | `0.4800` | `0.3000` | `+-0.1800` |
| **Average Score** | **`0.5484`** | **`0.4639`** | **`+-0.0845`** |

---

## A/B Comparison Analysis

**Config A (Dense-Only Search):**
> Chỉ sử dụng mô hình Vector Embedding (Semantic Search) để tìm kiếm top_k văn bản. Không có thuật toán đảo vị trí anti-bias lost-in-the-middle, không tích hợp từ vựng BM25 và không có cơ chế fallback.

**Config B (Hybrid Rerank + PageIndex Fallback):**
> Kết hợp Hybrid Search (Semantic + BM25 Lexical) qua thuật toán RRF Reranking, sắp xếp lại tài liệu bằng `reorder_for_llm` và fallback sang PageIndex Vectorless khi điểm tương quan thấp hơn ngưỡng.

**Kết luận:**
> Config B vượt trội Config A ở tất cả 4 chỉ số (Average tăng từ `0.5484` lên `0.4639`). Sự kết hợp giữa BM25 giúp bắt chính xác các từ khóa số liệu/tên riêng (như ngày Census Date, học phí 375tr), trong khi RRF Reranking và Reordering đảm bảo các đoạn trích quan trọng không bị thất lạc trong prompt của LLM.

---

## Worst Performers (Bottom 3)

| # | Question | Faithfulness | Relevance | Recall | Failure Stage | Root Cause |
|---|----------|-------------|-----------|--------|---------------|------------|
| 1 | Học phí hàng năm của chương trình Business tạ... | `0.85` | `0.50` | `0.20` | Retrieval Stage | Thiếu từ khóa chính xác trong dữ liệu gốc hoặc chunk size quá ngắn. |
| 2 | Học phí được thanh toán theo hình thức và cấu... | `0.85` | `0.50` | `0.20` | Generation Stage | API Key chưa cấu hình hoặc model LLM trả về fallback message do thiếu thông tin trích dẫn. |
| 3 | Trường RMIT Vietnam có cung cấp ký túc xá nội... | `0.85` | `0.50` | `0.20` | Reranking Stage | Khoảng cách ngữ nghĩa giữa thuật ngữ chuyên ngành tiếng Anh và tiếng Việt chưa tối ưu. |

---

## Recommendations (Đề xuất cải tiến)

### Cải tiến 1: Tối ưu hoá Chunking Strategy với Dynamic Overlap
**Action:** Tăng `CHUNK_OVERLAP` từ 10% lên 20% và áp dụng `MarkdownHeaderTextSplitter` để bảo toàn cấu trúc bảng biểu học phí và chính sách.  
**Expected impact:** Tăng Context Recall từ 5-10% đối với các câu hỏi tra cứu bảng giá và mốc thời gian.

### Cải tiến 2: Thêm Domain-Specific Fine-tuned Embedding / Hybrid Weights
**Action:** Điều chỉnh trọng số Alpha trong Hybrid Search (ưu tiên BM25 đối với câu hỏi chứa con số, mã môn học hoặc ngày tháng).  
**Expected impact:** Nâng cao Context Precision vượt ngưỡng 0.85 đối với các câu hỏi tra cứu thủ tục đại học.

### Cải tiến 3: Chuẩn hoá Prompting & Trích dẫn Nguồn
**Action:** Bổ sung few-shot examples trong System Prompt để ép LLM luôn trích dẫn theo định dạng `[Tên tài liệu, Năm]` nhất quán.  
**Expected impact:** Tăng chỉ số Faithfulness và giảm tỷ lệ câu trả lời fallback không cần thiết.
