# KIẾN TRÚC DỰ ÁN & QUY CHUẨN LÀM VIỆC NHÓM (K3 - DAY 08 RAG PIPELINE)

> **Dự án**: University Services RAG Chatbot  
> **Thành viên & Phân công**:
> - **Nguyễn Phúc Hưng**: Task 1, 2, 3 (Data Ingestion & Markdown Conversion)
> - **Tùng**: Task 4, 5, 6 (Chunking, ChromaDB, Semantic Search & BM25)
> - **Phong**: Task 7, 8, 9 (RRF Reranking, PageIndex Fallback & Pipeline)
> - **Nguyễn Tuấn Vũ (Lead)**: Task 10, UI (`app.py`), Evaluation (`group_project/evaluation/`)

---

# PHẦN 1: BỘ QUY CHUẨN CHUNG BẮT BUỘC (TEAM STANDARDS)

### 1. Quy chuẩn Git & Commit
- **Nhánh chính (`main`)**: Bị khóa, không push trực tiếp lên `main`. Mọi thay đổi phải qua Pull Request (PR).
- **Tên nhánh cá nhân**:
  - Hưng: `feature/task123-hung-data`
  - Tùng: `feature/task456-tung-indexing-search`
  - Phong: `feature/task789-phong-rerank-pipeline`
  - Vũ: `feature/task10-ui-eval-vu`
- **Quy chuẩn Commit Message**:
  - `feat(task1): add tuition fees pdf to data/landing/legal`
  - `feat(task5): implement semantic search with ChromaDB`
  - `fix(task9): fix score threshold logic for pageindex fallback`

### 2. Quy chuẩn Quản lý File & Phạm vi tác động
- **Mỗi người chỉ chỉnh sửa trong phạm vi File của mình** (được liệt kê ở Phần 3).
- **TUYỆT ĐỐI KHÔNG** sửa code trong file của người khác trừ khi được sự đồng ý của người sở hữu file đó.
- Không commit các thư mục tạm / dữ liệu lớn chưa nén vào Git: `.venv/`, `chroma_db/` (trừ khi làm sample), `__pycache__/`.

### 3. Quy chuẩn Quản lý Secret & API Keys
- **Không bao giờ hardcode API Keys** (OpenAI, Gemini, PageIndex...) vào file `.py`.
- Mọi API key phải đọc từ file `.env` qua `os.getenv()` hoặc `dotenv`:
  ```python
  import os
  from dotenv import load_dotenv
  load_dotenv()

  OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
  PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY")
  ```

### 4. Quy chuẩn Xử lý Lỗi & Mock Fallback (Xương sống chống Crash)
Để tránh ứng dụng bị dừng khi thiếu dữ liệu hoặc hết hạn API key:
- Mọi hàm kết nối API bên ngoài (PageIndex, OpenAI/Gemini) phải bọc trong khối `try-except`.
- Nếu API lỗi hoặc thiếu dữ liệu, hàm phải trả về danh sách rỗng `[]` hoặc log cảnh báo thay vì để chương trình bị ngắt (`crash`).

---

# PHẦN 2: HỢP ĐỒNG DỮ LIỆU & HÀM CHUẨN (DATA CONTRACTS)

Cả 4 người phải tuân thủ đúng tên hàm, tham số và kiểu dữ liệu trả về như sau:

### Format của 1 Chunk chuẩn (Data Structure):
```python
# Mọi hàm search/retrieve/rerank ĐỀU TRẢ VỀ list các dict theo đúng format này:
{
    "content": str,        # Nội dung văn bản chunk (Bắt buộc)
    "score": float,        # Điểm tương quan float (Bắt buộc)
    "source": str,         # "hybrid" hoặc "pageindex" (Bắt buộc)
    "metadata": {          # Thông tin bổ sung (Bắt buộc)
        "source": str,     # Tên file gốc (vd: tuition-fees-rmit.pdf)
        "type": str,       # "legal" hoặc "news"
        "title": str       # Tiêu đề tài liệu
    }
}
```

---

# PHẦN 3: CHI TIẾT TỪNG ĐẦU VIỆC & PHÂN QUYỀN FILE

---

## 👤 1. HƯNG — Khối 1: Data Ingestion & Preprocessing (Task 1, 2, 3)

* **Tên nhánh**: `feature/task123-hung-data`
* **File ĐƯỢC PHÉP tác động**:
  - `src/task1_collect_legal_docs.py`
  - `src/task2_crawl_news.py`
  - `src/task3_convert_markdown.py`
  - `data/landing/legal/*` (Thêm các file PDF/DOCX)
  - `data/landing/news/*` (Thêm các file JSON/HTML)
  - `data/standardized/legal/*` & `data/standardized/news/*` (Tạo file `.md`)

### Chi tiết công việc:

#### 📌 Task 1 — Thu thập văn bản chính sách (`task1_collect_legal_docs.py`)
1. **Thực hiện**:
   - Tạo thư mục `data/landing/legal/`.
   - Tìm và tải **ít nhất 3 file PDF/DOCX** thực tế về chính sách đại học (vd: Quy định học phí, Quy chế học bổng, Quy định ký túc xá).
   - Đặt tên file viết thường, nối bằng dấu gạch ngang (vd: `tuition-fees-rmit.pdf`, `scholarship-policy-rmit.pdf`, `accommodation-guidelines.pdf`).
2. **Tiêu chuẩn hoàn thành (Pass Condition)**:
   - Thư mục `data/landing/legal/` chứa ≥ 3 file `.pdf` hoặc `.docx`.
   - Dung lượng mỗi file > 1 KB.

#### 📌 Task 2 — Crawl bài viết thông báo (`task2_crawl_news.py`)
1. **Thực hiện**:
   - Tạo thư mục `data/landing/news/`.
   - Sử dụng **Crawl4AI + Playwright** crawl **ít nhất 5 bài viết** tin tức, sự kiện, hướng dẫn dịch vụ sinh viên.
   - Lưu thành các file JSON chuẩn: `news_1.json`, `news_2.json`...
   - Mỗi file JSON phải chứa đúng các trường: `url`, `title`, `date_crawled`, `content_markdown`.
2. **Tiêu chuẩn hoàn thành (Pass Condition)**:
   - Thư mục `data/landing/news/` chứa ≥ 5 file `.json`.
   - Mỗi file có dung lượng > 500 bytes và có trường `"url"`.

#### 📌 Task 3 — Convert sang Markdown sạch (`task3_convert_markdown.py`)
1. **Thực hiện**:
   - Sử dụng thư viện `MarkItDown` (`pip install "markitdown[pdf]"`).
   - Viết script chuyển đổi toàn bộ PDF/DOCX trong `data/landing/legal/` thành các file `.md` lưu vào `data/standardized/legal/`.
   - Chuyển toàn bộ JSON/news từ `data/landing/news/` thành các file `.md` lưu vào `data/standardized/news/`.
2. **Tiêu chuẩn hoàn thành (Pass Condition)**:
   - Có ít nhất 1 file `.md` trong `data/standardized/legal/` và `data/standardized/news/`.
   - Nội dung mỗi file `.md` > 200 ký tự.

---

## 👤 2. TÙNG — Khối 2: Indexing & Dual Search Engine (Task 4, 5, 6)

* **Tên nhánh**: `feature/task456-tung-indexing-search`
* **File ĐƯỢC PHÉP tác động**:
  - `src/task4_chunking_indexing.py`
  - `src/task5_semantic_search.py`
  - `src/task6_lexical_search.py`
  - Thư mục `chroma_db/`

### Chi tiết công việc:

#### 📌 Task 4 — Chunking & Indexing ChromaDB (`task4_chunking_indexing.py`)
1. **Thực hiện**:
   - Cấu hình hằng số: `CHUNK_SIZE = 500`, `CHUNK_OVERLAP = 50`.
   - Viết hàm `load_documents()`: Quét toàn bộ file `.md` từ `data/standardized/`, đọc nội dung và gắn metadata (`source`, `type`).
   - Viết hàm `chunk_documents(documents)`: Sử dụng `RecursiveCharacterTextSplitter` chia nhỏ document.
   - Viết hàm `index_to_chromadb()`: Dùng model `BAAI/bge-m3` nhúng embeddings và lưu vào ChromaDB collection `university_services_docs` tại đường dẫn `chroma_db/`.
2. **Tiêu chuẩn hoàn thành (Pass Condition)**:
   - `CHUNK_SIZE > 0`, `CHUNK_OVERLAP < CHUNK_SIZE`.
   - Hàm `load_documents()` và `chunk_documents()` trả về list dict chứa `content` và `metadata`.
   - Đã khởi tạo thành công CSDL ChromaDB trong `chroma_db/`.

#### 📌 Task 5 — Semantic Search (`task5_semantic_search.py`)
1. **Thực hiện**:
   - Viết hàm `semantic_search(query: str, top_k: int = 10) -> list[dict]`.
   - Embed `query` bằng cùng model `BAAI/bge-m3`.
   - Truy vấn ChromaDB lấy `n_results=top_k`.
   - Chuyển đổi distance thành cosine similarity score: `score = max(0.0, 1.0 - distance)`.
   - Sắp xếp kết quả theo `score` giảm dần.
2. **Tiêu chuẩn hoàn thành (Pass Condition)**:
   - Trả về list các dict chứa `content`, `score`, `metadata`.
   - Kết quả được sắp xếp giảm dần theo `score`. Không trả về quá `top_k` phần tử.

#### 📌 Task 6 — Lexical Search BM25 (`task6_lexical_search.py`)
1. **Thực hiện**:
   - Viết hàm `lexical_search(query: str, top_k: int = 10) -> list[dict]`.
   - Tải toàn bộ chunks từ Task 4, tách từ (tokenize) câu hỏi và các chunks.
   - Khởi tạo `rank_bm25.BM25Okapi`.
   - Tính điểm BM25 cho `query`, sắp xếp và trả về `top_k` chunks có điểm cao nhất.
2. **Tiêu chuẩn hoàn thành (Pass Condition)**:
   - Trả về list chứa `content`, `score`, `metadata`.
   - Với query có từ khóa khớp chính xác, score phải > 0 và được sắp xếp giảm dần.

---

## 👤 3. PHONG — Khối 3: Advanced Ranking & Hybrid Pipeline (Task 7, 8, 9)

* **Tên nhánh**: `feature/task789-phong-rerank-pipeline`
* **File ĐƯỢC PHÉP tác động**:
  - `src/task7_reranking.py`
  - `src/task8_pageindex_vectorless.py`
  - `src/task9_retrieval_pipeline.py`

### Chi tiết công việc:

#### 📌 Task 7 — Reranking / RRF (`task7_reranking.py`)
1. **Thực hiện**:
   - Viết hàm `rerank_rrf(results_lists: list[list[dict]], top_k: int = 5) -> list[dict]`.
   - Cài đặt thuật toán Reciprocal Rank Fusion: $RRF\_Score = \sum \frac{1}{60 + rank_i}$.
   - Viết hàm `rerank(query: str, candidates: list[dict], top_k: int = 5) -> list[dict]` để chấm lại thứ hạng tài liệu.
2. **Tiêu chuẩn hoàn thành (Pass Condition)**:
   - Trả về danh sách được sắp xếp lại, không vượt quá `top_k` phần tử.
   - Mỗi item chứa trường `score` hợp lệ.

#### 📌 Task 8 — PageIndex Vectorless Fallback (`task8_pageindex_vectorless.py`)
1. **Thực hiện**:
   - Đăng ký tài khoản PageIndex.ai, lấy `PAGEINDEX_API_KEY`.
   - Viết hàm `pageindex_search(query: str, top_k: int = 5) -> list[dict]`.
   - Gửi request đến PageIndex API. Nếu chưa cấu hình API key, trả về danh sách rỗng/mock data an toàn để không ngắt chương trình.
   - Đảm bảo mỗi kết quả trả về có trường `"source": "pageindex"`.
2. **Tiêu chuẩn hoàn thành (Pass Condition)**:
   - Hàm `pageindex_search` có thể gọi được mà không crash.
   - Mỗi dict kết quả chứa `"source": "pageindex"`.

#### 📌 Task 9 — Retrieval Pipeline Hoàn Chỉnh (`task9_retrieval_pipeline.py`)
1. **Thực hiện**:
   - Import `semantic_search` (Task 5), `lexical_search` (Task 6), `rerank` (Task 7), `pageindex_search` (Task 8).
   - Viết hàm `retrieve(query: str, top_k: int = 5, score_threshold: float = 0.3) -> list[dict]`.
   - **BẪY QUAN TRỌNG**: Lấy `dense_results = semantic_search(query, top_k=top_k*2)`. Kiểm tra `dense_results[0]["score"]`.
   - Nếu `best_dense_score < score_threshold`: Gọi `pageindex_search(query, top_k)` và trả về kết quả fallback.
   - Ngược lại: Gộp `dense_results` và `lexical_search` qua `rerank_rrf`, gán `"source": "hybrid"`, trả về `top_k` kết quả.
2. **Tiêu chuẩn hoàn thành (Pass Condition)**:
   - Trả về list dict chứa `content`, `score`, `metadata`, `source`.
   - Khi `query` là chuỗi ngẫu nhiên không có trong dữ liệu (vd: `"xyzabc123nonsense"`), hệ thống tự động gọi Fallback thành công.

---

## 👤 4. VŨ (LEAD) — Khối 4: Generation, UI & Evaluation (Task 10, UI, Eval)

* **Tên nhánh**: `feature/task10-ui-eval-vu`
* **File ĐƯỢC PHÉP tác động**:
  - `src/task10_generation.py`
  - `app.py`
  - `group_project/evaluation/golden_dataset.json`
  - `group_project/evaluation/eval_pipeline.py`
  - `group_project/evaluation/results.md`
  - `group_project/README.md`

### Chi tiết công việc:

#### 📌 Task 10 — LLM Generation với Citation (`task10_generation.py`)
1. **Thực hiện**:
   - Viết hàm `reorder_for_llm(chunks: list[dict]) -> list[dict]`: Đảo vị trí danh sách chunk (`front + back[::-1]`) để tránh hiện tượng LLM chỉ đọc đầu/cuối context.
   - Viết hàm `format_context(chunks: list[dict]) -> str`: Trích xuất nội dung kèm tên nguồn `[Source: ...]`.
   - Viết hàm `generate_with_citation(query: str) -> dict`:
     - Gọi `retrieve(query)` từ Task 9.
     - Inject context đã reorder vào System Prompt.
     - Gọi LLM (OpenAI/Gemini). Yêu cầu trích dẫn rõ `[Nguồn, Năm]`. Nếu không có thông tin trong context, trả về `"I cannot verify this information"`.
2. **Tiêu chuẩn hoàn thành (Pass Condition)**:
   - Hàm `reorder_for_llm` giữ nguyên số lượng chunks.
   - Hàm `generate_with_citation` trả về dict có dạng `{"answer": str, "sources": list}`.

#### 📌 Chatbot Web UI (`app.py`)
1. **Thực hiện**:
   - Dựng giao diện bằng **Streamlit** (`streamlit run app.py`).
   - Thiết kế khung chat hỗ trợ xem lịch sử trò chuyện (Conversation Memory).
   - Khi người dùng gửi câu hỏi -> gọi `generate_with_citation(query)` -> hiển thị câu trả lời kèm box trích dẫn nguồn (Source Documents).

#### 📌 RAG Evaluation Pipeline (`group_project/evaluation/`)
1. **Thực hiện**:
   - Soạn file `golden_dataset.json` chứa **ít nhất 15 cặp Q&A** chuẩn (câu hỏi, câu trả lời mong đợi, context mẫu).
   - Viết `eval_pipeline.py` sử dụng thư viện **RAGAS** hoặc **DeepEval** đo 4 chỉ số: *Faithfulness*, *Answer Relevance*, *Context Recall*, *Context Precision*.
   - Chạy A/B Test giữa (Dense-only vs Hybrid Rerank) và ghi kết quả đánh giá vào file `results.md`.

---

# PHẦN 4: CHECKLIST MERGE CODE KHÔNG CONFLICT

Để đảm bảo buổi Merge code cuối cùng thành công 100%, team thực hiện đúng thứ tự kiểm tra sau:

```bash
# 1. Hưng push code & tạo PR:
pytest tests/test_individual.py::TestTask1 tests/test_individual.py::TestTask2 tests/test_individual.py::TestTask3 -v

# 2. Tùng pull main mới, test & tạo PR:
git pull origin main
pytest tests/test_individual.py::TestTask4 tests/test_individual.py::TestTask5 tests/test_individual.py::TestTask6 -v

# 3. Phong pull main mới, test & tạo PR:
git pull origin main
pytest tests/test_individual.py::TestTask7 tests/test_individual.py::TestTask8 tests/test_individual.py::TestTask9 -v

# 4. Vũ pull main mới, test toàn bộ suite & chạy Web UI:
git pull origin main
pytest tests/test_individual.py -v
streamlit run app.py
```
