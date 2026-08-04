# Bài tập nhóm — University Services RAG Chatbot

## 1. Tổng quan

Dự án xây dựng hệ thống RAG tra cứu dịch vụ và chính sách đại học, gồm hai sản phẩm tích hợp:

1. Chatbot Streamlit trả lời bằng tiếng Việt, hiển thị tài liệu nguồn và điểm retrieval.
2. Pipeline RAGAS đánh giá A/B giữa Dense-only và Hybrid Search + RRF reranking.

## 2. Thành viên và phân công

| Thành viên | MSSV | Phụ trách | Nhánh Git | Trạng thái |
|---|---|---|---|---|
| Nguyễn Phúc Hưng | 2A202601115 | Task 1–3: thu thập dữ liệu, crawl và chuẩn hóa Markdown | `feature/task123-hung-data` | Hoàn thành |
| Nguyễn Hữu Khánh Tùng | 2A202601781 | Task 4–6: chunking, ChromaDB, semantic search và BM25 | `feature/task456-tung-indexing-search` | Hoàn thành |
| Nguyễn Văn Phong | 2A202601087 | Task 7–9: RRF reranking, PageIndex fallback và retrieval pipeline | `feature/task789-phong-rerank-pipeline` | Hoàn thành |
| Nguyễn Tuấn Vũ | 2A202601845 | Task 10, Streamlit UI, RAGAS evaluation và tích hợp | `feature/task10-ui-eval-vu` | Hoàn thành |

## 3. Kiến trúc hệ thống

```mermaid
flowchart LR
    A["PDF / JSON nguồn"] --> B["Markdown chuẩn hóa"]
    B --> C["Chunking"]
    C --> D["BGE-M3 embeddings"]
    D --> E["ChromaDB"]

    Q["Câu hỏi người dùng"] --> S["Semantic Search"]
    Q --> L["BM25 Lexical Search"]
    E --> S
    B --> L
    S --> R["RRF Fusion / Reranking"]
    L --> R
    R --> T{"Cosine đạt ngưỡng?"}
    T -- "Không" --> P["PageIndex Fallback"]
    T -- "Có" --> G["Context Reordering"]
    P --> G
    G --> M["GPT-4o-mini + Citation Prompt"]
    M --> UI["Streamlit Chatbot"]

    EVAL["15 Golden Q&A"] --> AB["Dense-only vs Hybrid"]
    AB --> RG["RAGAS: Faithfulness, Relevancy, Recall, Precision"]
    RG --> DASH["results.json / results.md / Dashboard"]
```

## 4. Luồng hoạt động

1. Dữ liệu trong `data/landing/` được chuyển thành Markdown trong `data/standardized/`.
2. Markdown được chia chunk, embed bằng `BAAI/bge-m3` và lưu vào ChromaDB.
3. Mỗi câu hỏi được tìm đồng thời bằng semantic search và BM25.
4. RRF hợp nhất thứ hạng; PageIndex được dùng làm fallback khi cosine thấp.
5. Các chunk được sắp xếp lại để giảm “lost in the middle”, sau đó gửi tới LLM.
6. Streamlit hiển thị câu trả lời, nguồn trích dẫn và lịch sử hội thoại.

## 5. Golden dataset và RAGAS evaluation

Golden dataset tại `evaluation/golden_dataset.json` gồm 15 câu hỏi có đáp án và vị trí bằng chứng tương ứng trong corpus hiện tại.

Evaluation sử dụng **RAGAS 0.1.21**, không dùng điểm giả lập. Hai cấu hình được so sánh với cùng model sinh, prompt, `temperature=0` và `top_k`:

- **Config A — Dense-only:** chỉ semantic retrieval.
- **Config B — Hybrid:** semantic + BM25, RRF reranking và PageIndex fallback khi khả dụng.

Bốn metric:

- Faithfulness
- Answer Relevancy
- Context Recall
- Context Precision

Kết quả được xuất đồng thời:

- `evaluation/results.json`: dữ liệu máy đọc, gồm từng câu trả lời, contexts, sources và metric.
- `evaluation/results.md`: bảng A/B và ba câu có điểm thấp nhất.

Chạy đầy đủ:

```powershell
python -m group_project.evaluation.eval_pipeline
```

Chạy thử ba câu trước khi chạy toàn bộ:

```powershell
python -m group_project.evaluation.eval_pipeline --limit 3
```

## 6. Cài đặt và chạy

```powershell
pip install -r requirements.txt
Copy-Item .env.example .env
```

Điền tối thiểu `OPENAI_API_KEY` vào `.env`. Nếu dùng PageIndex, điền thêm `PAGEINDEX_API_KEY` và upload tài liệu trước khi demo fallback.

Khởi động chatbot:

```powershell
streamlit run app.py
```

## 7. Sản phẩm bàn giao

- [x] Mã nguồn Task 1–10 trong `src/`
- [x] Dữ liệu landing và standardized
- [x] Streamlit chatbot kết nối retrieval và generation
- [x] Golden dataset gồm 15 cặp Q&A có ground truth
- [x] RAGAS evaluation với bốn metrics
- [x] So sánh A/B giữa hai cấu hình
- [x] Script sinh báo cáo Markdown và dữ liệu JSON chi tiết
- [ ] Chạy RAGAS đầy đủ để tạo điểm số chính thức trước buổi demo
- [x] README kiến trúc, phân công và hướng dẫn chạy

## 8. Lưu ý bảo mật và vận hành

- Không commit `.env` hoặc API key.
- `chroma_db/` là dữ liệu runtime; cần index trước buổi demo để tránh chờ tải model.
- Khi thay đổi corpus, phải tạo lại ChromaDB để tránh trộn dữ liệu cũ và mới.
- Dashboard chỉ hiển thị “RAGAS complete” khi đọc được `evaluation/results.json` hợp lệ.
