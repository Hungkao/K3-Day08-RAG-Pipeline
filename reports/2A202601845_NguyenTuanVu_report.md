# BÁO CÁO CÁ NHÂN — K3 DAY 08 RAG PIPELINE

## Thông tin sinh viên

- **Họ và tên:** Nguyễn Tuấn Vũ
- **MSSV:** 2A202601845
- **Nhóm:** University Services RAG Chatbot
- **Vai trò:** Nhóm trưởng, phụ trách Task 10, Streamlit UI, RAGAS Evaluation và tích hợp hệ thống
- **Nhánh làm việc:** `feature/task10-ui-eval-vu`

## 1. Mục tiêu công việc

Phần việc của tôi tập trung hoàn thiện lớp cuối của hệ thống RAG: nhận các đoạn tài liệu từ retrieval pipeline, tổ chức context phù hợp, gọi mô hình ngôn ngữ để tạo câu trả lời tiếng Việt có trích dẫn và cung cấp giao diện trực quan để nhóm trình diễn toàn bộ pipeline. Bên cạnh đó, tôi xây dựng quy trình đánh giá A/B nhằm so sánh Dense-only với Hybrid Search + RRF reranking bằng các metric chuẩn của RAGAS.

## 2. Các nội dung đã thực hiện

### 2.1. Generation có citation

Tôi hoàn thiện module `src/task10_generation.py` với các bước:

1. Nhận câu hỏi và lấy `top_k` chunks từ Task 9.
2. Sắp xếp lại context theo chiến lược chống “lost in the middle”, đặt các đoạn quan trọng ở đầu và cuối prompt.
3. Gắn tên nguồn và loại tài liệu vào từng đoạn context.
4. Yêu cầu LLM chỉ sử dụng bằng chứng được cung cấp, trả lời bằng tiếng Việt và chèn citation sau các khẳng định.
5. Trả về cấu trúc gồm `answer`, `sources` và `retrieval_source` để giao diện có thể hiển thị đầy đủ.

Các tham số mặc định được chọn theo mục tiêu tra cứu thông tin: `top_k=5`, `temperature=0.3` và `top_p=0.9`. Temperature thấp giúp câu trả lời ổn định và hạn chế sáng tạo ngoài dữ liệu.

### 2.2. Streamlit chatbot

Tôi thiết kế `app.py` theo bố cục hai tab:

- **AI Chatbot Live Demo:** nhập câu hỏi, chọn câu hỏi nhanh, xem câu trả lời và mở rộng danh sách nguồn.
- **RAGAS Evaluation Benchmark:** hiển thị kết quả A/B được đọc từ file evaluation thay vì gắn số liệu cố định trong giao diện.

Sidebar cho phép điều chỉnh `top_k`, ngưỡng cosine fallback, temperature và reranking. Lịch sử hội thoại được giữ trong `st.session_state`; người dùng có thể xóa phiên chat hoặc tải log JSON. Giao diện sử dụng màu indigo, chat bubble riêng cho người dùng và trợ lý, cùng container cuộn để phù hợp màn hình demo.

### 2.3. Golden dataset và RAGAS evaluation

Tôi chuẩn hóa lại `group_project/evaluation/golden_dataset.json` thành 15 câu hỏi có ground truth và vị trí bằng chứng khớp với corpus đang được index. Các câu hỏi bao phủ năm nhóm thông tin: chương trình trao đổi, thư viện, hội chợ việc làm, chăm sóc sức khỏe và Orientation Week.

Pipeline evaluation sử dụng RAGAS 0.1.21 với bốn metric:

- Faithfulness
- Answer Relevancy
- Context Recall
- Context Precision

Để so sánh công bằng, hai cấu hình sử dụng cùng model sinh, prompt, temperature và số chunks. Config A chỉ dùng semantic retrieval; Config B dùng semantic + BM25, RRF reranking và PageIndex fallback khi được cấu hình. Script lưu cả báo cáo Markdown và JSON chi tiết để truy vết câu trả lời, contexts, nguồn và điểm của từng mẫu.

## 3. Tích hợp và phối hợp nhóm

Tôi duy trì nhánh `feature/task10-ui-eval-vu`, tích hợp đầu ra của các thành viên phụ trách dữ liệu, indexing, search, reranking và fallback. Trước khi merge, tôi đồng bộ `main`, giải quyết sự khác biệt giữa các module và kiểm tra hợp đồng dữ liệu chung:

```text
query → retrieve() → chunks → reorder_for_llm()
      → format_context() → LLM → answer + sources
```

Tôi cũng cập nhật README nhóm với MSSV, nhiệm vụ, nhánh Git, kiến trúc hệ thống và hướng dẫn chạy evaluation.

## 4. Khó khăn và cách xử lý

### Model embedding tải lần đầu lâu

Mô hình `BAAI/bge-m3` có trọng số lớn nên lần truy vấn đầu tiên phải tải và tạo vector store. Tôi giữ cơ chế lazy loading để ứng dụng chỉ tải model khi cần và khuyến nghị index sẵn trước buổi demo.

### Điểm RRF dễ bị hiểu nhầm

Điểm RRF thường chỉ khoảng 0.016 và không phải phần trăm tương đồng. Pipeline sử dụng cosine similarity gốc để quyết định fallback, còn RRF chỉ dùng để hợp nhất thứ hạng. Dashboard được điều chỉnh để không trình bày RRF như độ tin cậy của mô hình.

### Evaluation trước đây chưa phản ánh chất lượng thật

Phiên bản cũ sử dụng công thức từ vựng tự xây dựng và có thể cho điểm cao cho câu trả lời fallback. Tôi thay bằng RAGAS thật, đưa `expected_answer` vào trường `ground_truth`, giữ contexts thực tế và không tự gán điểm khi pipeline lỗi.

## 5. Kết quả và tự đánh giá

Phần việc đã tạo được luồng end-to-end từ retrieval đến giao diện, có hiển thị nguồn và có pipeline evaluation tái lập được. Điểm mạnh là cấu trúc module rõ ràng, tham số có thể điều chỉnh và báo cáo evaluation có dữ liệu chi tiết để phân tích. Hướng cải tiến tiếp theo là bổ sung hội thoại đa lượt thực sự, kiểm tra citation tự động và tối ưu thời gian khởi động model embedding.

Tôi đánh giá phần đóng góp đã đáp ứng vai trò được phân công và hỗ trợ nhóm trình bày cả kiến trúc, sản phẩm chatbot lẫn phương pháp đánh giá chất lượng RAG.

## 6. Hướng dẫn chạy phần phụ trách

```powershell
# Chạy chatbot
streamlit run app.py

# Chạy thử evaluation với 3 câu
python -m group_project.evaluation.eval_pipeline --limit 3

# Chạy evaluation đầy đủ 15 câu
python -m group_project.evaluation.eval_pipeline
```
