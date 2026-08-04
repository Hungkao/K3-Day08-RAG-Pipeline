# RAGAS Evaluation Results

Kết quả cũ đã được loại bỏ vì được tạo bởi bộ metric mô phỏng, không phải RAGAS thật và không sử dụng `expected_answer` làm ground truth.

Pipeline hiện tại sử dụng **RAGAS 0.1.21** với bốn metric bắt buộc:

- Faithfulness
- Answer Relevancy
- Context Recall
- Context Precision

Chạy evaluation đầy đủ từ thư mục gốc của dự án:

```powershell
python -m group_project.evaluation.eval_pipeline
```

Sau khi chạy thành công, script sẽ tự thay nội dung file này bằng bảng A/B thực tế và tạo thêm `results.json` chứa kết quả chi tiết của từng câu hỏi. Dashboard Streamlit chỉ hiển thị điểm khi `results.json` có trạng thái `complete`; trước đó dashboard sẽ hiển thị `Pending`.
