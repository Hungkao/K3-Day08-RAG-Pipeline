"""
Task 9 — Retrieval Pipeline Hoàn Chỉnh.

Kết hợp semantic search + lexical search + reranking + PageIndex fallback
thành một pipeline thống nhất.

Logic:
    1. Chạy semantic_search + lexical_search song song
    2. Merge kết quả (RRF hoặc weighted fusion)
    3. Rerank
    4. Nếu top result score < threshold → fallback sang PageIndex
    5. Return top_k results

⚠️ BẪY THƯỜNG GẶP — đọc kỹ trước khi code:
    Nếu bạn dùng điểm RRF đã fuse (Task 7) để so với score_threshold, bạn sẽ gặp bug
    thật: RRF max score luôn ≈ 1/(k+1) ≈ 0.0164 (k=60) BẤT KỂ nội dung có liên quan
    hay không. Nếu đặt threshold thấp (như 0.005) để "hợp" với thang điểm RRF, thực
    chất KHÔNG câu hỏi nào đủ thấp để trigger fallback nữa — kể cả query hoàn toàn vô
    nghĩa vẫn trả về kết quả "hybrid" (rác) thay vì fallback đúng như thiết kế.

    Cách sửa đúng: giữ điểm cosine similarity GỐC của semantic_search (trước khi qua
    RRF) làm căn cứ quyết định fallback, tách biệt khỏi điểm RRF dùng để sắp xếp kết
    quả cuối cùng. Calibrate threshold bằng cách tự đo: chạy vài câu hỏi chắc chắn
    liên quan và vài câu chắc chắn lạc đề/rác qua semantic_search, xem khoảng cách
    điểm số giữa hai nhóm rồi chọn ngưỡng nằm giữa.
"""

from .task5_semantic_search import semantic_search
from .task6_lexical_search import lexical_search
from .task7_reranking import rerank, rerank_rrf
from .task8_pageindex_vectorless import pageindex_search


# =============================================================================
# CONFIGURATION
# =============================================================================

# TODO: Calibrate threshold này bằng cách tự đo điểm cosine của semantic_search
# cho câu hỏi liên quan vs câu hỏi lạc đề (xem ghi chú ở trên) — ĐỪNG copy nguyên
# giá trị mẫu, mỗi corpus/embedding model sẽ cho khoảng điểm khác nhau.
SCORE_THRESHOLD = 0.3   # Nếu best score (cosine gốc) < threshold → fallback PageIndex
DEFAULT_TOP_K = 5
RERANK_METHOD = "rrf"


def _run_search_safely(search_fn, query: str, top_k: int, name: str) -> list[dict]:
    """Run an optional upstream retriever without failing the whole pipeline."""
    try:
        results = search_fn(query, top_k=top_k)
        return results if isinstance(results, list) else []
    except Exception as exc:
        # Tasks 5, 6 and 8 can be unavailable during incremental development.
        print(f"{name} unavailable: {exc}")
        return []


def _best_dense_score(dense_results: list[dict]) -> float | None:
    """Return the original cosine score of the best dense result, if valid."""
    if not dense_results:
        return None
    try:
        return float(dense_results[0]["score"])
    except (KeyError, TypeError, ValueError):
        return None


def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    score_threshold: float = SCORE_THRESHOLD,
    use_reranking: bool = True,
) -> list[dict]:
    """
    Retrieval pipeline hoàn chỉnh với fallback logic.

    Pipeline:
        Query
          ├→ Semantic Search → dense_results (giữ điểm cosine gốc)
          ├→ Lexical Search  → sparse_results
          │
          ├→ Merge (RRF) → merged_results
          ├→ Rerank → reranked_results
          │
          └→ If dense_results[0]["score"] < threshold:
                └→ PageIndex Vectorless → fallback_results

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả cuối cùng
        score_threshold: Ngưỡng điểm cosine gốc tối thiểu (KHÔNG phải điểm RRF)
        use_reranking: Có áp dụng reranking hay không

    Returns:
        List of {
            'content': str,
            'score': float,
            'metadata': dict,
            'source': str  # 'hybrid' hoặc 'pageindex'
        }
    """
    if not isinstance(query, str) or not query.strip() or top_k <= 0:
        return []
    if score_threshold < 0:
        raise ValueError("score_threshold must be non-negative")

    # Keep a larger candidate pool for the second-stage reranker. RRF is only
    # used to fuse rankings; its score is not a semantic relevance score.
    candidate_pool_size = max(top_k * 2, top_k)
    dense_results = _run_search_safely(
        semantic_search, query, candidate_pool_size, "Semantic search"
    )
    sparse_results = _run_search_safely(
        lexical_search, query, candidate_pool_size, "Lexical search"
    )

    merged = rerank_rrf([dense_results, sparse_results], top_k=candidate_pool_size)
    hybrid_results = [{**item, "source": "hybrid"} for item in merged]

    final_results = hybrid_results[:top_k]
    if use_reranking and hybrid_results:
        try:
            final_results = rerank(
                query,
                hybrid_results,
                top_k=top_k,
                method=RERANK_METHOD,
            )
            final_results = [{**item, "source": "hybrid"} for item in final_results]
        except Exception as exc:
            # Missing local model weights should not make ordinary retrieval fail.
            print(f"Reranking unavailable; using RRF results: {exc}")

    # Deliberately use raw dense cosine similarity, never the RRF fused score.
    # With no usable dense result there is not enough local evidence either.
    best_score = _best_dense_score(dense_results)
    if best_score is None or best_score < score_threshold:
        score_label = "no dense result" if best_score is None else f"{best_score:.3f}"
        print(
            f"Semantic best score ({score_label}) is below threshold "
            f"({score_threshold:.3f}); trying PageIndex fallback."
        )
        fallback_results = _run_search_safely(
            pageindex_search, query, top_k, "PageIndex fallback"
        )
        if fallback_results:
            return [{**item, "source": "pageindex"} for item in fallback_results[:top_k]]

    return final_results[:top_k]


if __name__ == "__main__":
    test_queries = [
        "What is the tuition fee at RMIT Vietnam?",
        "How do I book a library study room?",
        "What scholarships are available for international students?",
        "xyzabc123nonsense",  # Query không có kết quả → test fallback
    ]

    for q in test_queries:
        print(f"\nQuery: {q}")
        print("-" * 60)
        results = retrieve(q, top_k=3)
        for i, r in enumerate(results, 1):
            print(f"  {i}. [{r['score']:.3f}] [{r['source']}] {r['content'][:80]}...")
