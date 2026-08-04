"""
Task 7 — Reranking Module.

Chọn 1 trong các phương pháp:
    - Cross-encoder reranker: Jina Reranker v2 (multilingual) hoặc Qwen3-Reranker
    - MMR (Maximal Marginal Relevance): tự implement
    - RRF (Reciprocal Rank Fusion): tự implement — khuyến nghị vì không cần API key

Nếu dùng MMR hoặc RRF, đảm bảo hiểu và giải thích được cơ chế.

Lưu ý quan trọng về RRF (sẽ dùng lại ở Task 9): điểm RRF fused CHỈ phụ thuộc thứ hạng,
không phải độ tương đồng thật. Top-1 sau khi fuse luôn xấp xỉ 1/(k+1) ≈ 0.0164 (k=60),
bất kể nội dung đó có thật sự liên quan đến câu hỏi hay không. Đừng dùng điểm RRF để
quyết định fallback ở Task 9 — xem ghi chú ở đó.
"""

from sentence_transformers import CrossEncoder

JINA_RERANK_MODEL = "jinaai/jina-reranker-v2-base-multilingual"
_cross_encoder_model: CrossEncoder | None = None


def _get_cross_encoder_model() -> CrossEncoder:
    global _cross_encoder_model

    if _cross_encoder_model is None:
        try:
            _cross_encoder_model = CrossEncoder(
                JINA_RERANK_MODEL,
                trust_remote_code=True,
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to load local reranker model "
                f"'{JINA_RERANK_MODEL}'. Make sure dependencies and model weights "
                "are available."
            ) from exc

    return _cross_encoder_model


def rerank_cross_encoder(
    query: str, candidates: list[dict], top_k: int = 5
) -> list[dict]:
    """
    Rerank candidates sử dụng cross-encoder model.

    Args:
        query: Câu truy vấn
        candidates: List of {'content': str, 'score': float, 'metadata': dict}
        top_k: Số lượng kết quả sau rerank

    Returns:
        List of top_k candidates, re-scored và sorted by rerank_score descending.
    """
    if top_k <= 0 or not candidates:
        return []

    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    try:
        documents = [candidate["content"] for candidate in candidates]
    except KeyError as exc:
        raise ValueError("Each candidate must contain a 'content' field") from exc

    if any(not isinstance(document, str) for document in documents):
        raise ValueError("Each candidate 'content' must be a string")

    model = _get_cross_encoder_model()
    pairs = [(query, document) for document in documents]

    try:
        scores = model.predict(pairs)
    except Exception as exc:
        raise RuntimeError("Local cross-encoder reranking failed") from exc

    reranked_candidates = [
        {**candidate, "score": float(score)}
        for candidate, score in zip(candidates, scores, strict=False)
    ]
    reranked_candidates.sort(key=lambda item: item["score"], reverse=True)
    return reranked_candidates[: min(top_k, len(reranked_candidates))]


def rerank_mmr(
    query_embedding: list[float],
    candidates: list[dict],
    top_k: int = 5,
    lambda_param: float = 0.7,
) -> list[dict]:
    """
    Maximal Marginal Relevance — chọn candidates vừa relevant vừa diverse.

    MMR = λ * sim(query, doc) - (1-λ) * max(sim(doc, selected_docs))

    Args:
        query_embedding: Vector embedding của query
        candidates: List of {'content': str, 'score': float, 'embedding': list, 'metadata': dict}
        top_k: Số lượng kết quả
        lambda_param: Trade-off giữa relevance (1.0) và diversity (0.0)

    Returns:
        List of top_k candidates selected by MMR.
    """
    # TODO: Implement MMR
    #
    # selected = []
    # remaining = list(range(len(candidates)))
    #
    # for _ in range(min(top_k, len(candidates))):
    #     best_idx = None
    #     best_score = float('-inf')
    #
    #     for idx in remaining:
    #         # Relevance to query
    #         relevance = cosine_sim(query_embedding, candidates[idx]["embedding"])
    #
    #         # Max similarity to already selected
    #         max_sim_to_selected = 0
    #         for sel_idx in selected:
    #             sim = cosine_sim(candidates[idx]["embedding"], candidates[sel_idx]["embedding"])
    #             max_sim_to_selected = max(max_sim_to_selected, sim)
    #
    #         # MMR score
    #         mmr_score = lambda_param * relevance - (1 - lambda_param) * max_sim_to_selected
    #
    #         if mmr_score > best_score:
    #             best_score = mmr_score
    #             best_idx = idx
    #
    #     selected.append(best_idx)
    #     remaining.remove(best_idx)
    #
    # return [candidates[i] for i in selected]
    raise NotImplementedError("Implement rerank_mmr")


def rerank_rrf(
    ranked_lists: list[list[dict]], top_k: int | None = 5, k: int = 60
) -> list[dict]:
    """
    Reciprocal Rank Fusion — gộp kết quả từ nhiều ranker.

    RRF(d) = Σ 1 / (k + rank_r(d))

    Args:
        ranked_lists: List of ranked result lists (mỗi list từ 1 ranker)
        top_k: Số lượng kết quả cuối cùng. Đặt lớn hơn output cuối nếu
            muốn dùng RRF như candidate pool trước khi rerank tiếp bằng Jina.
            Đặt None để trả về toàn bộ kết quả đã fuse.
        k: Smoothing constant (default=60, từ paper Cormack et al. 2009)

    Returns:
        List of fused candidates sorted by RRF score descending.
    """
    if not ranked_lists:
        return []
    if top_k is not None and top_k <= 0:
        return []
    if k < 0:
        raise ValueError("k must be greater than or equal to 0")

    rrf_scores: dict[str, float] = {}
    content_map: dict[str, dict] = {}
    first_seen: dict[str, tuple[int, int]] = {}

    for list_index, ranked_list in enumerate(ranked_lists):
        if not isinstance(ranked_list, list):
            raise ValueError("Each item in ranked_lists must be a list")

        # A document should appear once per ranker.  Ignore accidental duplicates
        # in the same list so they do not receive extra RRF credit.
        seen_in_list: set[str] = set()
        for rank, item in enumerate(ranked_list, start=1):
            if not isinstance(item, dict) or "content" not in item:
                raise ValueError("Each ranked item must be a dict with a 'content' field")

            content = item["content"]
            if not isinstance(content, str):
                raise ValueError("Each ranked item 'content' must be a string")
            if content in seen_in_list:
                continue
            seen_in_list.add(content)

            rrf_scores[content] = rrf_scores.get(content, 0.0) + 1.0 / (k + rank)
            if content not in content_map:
                content_map[content] = item
                first_seen[content] = (list_index, rank)

    ranked_contents = sorted(
        rrf_scores,
        key=lambda content: (-rrf_scores[content], first_seen[content]),
    )

    fused_results = [
        {**content_map[content], "score": rrf_scores[content]}
        for content in ranked_contents
    ]

    if top_k is None:
        return fused_results

    return fused_results[:top_k]


# =============================================================================
# Main rerank interface
# =============================================================================

def rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
    method: str = "rrf",
    ranked_lists: list[list[dict]] | None = None,
    rrf_pool_size: int | None = None,
    rrf_k: int = 60,
) -> list[dict]:
    """
    Unified reranking interface.

    Args:
        query: Câu truy vấn
        candidates: Danh sách candidates từ retrieval hoặc danh sách đã merge
        top_k: Số lượng kết quả sau rerank
        method: Phương pháp reranking
        ranked_lists: Các ranked list đầu vào nếu dùng RRF hoặc RRF + cross-encoder
        rrf_pool_size: Số lượng ứng viên giữ lại sau bước RRF trước khi đưa sang Jina.
            Nếu None thì mặc định dùng max(top_k * 2, top_k).
        rrf_k: Hằng số smoothing cho RRF.

    Returns:
        List of top_k reranked candidates.
    """
    if top_k <= 0:
        return []

    if method == "cross_encoder":
        return rerank_cross_encoder(query, candidates, top_k)
    elif method == "mmr":
        # Cần query_embedding - embed query trước
        raise NotImplementedError("Call rerank_mmr with query_embedding")
    elif method == "rrf":
        if ranked_lists is None:
            if candidates:
                ranked_lists = [candidates]
            else:
                return []
        return rerank_rrf(ranked_lists, top_k=top_k, k=rrf_k)
    elif method in {"rrf_cross_encoder", "cross_encoder_rrf", "hybrid"}:
        if ranked_lists is None:
            raise ValueError(
                "ranked_lists is required when combining RRF with cross_encoder"
            )

        pool_size = rrf_pool_size if rrf_pool_size is not None else max(top_k * 2, top_k)
        merged_candidates = rerank_rrf(ranked_lists, top_k=pool_size, k=rrf_k)
        return rerank_cross_encoder(query, merged_candidates, top_k)
    else:
        raise ValueError(f"Unknown rerank method: {method}")


if __name__ == "__main__":
    # Test with dummy data
    dense_candidates = [
        {"content": "Tuition fee payment schedule", "score": 0.8, "metadata": {}},
        {"content": "Scholarship eligibility requirements", "score": 0.6, "metadata": {}},
        {"content": "Library study room booking guide", "score": 0.5, "metadata": {}},
    ]
    sparse_candidates = [
        {"content": "Tuition fee payment schedule", "score": 12.0, "metadata": {}},
        {"content": "How to pay tuition fees online", "score": 9.0, "metadata": {}},
        {"content": "Library study room booking guide", "score": 7.0, "metadata": {}},
    ]
    results = rerank_rrf([dense_candidates, sparse_candidates], top_k=2)
    for r in results:
        print(f"[{r['score']:.3f}] {r['content']}")
