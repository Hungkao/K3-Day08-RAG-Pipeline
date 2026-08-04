"""
Task 6 — Lexical Search Module (BM25).

Mặc định sử dụng BM25.
BM25 (Best Matching 25) là thuật toán tìm kiếm từ khóa thuộc lớp Sparse Retrieval.
"""

from pathlib import Path
from rank_bm25 import BM25Okapi
from .task4_chunking_indexing import load_documents, chunk_documents

_corpus_cache = None
_bm25_cache = None


def _init_corpus_and_bm25():
    global _corpus_cache, _bm25_cache
    if _corpus_cache is None:
        docs = load_documents()
        _corpus_cache = chunk_documents(docs)
        if _corpus_cache:
            tokenized_corpus = [doc["content"].lower().split() for doc in _corpus_cache]
            _bm25_cache = BM25Okapi(tokenized_corpus)
        else:
            _bm25_cache = None
    return _corpus_cache, _bm25_cache


def build_bm25_index(corpus: list[dict]):
    """
    Xây dựng BM25 index từ corpus.

    Args:
        corpus: List of {'content': str, 'metadata': dict}
    """
    tokenized_corpus = [doc["content"].lower().split() for doc in corpus]
    return BM25Okapi(tokenized_corpus)


def lexical_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Tìm kiếm từ khóa sử dụng BM25.

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,
            'score': float,      # BM25 score
            'metadata': dict
        }
        Sorted by score descending.
    """
    corpus, bm25 = _init_corpus_and_bm25()
    if not corpus or not bm25:
        return []

    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)

    indexed_scores = [(idx, float(score)) for idx, score in enumerate(scores)]
    indexed_scores.sort(key=lambda x: x[1], reverse=True)

    results = []
    for idx, score in indexed_scores[:top_k]:
        results.append({
            "content": corpus[idx]["content"],
            "score": round(score, 4),
            "metadata": corpus[idx].get("metadata", {})
        })

    return results


if __name__ == "__main__":
    results = lexical_search("tuition fee payment methods", top_k=5)
    print(f"Retrieved {len(results)} results:")
    for r in results:
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")

