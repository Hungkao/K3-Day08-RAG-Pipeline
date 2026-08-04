"""
Task 10 — Generation Có Citation.

Hướng dẫn:
    1. Chọn top_k, top_p phù hợp (giải thích lý do)
    2. Sắp xếp lại chunks sau reranking để tránh "lost in the middle"
    3. Inject context vào prompt
    4. Yêu cầu LLM trả lời có citation
    5. Nếu không đủ evidence → "I cannot verify this information"

Gợi ý LLM: OpenRouter có nhiều model gắn hậu tố ":free" không tính phí — xem
https://openrouter.ai/models?max_price=0 — phù hợp nếu chưa có credit trả phí.
Base URL: "https://openrouter.ai/api/v1", dùng chung interface với OpenAI SDK.
"""

import os
from dotenv import load_dotenv

load_dotenv()

from .task9_retrieval_pipeline import retrieve


# =============================================================================
# CONFIGURATION — Giải thích lựa chọn
# =============================================================================

# top_k: Số chunks đưa vào context
# Chọn 5 vì: đủ evidence mà không quá dài gây lost in the middle
TOP_K = 5

# top_p (nucleus sampling): Xác suất tích luỹ cho token generation
# Chọn 0.9 vì: đủ diverse nhưng không quá random
TOP_P = 0.9

# temperature: Độ ngẫu nhiên của output
# Chọn 0.3 vì: RAG cần factual, ít sáng tạo
TEMPERATURE = 0.3

# Default model IDs for each provider.
DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o-mini"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


# =============================================================================
# SYSTEM PROMPT
# =============================================================================

SYSTEM_PROMPT = """Bạn là trợ lý trả lời câu hỏi về dịch vụ và chính sách đại học
(học phí, học bổng, ký túc xá, thư viện, đăng ký học phần).

Quy tắc bắt buộc:
1. Chỉ sử dụng thông tin từ context được cung cấp — KHÔNG bịa đặt
2. Mỗi khẳng định phải có trích dẫn ngay sau, ví dụ: [Tuition Fees, 2026]
3. Nếu context không đủ thông tin → trả lời: "Tôi không thể xác minh thông tin này từ nguồn hiện có"
4. Trả lời bằng tiếng Việt, có cấu trúc rõ ràng theo đoạn văn
5. Không suy luận hay mở rộng ngoài những gì được nêu trong context"""


# =============================================================================
# DOCUMENT REORDERING (tránh lost in the middle)
# =============================================================================

def reorder_for_llm(chunks: list[dict]) -> list[dict]:
    """
    Sắp xếp chunks để tránh "lost in the middle" effect.

    LLM nhớ tốt thông tin ở ĐẦU và CUỐI prompt, quên thông tin ở GIỮA.
    Strategy: đặt chunks quan trọng nhất ở đầu và cuối, kém quan trọng ở giữa.

    Input order (by score):  [1, 2, 3, 4, 5]
    Output order:            [1, 3, 5, 4, 2]
    (best first, worst in middle, second-best last)

    Args:
        chunks: List sorted by score descending (from retrieval)

    Returns:
        List reordered để maximize LLM attention.
    """
    if len(chunks) <= 2:
        return chunks

    front = chunks[::2]   # index 0, 2, 4 -> đặt ở đầu
    back = chunks[1::2]   # index 1, 3    -> đặt ở cuối (reversed)
    return front + back[::-1]


# =============================================================================
# CONTEXT FORMATTING
# =============================================================================

def format_context(chunks: list[dict]) -> str:
    """
    Format chunks thành context string cho prompt.
    Mỗi chunk có label source để LLM có thể cite.

    Args:
        chunks: List of {'content': str, 'metadata': dict, 'score': float}

    Returns:
        Formatted context string.
    """
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        metadata = chunk.get("metadata", {})
        source = metadata.get("source", f"Source {i}")
        doc_type = metadata.get("type", "unknown")
        context_parts.append(
            f"[Document {i} | Source: {source} | Type: {doc_type}]\n"
            f"{chunk.get('content', '')}"
        )
    return "\n---\n".join(context_parts)


def _build_llm_client() -> tuple[object, str, str]:
    """Create the LLM client and pick a model that matches the provider."""
    from openai import OpenAI

    api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing API key: set OPENROUTER_API_KEY, OPENAI_API_KEY or GEMINI_API_KEY.")

    model_override = os.getenv("LLM_MODEL")
    uses_openrouter = bool(os.getenv("OPENROUTER_API_KEY") or (os.getenv("OPENAI_API_KEY") and os.getenv("OPENAI_API_KEY").startswith("sk-or-")))
    uses_gemini = bool(os.getenv("GEMINI_API_KEY") and not os.getenv("OPENAI_API_KEY") and not os.getenv("OPENROUTER_API_KEY"))

    if uses_openrouter:
        client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
        model = model_override or os.getenv("OPENROUTER_MODEL") or DEFAULT_OPENROUTER_MODEL
        provider = "openrouter"
    elif uses_gemini:
        client = OpenAI(api_key=api_key, base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
        model = model_override or "gemini-1.5-flash"
        provider = "gemini"
    else:
        client = OpenAI(api_key=api_key)
        model = model_override or os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
        provider = "openai"

    return client, model, provider


# =============================================================================
# GENERATION
# =============================================================================

def generate_with_citation(
    query: str,
    top_k: int = TOP_K,
    temperature: float = TEMPERATURE,
    score_threshold: float = None,
    use_reranking: bool = True,
) -> dict:
    """
    End-to-end RAG generation có citation.

    Pipeline:
        1. Retrieve relevant chunks
        2. Reorder để tránh lost in the middle
        3. Format context với source labels
        4. Build prompt (system + context + query)
        5. Call LLM
        6. Return answer + sources

    Args:
        query: Câu hỏi của user
        top_k: Số lượng chunks
        temperature: Độ ngẫu nhiên LLM
        score_threshold: Ngưỡng Cosine similarity trigger fallback
        use_reranking: Có bật RRF Reranking hay không

    Returns:
        {
            'answer': str,           # Câu trả lời có citation
            'sources': list[dict],   # Các chunks đã dùng
            'retrieval_source': str  # 'hybrid' hoặc 'pageindex'
        }
    """
    try:
        # Step 1: Retrieve với các tham số tinh chỉnh
        retrieve_kwargs = {"top_k": top_k, "use_reranking": use_reranking}
        if score_threshold is not None:
            retrieve_kwargs["score_threshold"] = score_threshold

        chunks = retrieve(query, **retrieve_kwargs)

        # Step 2: Reorder
        reordered = reorder_for_llm(chunks)

        # Step 3: Format context
        context = format_context(reordered)

        # Step 4: Build prompt
        user_message = f"Context:\n{context}\n\n---\n\nQuestion: {query}"

        # Step 5: Call LLM
        try:
            client, model, provider = _build_llm_client()
        except RuntimeError as exc:
            return {
                "answer": f"Tôi không thể xác minh thông tin này từ nguồn hiện có ({exc}).",
                "sources": chunks if 'chunks' in locals() and isinstance(chunks, list) else [],
                "retrieval_source": chunks[0].get("source", "hybrid") if ('chunks' in locals() and isinstance(chunks, list) and chunks) else "none"
            }

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message}
            ],
            temperature=temperature,
            top_p=TOP_P,
        )

        answer = response.choices[0].message.content

        # Step 6: Return
        retrieval_source = chunks[0].get("source", "hybrid") if (isinstance(chunks, list) and chunks) else "none"
        return {
            "answer": answer,
            "sources": chunks if isinstance(chunks, list) else [],
            "retrieval_source": retrieval_source
        }
    except Exception as e:
        return {
            "answer": f"Tôi không thể xác minh thông tin này từ nguồn hiện có (Lỗi: {e})",
            "sources": [],
            "retrieval_source": "none"
        }


if __name__ == "__main__":
    test_queries = [
        "Học phí tại RMIT Vietnam là bao nhiêu?",
        "Làm sao để đặt phòng học nhóm ở thư viện?",
        "Sinh viên quốc tế có những học bổng nào?",
    ]

    for q in test_queries:
        print(f"\n{'='*70}")
        print(f"Q: {q}")
        print("=" * 70)
        result = generate_with_citation(q)
        print(f"\nA: {result['answer']}")
        print(f"\n[Sources: {len(result['sources'])} chunks | via {result['retrieval_source']}]")
