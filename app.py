"""
RAG Chatbot — University Services (Ultra-Premium Expert Gemini-Style Edition)
Streamlit app kết nối RAG Retrieval (Task 9), Generation (Task 10) và Dashboard RAGAS Evaluation Benchmark.

Chạy:
    streamlit run app.py
"""

import json
import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Thêm project root vào sys.path để import các task từ src/
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))
EVALUATION_RESULTS_PATH = PROJECT_ROOT / "group_project" / "evaluation" / "results.json"
PAGEINDEX_IDS_PATH = PROJECT_ROOT / "data" / "pageindex_doc_ids.json"


def _usable_secret(value: str | None) -> bool:
    """Return True only for a non-empty, non-placeholder credential."""
    if not value:
        return False
    lowered = value.strip().lower()
    return bool(lowered) and not any(
        marker in lowered for marker in ("...", "your_", "replace", "placeholder")
    )


def _load_evaluation_results() -> dict:
    """Load generated RAGAS results; never invent dashboard metrics."""
    if not EVALUATION_RESULTS_PATH.exists():
        return {}
    try:
        payload = json.loads(EVALUATION_RESULTS_PATH.read_text(encoding="utf-8"))
        return payload if payload.get("status") == "complete" else {}
    except (OSError, json.JSONDecodeError, AttributeError):
        return {}


def _metric_text(value) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "N/A"


evaluation_results = _load_evaluation_results()
api_connected = _usable_secret(os.getenv("OPENAI_API_KEY")) or _usable_secret(
    os.getenv("OPENROUTER_API_KEY")
)
pageindex_ready = _usable_secret(os.getenv("PAGEINDEX_API_KEY")) and PAGEINDEX_IDS_PATH.exists()
hybrid_average = (
    evaluation_results.get("configs", {})
    .get("hybrid_rerank", {})
    .get("averages", {})
    .get("average")
)

# =============================================================================
# PAGE CONFIG & MODERN GLASSMORPHISM CUSTOM CSS
# =============================================================================

st.set_page_config(
    page_title="University Services AI Intelligence Hub",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS nâng cao đồng bộ màu Indigo, Gemini-Style Chat Bubbles & Auto-scroll Container
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
    }

    /* Ghi đè Streamlit Theme Colors sang Indigo #6366f1 */
    .stSlider [data-baseweb="slider"] div {
        background-color: #6366f1 !important;
    }
    .stCheckbox [data-baseweb="checkbox"] div {
        background-color: #6366f1 !important;
    }
    div[data-baseweb="tab-list"] button[aria-selected="true"] {
        border-bottom-color: #6366f1 !important;
        color: #818cf8 !important;
    }

    /* Hero Banner Header — Real Glassmorphism Compact */
    .hero-container {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.15) 0%, rgba(139, 92, 246, 0.15) 100%);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 16px;
        padding: 16px 24px;
        margin-bottom: 12px;
        box-shadow: 0 8px 24px 0 rgba(0, 0, 0, 0.3);
    }

    .hero-badge {
        display: inline-block;
        background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        font-weight: 700;
        font-size: 0.7rem;
        padding: 3px 12px;
        border-radius: 16px;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 6px;
        box-shadow: 0 3px 10px rgba(99, 102, 241, 0.4);
    }

    .hero-title {
        font-size: 1.8rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0;
        line-height: 1.2;
    }

    .hero-subtitle {
        color: #94a3b8;
        font-size: 0.92rem;
        margin-top: 4px;
    }

    /* Status Bar Cards — Enhanced Glassmorphism Compact */
    .status-card {
        background: rgba(30, 41, 59, 0.55);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 12px;
        padding: 8px 12px;
        text-align: center;
        transition: all 0.3s ease;
    }
    .status-card:hover {
        transform: translateY(-2px);
        border-color: rgba(99, 102, 241, 0.5);
        box-shadow: 0 6px 18px rgba(99, 102, 241, 0.25);
    }
    .status-card .val {
        font-size: 0.95rem;
        font-weight: 700;
        color: #f8fafc;
    }
    .status-card .lbl {
        font-size: 0.68rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }

    /* Native Chat Message — Alignment at the bottom sát đuôi bong bóng */
    div[data-testid="stChatMessage"] {
        background-color: transparent !important;
        padding: 4px 8px !important;
        align-items: flex-end !important; /* Ép cả Avatar User và Bot nằm sát đáy */
    }

    /* Đẩy Avatar User sang bên PHẢI và sát đáy đuôi bong bóng */
    div[data-testid="stChatMessage"]:has(div[aria-label="Chat message from user"]) {
        flex-direction: row-reverse !important;
    }
    div[data-testid="stChatMessage"]:has(div[aria-label="Chat message from user"]) div[data-testid="stChatMessageAvatar"] {
        margin-left: 10px !important;
        margin-right: 0px !important;
    }

    /* Căn khoảng cách Avatar Bot bên TRÁI sát đáy */
    div[data-testid="stChatMessage"]:has(div[aria-label="Chat message from assistant"]) div[data-testid="stChatMessageAvatar"] {
        margin-right: 10px !important;
        margin-left: 0px !important;
    }

    /* Bong bóng Chat User — Indigo Deep vuốt nhọn góc phải dưới */
    div[data-testid="stChatMessage"]:has(div[aria-label="Chat message from user"]) div[data-testid="stMarkdownContainer"] {
        background-color: #6366f1 !important;
        color: #ffffff !important;
        padding: 10px 16px !important;
        border-radius: 18px 18px 4px 18px !important;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35) !important;
    }

    /* Bong bóng Chat Assistant — Slate Dark Kính mờ vuốt nhọn góc trái dưới */
    div[data-testid="stChatMessage"]:has(div[aria-label="Chat message from assistant"]) div[data-testid="stMarkdownContainer"] {
        background-color: rgba(30, 41, 59, 0.8) !important;
        color: #f8fafc !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        padding: 12px 18px !important;
        border-radius: 18px 18px 18px 4px !important;
        backdrop-filter: blur(12px) !important;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25) !important;
    }

    /* Source Card Styling */
    .source-card {
        background: rgba(30, 41, 59, 0.70);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 12px 16px;
        margin-bottom: 10px;
        transition: all 0.25s ease-in-out;
    }

    .source-card:hover {
        border-color: rgba(99, 102, 241, 0.55);
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
    }

    .badge-score {
        background: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
    }

    .badge-type {
        background: rgba(99, 102, 241, 0.15);
        color: #818cf8;
        border: 1px solid rgba(99, 102, 241, 0.3);
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
    }

    .badge-hybrid {
        background: rgba(139, 92, 246, 0.2);
        color: #c084fc;
        border: 1px solid rgba(139, 92, 246, 0.4);
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    .badge-pageindex {
        background: rgba(16, 185, 129, 0.2);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.4);
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    /* Progress Match Bar */
    .progress-bar-bg {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 4px;
        height: 6px;
        width: 100%;
        margin-top: 8px;
        overflow: hidden;
    }
    .progress-bar-fill {
        background: linear-gradient(90deg, #10b981 0%, #6366f1 100%);
        height: 100%;
        border-radius: 4px;
    }

    /* Action Buttons Hover & Glow Effects */
    div.stButton > button {
        background: rgba(30, 41, 59, 0.75);
        backdrop-filter: blur(10px);
        color: #e2e8f0;
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        text-align: left;
        transition: all 0.25s ease-in-out;
        padding: 8px 12px;
    }

    div.stButton > button:hover {
        background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 100%);
        color: #ffffff;
        border-color: rgba(139, 92, 246, 0.6);
        transform: translateY(-2px);
        box-shadow: 0 6px 18px rgba(99, 102, 241, 0.45);
    }

    /* Chat Input Border Glow */
    div[data-testid="stChatInput"] {
        border-radius: 16px;
        border: 1px solid rgba(99, 102, 241, 0.4) !important;
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.2);
        transition: all 0.3s ease;
    }
    div[data-testid="stChatInput"]:focus-within {
        border-color: #8b5cf6 !important;
        box-shadow: 0 6px 24px rgba(139, 92, 246, 0.45) !important;
    }

    /* Recommendation Box */
    .rec-box {
        background: rgba(30, 41, 59, 0.6);
        border-left: 4px solid #6366f1;
        padding: 16px;
        border-radius: 0 12px 12px 0;
        margin-bottom: 16px;
    }

    /* Expander Header */
    .streamlit-expanderHeader {
        background: rgba(30, 41, 59, 0.5) !important;
        border-radius: 8px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# HERO HEADER BANNER & SYSTEM STATUS BAR
# =============================================================================

st.markdown(
    """
    <div class="hero-container">
        <span class="hero-badge">🤖 RAG Enterprise Intelligence v2.0</span>
        <h1 class="hero-title">University Services AI Intelligence Hub</h1>
        <p class="hero-subtitle">Trợ lý AI tra cứu chính xác quy định Học phí, Học bổng, Chỗ ở & Dịch vụ sinh viên</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# System Status Bar (4 Metric Cards — derived from real configuration/results)
col1, col2, col3, col4 = st.columns(4)
with col1:
    api_label = "🟢 Connected" if api_connected else "🟠 Not configured"
    api_color = "#10b981" if api_connected else "#f59e0b"
    st.markdown(
        f"""
        <div class="status-card">
            <div class="lbl">API Status</div>
            <div class="val" style="color: {api_color};">{api_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        """
        <div class="status-card">
            <div class="lbl">Retrieval Mode</div>
            <div class="val" style="color: #818cf8;">⚡ Hybrid (bge-m3+BM25)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col3:
    pageindex_label = "🛡️ PageIndex Ready" if pageindex_ready else "⚠️ PageIndex Offline"
    pageindex_color = "#34d399" if pageindex_ready else "#f59e0b"
    st.markdown(
        f"""
        <div class="status-card">
            <div class="lbl">Fallback Protection</div>
            <div class="val" style="color: {pageindex_color};">{pageindex_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col4:
    ragas_label = f"📊 {_metric_text(hybrid_average)}" if hybrid_average is not None else "⏳ Pending"
    st.markdown(
        f"""
        <div class="status-card">
            <div class="lbl">RAGAS Benchmark</div>
            <div class="val" style="color: #c084fc;">{ragas_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# =============================================================================
# SESSION STATE INITIALIZATION (Default Welcome Message from Bot)
# =============================================================================

if "messages" not in st.session_state or not st.session_state.messages:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "👋 **Xin chào! Tôi là Trợ lý AI Tra cứu Dịch vụ & Chính sách Sinh viên.**\n\nBạn cần tôi hỗ trợ thông tin gì về **Học phí, Học bổng, Ký túc xá** hay **Đăng ký học phần** hôm nay? Hãy chọn các chủ đề mẫu ở thanh bên trái hoặc nhập trực tiếp câu hỏi nhé!",
            "sources": [],
            "retrieval_source": "none",
        }
    ]

if "pending_query" not in st.session_state:
    st.session_state.pending_query = None

# =============================================================================
# SIDEBAR — CATEGORY ACTION CHIPS, ADVANCED EXPANDER & ACTIONS
# =============================================================================

with st.sidebar:
    st.markdown("### 🎓 **Dịch vụ & Chính sách**")
    st.caption("Chọn nhanh câu hỏi mẫu theo chủ đề:")

    categories = [
        ("🌐 Trao đổi Sinh viên", "Điều kiện GPA và IELTS để tham gia Global Student Exchange Program là gì?"),
        ("📚 Thư viện Mở 24/7", "Quy định ra vào và các dịch vụ tại Thư viện trong thời gian mở 24/7?"),
        ("💼 Ngày hội Việc làm 2025", "Hội chợ việc làm Career Fair 2025 diễn ra khi nào và gồm những hoạt động gì?"),
        ("🏥 Y tế & Tư vấn Tâm lý", "Trung tâm Chăm sóc Sức khỏe Sinh viên ở đâu và cung cấp các dịch vụ gì?"),
        ("🎉 Tuần lễ Định hướng", "Các hoạt động chính trong Tuần lễ Định hướng Orientation Week gồm những gì?"),
    ]


    for label, query_text in categories:
        if st.button(label, use_container_width=True, key=f"cat_{label}"):
            st.session_state["pending_query"] = query_text

    st.divider()

    # Progressive Disclosure: Ẩn các cấu hình nâng cao trong Expander để không gây rối sinh viên
    with st.expander("⚙️ **Advanced RAG Engine Settings**", expanded=False):
        top_k = st.slider("Số lượng Chunks (top_k)", 3, 10, 5)
        score_threshold = st.slider("Ngưỡng Cosine Fallback (score_threshold)", 0.10, 0.90, 0.30, step=0.05)
        temperature = st.slider("Độ ngẫu nhiên LLM (temperature)", 0.0, 1.0, 0.30, step=0.05)
        use_reranking = st.toggle("Bật RRF Reranking", value=True)

    st.divider()
    st.markdown("### 🛠️ **Thao tác Hội thoại**")
    col_clear, col_export = st.columns(2)
    with col_clear:
        if st.button("🗑️ Xóa Chat", use_container_width=True):
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": "👋 **Xin chào! Tôi là Trợ lý AI Tra cứu Dịch vụ & Chính sách Sinh viên.**\n\nBạn cần tôi hỗ trợ thông tin gì về **Học phí, Học bổng, Ký túc xá** hay **Đăng ký học phần** hôm nay?",
                    "sources": [],
                    "retrieval_source": "none",
                }
            ]
            st.rerun()

    with col_export:
        chat_json = json.dumps(st.session_state.messages, ensure_ascii=False, indent=2)
        st.download_button(
            label="📥 Tải Log",
            data=chat_json,
            file_name="chat_history.json",
            mime="application/json",
            use_container_width=True,
        )

    st.divider()
    st.markdown("### 🤖 **Active Model**")
    st.caption("`OpenAI / OpenRouter - GPT-4o-mini`")

# =============================================================================
# TABS LAYOUT: DUAL TABS (TAB 1: CHATBOT LIVE | TAB 2: RAGAS EVALUATION DASHBOARD)
# =============================================================================

tab_chat, tab_eval = st.tabs(["💬 AI Chatbot Live Demo", "📊 RAGAS Evaluation Benchmark"])

# -----------------------------------------------------------------------------
# TAB 1: AI CHATBOT LIVE DEMO (Zero-Scroll Compact Layout)
# -----------------------------------------------------------------------------
with tab_chat:

    # Khung Chat Cố Định 380px Tự Động Cuộn (Vừa khít 100vh màn hình, không cần cuộn trang)
    chat_container = st.container(height=380)

    with chat_container:
        # Display Chat History với Custom Avatars căn sát đáy
        for msg in st.session_state.messages:
            avatar_icon = "🎓" if msg["role"] == "user" else "🤖"
            with st.chat_message(msg["role"], avatar=avatar_icon):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and "sources" in msg and msg["sources"]:
                    source_engine = msg.get("retrieval_source", "hybrid")
                    badge_class = "badge-pageindex" if source_engine == "pageindex" else "badge-hybrid"
                    badge_label = "⚡ HYBRID RERANKED" if source_engine == "hybrid" else "🔍 PAGEINDEX FALLBACK"

                    with st.expander(f"📚 Nguồn tham khảo trích dẫn ({len(msg['sources'])} chunks)"):
                        st.markdown(f'<span class="{badge_class}">{badge_label}</span>', unsafe_allow_html=True)
                        st.markdown("<br>", unsafe_allow_html=True)
                        for i, src in enumerate(msg["sources"], 1):
                            meta = src.get("metadata", {})
                            source_name = meta.get("source", "Unknown")
                            doc_type = meta.get("type", "unknown")
                            score = src.get("score", 0)
                            score_label = f"RRF: {score:.4f}" if source_engine == "hybrid" else f"Rank: {score:.4f}"
                            bar_pct = min(100.0, max(5.0, score * 100))

                            st.markdown(
                                f"""
                                <div class="source-card">
                                    <div>
                                        <strong>[{i}] {source_name}</strong>
                                        &nbsp;<span class="badge-type">{doc_type}</span>
                                    &nbsp;<span class="badge-score">{score_label}</span>
                                    </div>
                                    <div class="progress-bar-bg">
                                        <div class="progress-bar-fill" style="width: {bar_pct}%;"></div>
                                    </div>
                                    <p style="color: #cbd5e1; font-size: 0.9rem; margin-top: 8px;">{src.get('content', '')[:300]}...</p>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

    # Query Input Handling
    user_input = st.chat_input("Nhập câu hỏi của bạn về quy chế, học phí, học bổng đại học...")
    query = user_input or st.session_state.pending_query

    if query:
        st.session_state.pending_query = None

        # User message bubble với avatar Sinh viên 🎓 bên phải sát đáy
        st.session_state.messages.append({"role": "user", "content": query})

        # Assistant message generation trong chat_container
        with chat_container:
            with st.chat_message("user", avatar="🎓"):
                st.markdown(query)

            with st.chat_message("assistant", avatar="🤖"):
                with st.spinner("🧠 AI đang tổng hợp chính sách từ hàng ngàn tài liệu..."):
                    try:
                        from src.task10_generation import generate_with_citation

                        response = generate_with_citation(
                            query,
                            top_k=top_k,
                            temperature=temperature,
                            score_threshold=score_threshold,
                            use_reranking=use_reranking,
                        )
                        answer = response.get("answer", "Chưa thể trả lời.")
                        sources = response.get("sources", [])
                        retrieval_source = response.get("retrieval_source", "hybrid")

                    except NotImplementedError:
                        answer = "⚠️ **Task 10 chưa được implement.** Hãy hoàn thiện `src/task10_generation.py`!"
                        sources = []
                        retrieval_source = "none"
                    except Exception as e:
                        answer = f"Tôi không thể xác minh thông tin này từ nguồn hiện có (Hệ thống đang quá tải hoặc hết hạn API key. Vui lòng thử lại sau)."
                        sources = []
                        retrieval_source = "none"

                    st.markdown(answer)

                    if sources:
                        badge_class = "badge-pageindex" if retrieval_source == "pageindex" else "badge-hybrid"
                        badge_label = "⚡ HYBRID RERANKED" if retrieval_source == "hybrid" else "🔍 PAGEINDEX FALLBACK"

                        with st.expander(f"📚 Nguồn tham khảo trích dẫn ({len(sources)} chunks)"):
                            st.markdown(f'<span class="{badge_class}">{badge_label}</span>', unsafe_allow_html=True)
                            st.markdown("<br>", unsafe_allow_html=True)
                            for i, src in enumerate(sources, 1):
                                meta = src.get("metadata", {})
                                source_name = meta.get("source", "Unknown")
                                doc_type = meta.get("type", "unknown")
                                score = src.get("score", 0)
                                score_label = f"RRF: {score:.4f}" if retrieval_source == "hybrid" else f"Rank: {score:.4f}"
                                bar_pct = min(100.0, max(5.0, score * 100))

                                st.markdown(
                                    f"""
                                    <div class="source-card">
                                        <div>
                                            <strong>[{i}] {source_name}</strong>
                                            &nbsp;<span class="badge-type">{doc_type}</span>
                                        &nbsp;<span class="badge-score">{score_label}</span>
                                        </div>
                                        <div class="progress-bar-bg">
                                            <div class="progress-bar-fill" style="width: {bar_pct}%;"></div>
                                        </div>
                                        <p style="color: #cbd5e1; font-size: 0.9rem; margin-top: 8px;">{src.get('content', '')[:300]}...</p>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )

        # Save assistant response to memory
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "retrieval_source": retrieval_source,
        })
        st.rerun()


# -----------------------------------------------------------------------------
# TAB 2: RAGAS EVALUATION BENCHMARK DASHBOARD
# -----------------------------------------------------------------------------
with tab_eval:
    st.markdown("## 📊 **RAGAS Evaluation & A/B Testing Benchmark**")
    if not evaluation_results:
        st.warning(
            "Chưa có kết quả RAGAS hợp lệ. Dashboard không hiển thị số liệu mẫu "
            "hoặc số liệu hard-code."
        )
        st.code("python -m group_project.evaluation.eval_pipeline", language="powershell")
        st.caption(
            "Sau khi evaluation hoàn tất, script sẽ tạo `results.json`; "
            "tải lại trang để xem dashboard A/B."
        )
    else:
        config_a = evaluation_results["configs"]["dense_only"]
        config_b = evaluation_results["configs"]["hybrid_rerank"]
        deltas = evaluation_results.get("delta", {})
        avg_a = config_a["averages"]
        avg_b = config_b["averages"]

        st.caption(
            f"RAGAS trên {evaluation_results.get('dataset_size', 0)} Golden Q&A · "
            f"Generated: {evaluation_results.get('generated_at', 'N/A')}"
        )

        metric_specs = [
            ("Faithfulness", "faithfulness"),
            ("Answer Relevancy", "answer_relevancy"),
            ("Context Recall", "context_recall"),
            ("Context Precision", "context_precision"),
            ("Average Overall", "average"),
        ]
        metric_columns = st.columns(5)
        for column, (label, key) in zip(metric_columns, metric_specs):
            with column:
                delta_value = deltas.get(key)
                delta_text = (
                    f"{float(delta_value):+.4f} vs Dense"
                    if delta_value is not None
                    else None
                )
                st.metric(label=label, value=_metric_text(avg_b.get(key)), delta=delta_text)

        st.divider()
        st.subheader("📈 **Bảng so sánh A/B chi tiết**")
        ab_data = []
        for label, key in metric_specs:
            delta_value = deltas.get(key)
            ab_data.append(
                {
                    "Metric": label,
                    "Config A (Dense-only)": _metric_text(avg_a.get(key)),
                    "Config B (Hybrid + RRF)": _metric_text(avg_b.get(key)),
                    "Δ (B - A)": (
                        f"{float(delta_value):+.4f}" if delta_value is not None else "N/A"
                    ),
                }
            )
        st.table(ab_data)

        st.divider()
        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("⚠️ **Bottom 3 Worst Performers**")
            scored_rows = []
            for row in config_b.get("rows", []):
                row_scores = [
                    row.get(key)
                    for _, key in metric_specs[:-1]
                    if row.get(key) is not None
                ]
                row_average = sum(row_scores) / len(row_scores) if row_scores else 1.0
                weakest_key = min(
                    (key for _, key in metric_specs[:-1] if row.get(key) is not None),
                    key=lambda key: row[key],
                    default="N/A",
                )
                scored_rows.append((row_average, row, weakest_key))

            worst_data = []
            for index, (_, row, weakest_key) in enumerate(
                sorted(scored_rows, key=lambda item: item[0])[:3], start=1
            ):
                worst_data.append(
                    {
                        "#": index,
                        "Question": row.get("question", "")[:70],
                        "Weakest metric": weakest_key,
                        "Score": _metric_text(row.get(weakest_key)),
                        "Via": row.get("retrieval_source", "none"),
                    }
                )
            st.table(worst_data)

        with col_right:
            st.subheader("💡 **Cách đọc kết quả**")
            st.markdown(
                """
                <div class="rec-box">
                    <strong>Retrieval quality</strong><br>
                    <span style="color: #94a3b8; font-size: 0.9rem;">Context Recall đo độ phủ bằng chứng; Context Precision đo tỷ lệ context hữu ích.</span>
                </div>
                <div class="rec-box">
                    <strong>Generation quality</strong><br>
                    <span style="color: #94a3b8; font-size: 0.9rem;">Faithfulness đo mức bám nguồn; Answer Relevancy đo mức trả lời đúng trọng tâm.</span>
                </div>
                <div class="rec-box">
                    <strong>A/B delta</strong><br>
                    <span style="color: #94a3b8; font-size: 0.9rem;">Delta dương nghĩa là Hybrid tốt hơn Dense-only trên metric tương ứng.</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.download_button(
            "📥 Tải kết quả RAGAS JSON",
            data=json.dumps(evaluation_results, ensure_ascii=False, indent=2),
            file_name="ragas_results.json",
            mime="application/json",
        )
