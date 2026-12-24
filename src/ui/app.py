import html
import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils import config  # noqa: F401 - loads .env & LangSmith vars early
from src.tools.youtube_loader import get_transcript, split_transcript, extract_video_id
from src.agent.rag_pipeline import build_rag_chain
from src.agent.retriever import build_vector_store, get_multiquery_reranking_retriever

# 1. Page Configuration
st.set_page_config(
    page_title="TubeTalk AI — YouTube RAG",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="auto",
)

OFF_TOPIC_RESPONSE = (
    "I'm here to help you explore this YouTube video! That question doesn't seem to be "
    "covered in the video's transcript. Try asking me to summarize the video, explain a "
    "specific topic mentioned, or list the key takeaways."
)

IDENTITY_RESPONSE = (
    "I am YouTalk AI! I'm here to help you explore this YouTube video. "
    "Tell me what you need from this video—I can summarize it, explain a specific topic, "
    "or pull out the key takeaways."
)

IDENTITY_PHRASES = (
    "what is your name",
    "what's your name",
    "what\u2019s your name",
    "who are you",
    "your name",
    "how can you help",
    "how you can help",
    "what can you do",
    "help me",
)

UNKNOWN_ANSWER_EXACT = {
    "i don't know.",
    "i don't know",
    "i do not know",
    "i do not know.",
    "not mentioned",
    "not mentioned.",
}

UNKNOWN_ANSWER_PREFIXES = (
    "i don't have information",
    "the provided context does not",
)


def friendly_answer(answer: str) -> str:
    normalized = (answer or "").strip().lower()
    if normalized in UNKNOWN_ANSWER_EXACT or normalized.startswith(UNKNOWN_ANSWER_PREFIXES):
        return OFF_TOPIC_RESPONSE
    return answer


# 2. Modern Production CSS Styling
st.markdown(
    """
<style>
    /* ---------- Base & Streamlit chrome ---------- */
    html, body, .stApp {
        font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        overflow-x: hidden;
        max-width: 100%;
    }
    img, video, svg {
        max-width: 100%;
    }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header[data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { background: transparent; }
    [data-testid="stDecoration"] { display: none; }
    [data-testid="stAppDeployButton"],
    [data-testid="stDeployButton"],
    .stDeployButton { display: none !important; }

    /* ---------- Layout ---------- */
    [data-testid="stMainBlockContainer"] {
        max-width: 920px;
        padding: 2rem 2rem 6rem 2rem;
    }
    [data-testid="stBottomBlockContainer"] {
        max-width: 920px;
        margin-left: auto;
        margin-right: auto;
        padding-left: 2rem;
        padding-right: 2rem;
    }
    @media (max-width: 700px) {
        [data-testid="stMainBlockContainer"] { padding: 1.25rem 1rem 6rem 1rem; }
        [data-testid="stBottomBlockContainer"] { padding-left: 1rem; padding-right: 1rem; }
    }

    /* ---------- Sidebar ---------- */
    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(128, 128, 128, 0.16);
    }
    [data-testid="stSidebar"] hr {
        margin: 0.35rem 0;
        border-color: rgba(128, 128, 128, 0.16);
    }
    .brand {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.15rem 0 0.35rem 0;
    }
    .brand-icon {
        width: 42px;
        height: 42px;
        border-radius: 13px;
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 55%, #ec4899 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 8px 20px rgba(99, 102, 241, 0.32);
        flex-shrink: 0;
    }
    .brand-icon svg { width: 20px; height: 20px; display: block; }
    .brand-title {
        font-size: 1.18rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }
    .brand-subtitle {
        margin-top: 0.18rem;
        font-size: 0.78rem;
        line-height: 1.3;
        opacity: 0.65;
    }

    /* ---------- Video preview card ---------- */
    .video-card {
        margin: 0.25rem 0 0.35rem 0;
        padding: 0.7rem;
        border-radius: 16px;
        border: 1px solid rgba(128, 128, 128, 0.2);
        background: rgba(128, 128, 128, 0.06);
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.12);
    }
    .video-thumb-wrap {
        position: relative;
        line-height: 0;
    }
    .video-thumb {
        display: block;
        width: 100%;
        aspect-ratio: 16 / 9;
        object-fit: cover;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.18);
        background: #0f172a;
    }
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.28rem 0.62rem;
        border-radius: 999px;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.01em;
        line-height: 1.2;
        color: #34d399;
        background: rgba(6, 78, 59, 0.86);
        border: 1px solid rgba(16, 185, 129, 0.45);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
    }
    .video-thumb-wrap .status-badge {
        position: absolute;
        top: 0.55rem;
        left: 0.55rem;
    }
    .video-card-footer {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        padding: 0.6rem 0.15rem 0.1rem 0.15rem;
    }
    .video-card-note {
        font-size: 0.74rem;
        font-weight: 500;
        opacity: 0.65;
    }
    .video-link {
        font-size: 0.8rem;
        font-weight: 600;
        color: #818cf8;
        text-decoration: none;
        white-space: nowrap;
    }
    .video-link:hover {
        color: #a5b4fc;
        text-decoration: underline;
    }

    /* ---------- Sidebar controls ---------- */
    [data-testid="stSidebar"] [data-testid="stTextInput"] label p {
        font-size: 0.8rem;
        font-weight: 600;
    }
    [data-testid="stSidebar"] [data-baseweb="input"] {
        border-radius: 10px;
    }
    [data-testid="stSidebar"] [data-baseweb="input"]:focus-within {
        border-color: #6366f1 !important;
        box-shadow: 0 0 0 1px #6366f1 !important;
    }
    [data-testid="stExpander"] {
        border-radius: 12px;
    }
    [data-testid="stExpander"] summary {
        font-weight: 600;
        font-size: 0.88rem;
    }

    /* ---------- Buttons ---------- */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        min-height: 2.6rem;
        transition: transform 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease, background-color 0.15s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
    }
    .stButton > button:active {
        transform: translateY(0);
    }
    button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
        border: 1px solid transparent !important;
        color: #ffffff !important;
        box-shadow: 0 6px 18px rgba(99, 102, 241, 0.28);
    }
    button[data-testid="stBaseButton-primary"] p,
    button[data-testid="stBaseButton-primary"] span {
        color: #ffffff !important;
    }
    button[data-testid="stBaseButton-primary"]:hover {
        box-shadow: 0 8px 22px rgba(99, 102, 241, 0.38);
        filter: brightness(1.05);
    }
    button[data-testid="stBaseButton-secondary"] {
        border: 1px solid rgba(128, 128, 128, 0.25) !important;
        background: rgba(128, 128, 128, 0.06) !important;
    }
    button[data-testid="stBaseButton-secondary"]:hover {
        border-color: rgba(99, 102, 241, 0.55) !important;
        background: rgba(99, 102, 241, 0.1) !important;
    }

    /* ---------- Main header ---------- */
    .main-header {
        padding: 0.25rem 0 1.15rem 0;
        margin-bottom: 1.75rem;
        border-bottom: 1px solid rgba(128, 128, 128, 0.2);
    }
    .main-header-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        margin-bottom: 0.55rem;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #818cf8;
    }
    .eyebrow-dot {
        display: inline-block;
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: #818cf8;
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.95rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        line-height: 1.15;
    }
    .main-header p {
        margin: 0.45rem 0 0 0;
        max-width: 640px;
        font-size: 0.95rem;
        line-height: 1.55;
        opacity: 0.68;
    }

    /* ---------- Empty state ---------- */
    .empty-state {
        margin-top: 0.5rem;
        padding: 2.5rem 1.75rem;
        text-align: center;
        border-radius: 18px;
        border: 1px dashed rgba(128, 128, 128, 0.3);
        background: rgba(128, 128, 128, 0.04);
    }
    .empty-state-icon {
        width: 54px;
        height: 54px;
        margin: 0 auto 1.1rem auto;
        border-radius: 16px;
        background: rgba(99, 102, 241, 0.12);
        border: 1px solid rgba(99, 102, 241, 0.25);
        display: flex;
        align-items: center;
        justify-content: center;
        color: #818cf8;
    }
    .empty-state-icon svg { width: 26px; height: 26px; display: block; }
    .empty-state-title {
        font-size: 1.15rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        margin-bottom: 0.45rem;
    }
    .empty-state-text {
        max-width: 520px;
        margin: 0 auto;
        font-size: 0.92rem;
        line-height: 1.6;
        opacity: 0.68;
    }
    .empty-state-hint {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        margin-top: 1.15rem;
        padding: 0.35rem 0.75rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        color: #818cf8;
        background: rgba(99, 102, 241, 0.09);
        border: 1px solid rgba(99, 102, 241, 0.18);
    }

    /* ---------- Starter chips ---------- */
    .section-label {
        margin: 0.25rem 0 0.1rem 0;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        opacity: 0.6;
    }
    .st-key-starter_chips [data-testid="stButton"] > button {
        justify-content: flex-start !important;
        text-align: left !important;
        white-space: normal !important;
        height: auto;
        min-height: 3.4rem;
        padding: 0.7rem 0.95rem !important;
        border-radius: 14px !important;
        background: rgba(99, 102, 241, 0.07) !important;
        border: 1px solid rgba(99, 102, 241, 0.22) !important;
        box-shadow: none !important;
        line-height: 1.4;
    }
    .st-key-starter_chips [data-testid="stButton"] > button:hover {
        background: rgba(99, 102, 241, 0.14) !important;
        border-color: rgba(99, 102, 241, 0.55) !important;
        box-shadow: 0 8px 20px rgba(99, 102, 241, 0.14) !important;
    }
    .st-key-starter_chips [data-testid="stButton"] > button > div,
    .st-key-starter_chips [data-testid="stButton"] > button span {
        justify-content: flex-start !important;
        text-align: left !important;
        white-space: normal !important;
        overflow: visible;
        text-overflow: clip;
    }
    .st-key-starter_chips [data-testid="stButton"] > button p {
        text-align: left !important;
        font-size: 0.87rem;
        font-weight: 500;
        line-height: 1.4;
    }

    /* ---------- Chat messages ---------- */
    .stChatMessage[data-testid="stChatMessage"] {
        padding: 1rem 1.15rem;
        margin-bottom: 0.2rem;
        border-radius: 16px;
        border: 1px solid rgba(128, 128, 128, 0.16);
        background: rgba(128, 128, 128, 0.06);
        gap: 0.85rem;
    }
    .stChatMessage[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: rgba(99, 102, 241, 0.1);
        border-color: rgba(99, 102, 241, 0.22);
    }
    [data-testid="stChatMessageAvatarUser"],
    [data-testid="stChatMessageAvatarAssistant"] {
        border-radius: 10px !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.12);
    }
    [data-testid="stChatMessageContent"] {
        line-height: 1.6;
        font-size: 0.96rem;
    }
    [data-testid="stChatMessageContent"] p,
    [data-testid="stChatMessageContent"] ul,
    [data-testid="stChatMessageContent"] ol {
        line-height: 1.6;
    }
    [data-testid="stChatMessageContent"] p:last-child {
        margin-bottom: 0;
    }

    /* ---------- Chat input ---------- */
    [data-testid="stChatInput"] > div {
        border-radius: 16px;
        border-color: rgba(128, 128, 128, 0.22);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
    }
    [data-testid="stChatInput"] > div:focus-within {
        border-color: #6366f1 !important;
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.15), 0 10px 30px rgba(0, 0, 0, 0.1);
    }
    [data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"] {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
        border-radius: 10px !important;
    }
    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    /* ---------- Responsive: tablet & mobile ---------- */
    @media (max-width: 768px) {
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        section.main {
            max-width: 100vw;
            overflow-x: hidden;
        }
        .block-container,
        [data-testid="stMainBlockContainer"] {
            max-width: 100% !important;
            width: 100% !important;
            padding: 1rem 0.75rem 4rem 0.75rem !important;
        }
        [data-testid="stBottomBlockContainer"] {
            max-width: 100% !important;
            width: 100% !important;
            margin-left: 0;
            margin-right: 0;
            padding: 0.5rem 0.75rem 0.75rem 0.75rem !important;
        }
        [data-testid="stBottomBlockContainer"] > div {
            max-width: 100% !important;
        }

        /* Typography & header scaling */
        .main-header {
            padding: 0.2rem 0 0.9rem 0;
            margin-bottom: 1.15rem;
        }
        .main-header-eyebrow {
            font-size: 0.64rem;
            letter-spacing: 0.08em;
        }
        .main-header h1 {
            font-size: 1.5rem;
            line-height: 1.2;
            overflow-wrap: anywhere;
        }
        .main-header p {
            font-size: 0.88rem;
            line-height: 1.5;
            margin-top: 0.35rem;
        }

        /* Empty state */
        .empty-state {
            padding: 1.6rem 1rem;
            border-radius: 16px;
        }
        .empty-state-title {
            font-size: 1.02rem;
        }
        .empty-state-text {
            font-size: 0.86rem;
        }

        /* Sidebar fits the viewport when opened */
        section[data-testid="stSidebar"] {
            width: min(85vw, 320px) !important;
            max-width: 100vw !important;
            min-width: 0 !important;
            overflow-x: hidden;
        }
        [data-testid="stSidebarContent"] {
            padding-left: 0.75rem;
            padding-right: 0.75rem;
            overflow-x: hidden;
        }
        [data-testid="stSidebar"] .stButton > button,
        [data-testid="stSidebar"] [data-testid="stButton"] > button {
            width: 100%;
            white-space: normal;
            overflow-wrap: anywhere;
        }
        [data-testid="stSidebar"] [data-baseweb="input"],
        [data-testid="stSidebar"] [data-baseweb="input"] input {
            max-width: 100%;
        }
        [data-testid="stSidebar"] .video-card {
            max-width: 100%;
        }

        /* Buttons & inputs: tap-friendly and wrapping */
        .stButton > button,
        [data-testid="stButton"] > button {
            min-height: 44px;
            white-space: normal;
            overflow-wrap: anywhere;
            line-height: 1.35;
        }
        [data-testid="stTextInput"] input,
        [data-testid="stChatInput"] textarea {
            min-height: 44px;
            font-size: 16px;
        }
        .st-key-starter_chips [data-testid="stButton"] > button {
            min-height: 44px;
            height: auto;
            padding: 0.7rem 0.85rem !important;
        }
        .st-key-starter_chips [data-testid="stButton"] > button p {
            font-size: 0.86rem;
            overflow-wrap: anywhere;
        }

        /* Chat messages */
        [data-testid="stChatMessage"],
        .stChatMessage[data-testid="stChatMessage"] {
            padding: 0.8rem 0.85rem;
            margin-bottom: 0.35rem;
            gap: 0.6rem;
            border-radius: 14px;
            max-width: 100%;
            overflow-wrap: anywhere;
        }
        [data-testid="stChatMessageContent"] {
            font-size: 0.92rem;
            min-width: 0;
            overflow-wrap: anywhere;
        }
        [data-testid="stChatMessageContent"] pre,
        [data-testid="stChatMessageContent"] table {
            max-width: 100%;
            overflow-x: auto;
        }

        /* Chat input bar */
        [data-testid="stChatInput"] {
            width: 100% !important;
            max-width: 100% !important;
        }
        [data-testid="stChatInput"] > div {
            max-width: 100% !important;
            border-radius: 14px;
        }
    }

    @media (max-width: 640px) {
        /* Stack multi-column layouts cleanly at full width */
        [data-testid="stHorizontalBlock"] {
            flex-direction: column !important;
            flex-wrap: wrap !important;
            gap: 0.55rem !important;
            align-items: stretch !important;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
        [data-testid="stHorizontalBlock"] > [data-testid="column"],
        [data-testid="column"],
        [data-testid="stColumn"] {
            width: 100% !important;
            min-width: 100% !important;
            max-width: 100% !important;
            flex: 1 1 100% !important;
        }
        .st-key-starter_chips [data-testid="stHorizontalBlock"] > div {
            width: 100% !important;
            min-width: 100% !important;
            flex: 1 1 100% !important;
        }
    }

    @media (max-width: 380px) {
        .block-container,
        [data-testid="stMainBlockContainer"] {
            padding: 0.75rem 0.55rem 3.5rem 0.55rem !important;
        }
        [data-testid="stBottomBlockContainer"] {
            padding: 0.4rem 0.55rem 0.6rem 0.55rem !important;
        }
        .main-header h1 {
            font-size: 1.3rem;
        }
        .brand-title {
            font-size: 1.05rem;
        }
        [data-testid="stChatMessage"],
        .stChatMessage[data-testid="stChatMessage"] {
            padding: 0.65rem 0.7rem;
            gap: 0.45rem;
        }
        [data-testid="stChatMessageContent"] {
            font-size: 0.88rem;
        }
    }
</style>
""",
    unsafe_allow_html=True,
)

# 3. Session State Initialization
defaults = {
    "chain": None,
    "retriever": None,
    "video_id": None,
    "source_type": None,
    "source_label": None,
    "messages": [],
    "pending_prompt": None,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# 4. Sidebar Controls
with st.sidebar:
    st.markdown(
        """
<div class="brand">
    <div class="brand-icon" aria-hidden="true">
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
            <path d="M8 5.5v13l11-6.5-11-6.5z" fill="#ffffff"/>
        </svg>
    </div>
    <div>
        <div class="brand-title">TubeTalk AI</div>
        <div class="brand-subtitle">Chat with any YouTube video</div>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.divider()

    video_input = st.text_input(
        "YouTube Video URL or ID",
        value="sRH-XlBE2cQ",
        placeholder="https://www.youtube.com/watch?v=...",
    )

    col1, col2 = st.columns([3, 2])
    with col1:
        load_clicked = st.button("Load Video", type="primary", width="stretch")
    with col2:
        if st.button("Clear Chat", width="stretch", disabled=not st.session_state.messages):
            st.session_state.messages = []
            st.rerun()

    if load_clicked:
        with st.spinner("Fetching transcript & building vector store..."):
            try:
                vid = extract_video_id(video_input)
                text = get_transcript(vid)
                chunks = split_transcript(text, vid)
                vs = build_vector_store(chunks)

                retriever = get_multiquery_reranking_retriever(vs)

                st.session_state.chain = build_rag_chain(retriever)
                st.session_state.retriever = retriever
                st.session_state.video_id = vid
                st.session_state.source_type = "youtube"
                st.session_state.source_label = vid
                st.session_state.messages = []
                st.session_state.pending_prompt = None

                st.success("Video indexed and ready!")
            except Exception as e:
                st.error(f"Error loading video: {e}")

    # Show active video preview card
    if st.session_state.video_id:
        vid = st.session_state.video_id
        safe_vid = html.escape(vid, quote=True)
        st.divider()
        st.markdown(
            f"""
<div class="video-card">
    <div class="video-thumb-wrap">
        <img class="video-thumb" src="https://img.youtube.com/vi/{safe_vid}/hqdefault.jpg" alt="Video thumbnail" />
        <span class="status-badge">● Active Video</span>
    </div>
    <div class="video-card-footer">
        <span class="video-card-note">Ready for questions</span>
        <a class="video-link" href="https://www.youtube.com/watch?v={safe_vid}" target="_blank" rel="noopener noreferrer">Open on YouTube ↗</a>
    </div>
</div>
""",
            unsafe_allow_html=True,
        )

    st.divider()
    with st.expander("Model & Pipeline Info"):
        st.markdown(
            """
- **LLM:** `openai/gpt-oss-120b` (Groq)
- **Embeddings:** `all-MiniLM-L6-v2`
- **Vector Store:** FAISS
- **Reranker:** `BAAI/bge-reranker-base`
- **Observability:** LangSmith
            """
        )

# 5. Main Header
st.markdown(
    """
<div class="main-header">
    <div class="main-header-eyebrow"><span class="eyebrow-dot"></span>YouTube RAG Assistant</div>
    <h1>TubeTalk AI</h1>
    <p>Ask questions about any YouTube video and get clear, transcript-grounded answers in seconds.</p>
</div>
""",
    unsafe_allow_html=True,
)

# 6. Empty State / Quick Starter Questions
if st.session_state.chain is None:
    st.markdown(
        """
<div class="empty-state">
    <div class="empty-state-icon" aria-hidden="true">
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
            <rect x="2.5" y="5" width="19" height="14" rx="3" stroke="currentColor" stroke-width="1.6"/>
            <path d="M10 9.2v5.6l4.8-2.8L10 9.2z" fill="currentColor"/>
        </svg>
    </div>
    <div class="empty-state-title">Load a video to get started</div>
    <p class="empty-state-text">Paste a YouTube URL or video ID in the sidebar and click <strong>Load Video</strong>. We'll fetch the transcript, index it, and have your answers ready in seconds.</p>
    <div class="empty-state-hint">Use the sidebar to load your first video</div>
</div>
""",
        unsafe_allow_html=True,
    )
elif not st.session_state.messages:
    st.markdown('<div class="section-label">Try asking</div>', unsafe_allow_html=True)
    sample_questions = [
        "Summarize the entire video in bullet points.",
        "What are the main takeaways from this video?",
        "What key events or facts are mentioned?",
    ]
    with st.container(key="starter_chips"):
        cols = st.columns(len(sample_questions))
        for i, q in enumerate(sample_questions):
            if cols[i].button(q, key=f"starter_{i}", width="stretch", wrap=True):
                st.session_state.pending_prompt = q
                st.rerun()

# 7. Render Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 8. Handle New Question (from chat input OR sample button)
chat_input = st.chat_input("Ask a question about the video...")
question = st.session_state.pending_prompt or chat_input
st.session_state.pending_prompt = None

if question:
    q_lower = question.lower().strip()
    is_identity_question = any(phrase in q_lower for phrase in IDENTITY_PHRASES)

    if st.session_state.chain is None and not is_identity_question:
        st.warning("Please click **Load Video** in the sidebar first!")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            if is_identity_question:
                answer = IDENTITY_RESPONSE
                st.markdown(answer)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                })
            else:
                with st.spinner("Thinking..."):
                    try:
                        run_config = {
                            "tags": ["tubetalk-ai", "streamlit"],
                            "metadata": {
                                "video_id": st.session_state.video_id,
                                "source_type": st.session_state.source_type,
                                "source_label": st.session_state.source_label,
                                "model": "openai/gpt-oss-120b",
                            },
                        }

                        result = st.session_state.chain.invoke(question, config=run_config)
                        answer = result["answer"]
                        answer = friendly_answer(answer)

                        st.markdown(answer)
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                        })
                    except Exception as e:
                        st.error(f"Error generating answer: {e}")
