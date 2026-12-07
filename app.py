
import streamlit as st
import hashlib
import json
from pathlib import Path

from modules.document_loader import load_document
from modules.text_chunker import chunk_documents
from modules.embedding_engine import embed_chunks
from modules.chroma_store import ChromaStore
from modules.answer_engine import AnswerEngine


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Universal RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DOCUMENT_DIR = BASE_DIR / "documents"
DATABASE_DIR = BASE_DIR / "database"
MANIFEST_FILE = DATABASE_DIR / "indexed_files.json"

DOCUMENT_DIR.mkdir(exist_ok=True)
DATABASE_DIR.mkdir(exist_ok=True)


# ==========================================
# SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chats" not in st.session_state:
    st.session_state.chats = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# ==========================================
# BACKEND OBJECTS
# ==========================================

@st.cache_resource
def get_database():
    return ChromaStore()


@st.cache_resource
def get_answer_engine():
    return AnswerEngine()


db = get_database()


# ==========================================
# DOCUMENT INDEXING
# ==========================================

def read_manifest():
    if MANIFEST_FILE.exists():
        try:
            return json.loads(
                MANIFEST_FILE.read_text(encoding="utf-8")
            )
        except Exception:
            return {}

    return {}


def save_manifest(manifest):
    MANIFEST_FILE.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )


def process_document(uploaded_file):

    file_bytes = uploaded_file.getvalue()

    file_hash = hashlib.sha256(file_bytes).hexdigest()

    manifest = read_manifest()

    if file_hash in manifest:
        return (
            f"{uploaded_file.name} is already indexed.",
            "info"
        )

    original_name = Path(uploaded_file.name).name

    saved_path = DOCUMENT_DIR / (
        file_hash[:12] + "_" + original_name
    )

    try:
        saved_path.write_bytes(file_bytes)

        records = load_document(saved_path)

        if not records:
            return (
                f"No readable text found in {original_name}.",
                "warning"
            )

        chunks = chunk_documents(records)

        if not chunks:
            return (
                f"No text chunks created for {original_name}.",
                "warning"
            )

        embeddings = embed_chunks(chunks)

        if len(embeddings) != len(chunks):
            raise ValueError(
                "Number of embeddings does not match number of chunks."
            )

        db.add_documents(chunks, embeddings)

        manifest[file_hash] = original_name
        save_manifest(manifest)

        return (
            f"{original_name} indexed successfully. "
            f"{len(chunks)} chunks added.",
            "success"
        )

    except Exception:
        if saved_path.exists():
            saved_path.unlink()

        raise


# ==========================================
# DARK THEME COLORS
# ==========================================

BG = "#212121"
SIDEBAR = "#171717"
TEXT = "#ECECEC"
MUTED = "#A1A1AA"
CARD = "#2B2B2B"
BORDER = "#3A3A3A"
INPUT_BG = "#303030"
ACCENT = "#10A37F"


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown(f"""
<style>
.stApp {{
    background-color: {BG};
    color: {TEXT};
}}

[data-testid="stSidebar"] {{
    background-color: {SIDEBAR};
    border-right: 1px solid {BORDER};
}}

[data-testid="stSidebar"] * {{
    color: {TEXT};
}}

.block-container {{
    max-width: 1050px;
    padding-top: 2rem;
    padding-bottom: 7rem;
}}

header[data-testid="stHeader"] {{
    background: transparent;
}}

.brand {{
    font-size: 25px;
    font-weight: 750;
    letter-spacing: -0.7px;
    padding: 10px 0;
    color: {TEXT};
}}

.brand-caption {{
    color: {MUTED};
    font-size: 12px;
    margin-bottom: 25px;
}}

.main-title {{
    font-size: 36px;
    font-weight: 700;
    text-align: center;
    color: {TEXT};
    margin-top: 90px;
    letter-spacing: -1px;
}}

.subtitle {{
    color: {MUTED};
    text-align: center;
    font-size: 15px;
    margin-top: 12px;
    margin-bottom: 40px;
}}

.section-label {{
    font-size: 12px;
    font-weight: 700;
    color: {MUTED};
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 22px;
    margin-bottom: 10px;
}}

.suggestion-card {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 15px;
    padding: 18px;
    min-height: 90px;
    margin-bottom: 10px;
}}

.suggestion-title {{
    font-weight: 650;
    font-size: 14px;
    color: {TEXT};
    margin-bottom: 7px;
}}

.suggestion-desc {{
    font-size: 12px;
    color: {MUTED};
}}

.stButton > button {{
    background-color: {CARD};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 10px;
    min-height: 42px;
    font-weight: 550;
}}

.stButton > button:hover {{
    border-color: {ACCENT};
    color: {TEXT};
}}

[data-testid="stChatInput"] {{
    background: {INPUT_BG};
    border: 1px solid {BORDER};
    border-radius: 18px;
}}

[data-testid="stChatMessage"] {{
    border-radius: 14px;
}}

[data-testid="stFileUploader"] {{
    background: {CARD};
    border: 1px dashed {BORDER};
    border-radius: 12px;
    padding: 8px;
}}

.footer-note {{
    color: {MUTED};
    text-align: center;
    font-size: 11px;
    margin-top: 20px;
}}

hr {{
    border-color: {BORDER};
}}
</style>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        '<div class="brand">🤖 Universal RAG</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="brand-caption">'
        'Your private AI document assistant'
        '</div>',
        unsafe_allow_html=True
    )

    if st.button("＋  New Chat", use_container_width=True):

        if st.session_state.messages:
            st.session_state.chats.append(
                st.session_state.messages.copy()
            )

        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

    st.markdown(
        '<div class="section-label">Workspace</div>',
        unsafe_allow_html=True
    )

    st.markdown("**📁 Upload Documents**")

    uploaded = st.file_uploader(
        "Choose your files",
        type=[
            "pdf", "txt", "docx", "xlsx",
            "pptx", "csv", "html", "md", "json"
        ],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded:

        for file in uploaded:

            try:
                message, status = process_document(file)

                if status == "success":
                    st.success(message)
                elif status == "warning":
                    st.warning(message)
                else:
                    st.info(message)

            except Exception as error:
                st.error(
                    f"Could not process {file.name}: {error}"
                )

    st.markdown(
        '<div class="section-label">My Documents</div>',
        unsafe_allow_html=True
    )

    saved_documents = sorted(
        DOCUMENT_DIR.glob("*")
    )

    if saved_documents:

        for document in saved_documents:
            if document.is_file() and document.name != "indexed_files.json":
                st.caption(f"📄 {document.name}")

    else:
        st.caption("No documents uploaded yet.")

    st.divider()

    st.markdown(
        '<div class="section-label">Recent Chats</div>',
        unsafe_allow_html=True
    )

    if st.session_state.chats:

        for chat in reversed(st.session_state.chats):

            if chat:
                label = chat[0]["content"][:25]
                st.caption(f"💬 {label}")

    else:
        st.caption("Your conversations will appear here.")

    st.divider()

    st.markdown(
        '<div class="section-label">Appearance</div>',
        unsafe_allow_html=True
    )

    st.markdown("🌙 **Dark Mode Enabled**")
    st.caption("Dark theme is permanently enabled.")

    st.divider()

    if st.button(
        "🗑️ Clear Current Chat",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

    st.divider()

    st.caption("🔒 Private local AI")
    st.caption("Powered by Ollama")


# ==========================================
# WELCOME SCREEN
# ==========================================

if not st.session_state.messages:

    st.markdown(
        '<div class="main-title">'
        'What can I help you with?'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Your documents. Your questions. '
        'Your private AI assistant.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("### ✨ Explore your documents")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="suggestion-card">
            <div class="suggestion-title">
                📄 Summarize Documents
            </div>
            <div class="suggestion-desc">
                Get a clear summary of your uploaded files.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Summarize my documents",
            use_container_width=True
        ):
            st.session_state.pending_prompt = (
                "Summarize my documents"
            )
            st.rerun()

        st.markdown("""
        <div class="suggestion-card">
            <div class="suggestion-title">
                🔍 Find Information
            </div>
            <div class="suggestion-desc">
                Quickly find important details in your files.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Find important information",
            use_container_width=True
        ):
            st.session_state.pending_prompt = (
                "Find important information"
            )
            st.rerun()

    with col2:

        st.markdown("""
        <div class="suggestion-card">
            <div class="suggestion-title">
                ❓ Ask a Question
            </div>
            <div class="suggestion-desc">
                Get answers using your document content.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Ask questions about my files",
            use_container_width=True
        ):
            st.session_state.pending_prompt = (
                "Answer questions using my documents"
            )
            st.rerun()

        st.markdown("""
        <div class="suggestion-card">
            <div class="suggestion-title">
                📚 Explain a Topic
            </div>
            <div class="suggestion-desc">
                Understand complex information in simple words.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Explain my document",
            use_container_width=True
        ):
            st.session_state.pending_prompt = (
                "Explain my document"
            )
            st.rerun()


# ==========================================
# DISPLAY CHAT HISTORY
# ==========================================

else:

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])


# ==========================================
# CHAT INPUT
# ==========================================

prompt = st.chat_input(
    "Message Universal RAG Assistant..."
)

if st.session_state.pending_prompt:
    prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None


# ==========================================
# PROCESS QUESTION
# ==========================================

if prompt:

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.spinner("Searching your documents and preparing an answer..."):

        try:

            if db.count() == 0:

                answer = (
                    "Please upload a document first. "
                    "I need document content to answer your questions."
                )

            else:

                answer_engine = get_answer_engine()
                result = answer_engine.answer_question(prompt)

                answer = result["answer"]

                sources = result.get("sources", [])

                if sources:

                    answer += "\n\n**Sources:**"

                    for source in sources:
                        source_name = source.get(
                            "source", "Unknown document"
                        )
                        location = source.get("location", "")

                        if location:
                            answer += (
                                f"\n- {source_name} — {location}"
                            )
                        else:
                            answer += f"\n- {source_name}"

        except Exception as error:

            answer = (
                "I encountered an error while processing "
                f"your question:\n\n`{error}`"
            )

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

    st.rerun()


# ==========================================
# FOOTER
# ==========================================

st.markdown(
    '<div class="footer-note">'
    'Universal RAG Assistant 2.0 · Local & Private'
    '</div>',
    unsafe_allow_html=True
)
