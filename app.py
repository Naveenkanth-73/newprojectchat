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

BG = "#101722"
SIDEBAR = "#151F2D"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
CARD = "#1B2939"
BORDER = "#2B3C50"
INPUT_BG = "#1A293A"
ACCENT = "#20D6B5"


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown(f"""
<style>

/* MAIN BACKGROUND */

.stApp {{
    background:
        radial-gradient(ellipse at 50% 0%, #1A3041 0%, transparent 55%),
        {BG};
    color: {TEXT};
}}

[data-testid="stAppViewContainer"] {{
    background: transparent;
}}

[data-testid="stHeader"] {{
    background: transparent;
}}

.block-container {{
    max-width: 1150px;
    padding-top: 2.5rem;
    padding-bottom: 7rem;
}}

/* SIDEBAR */

[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #172536 0%, #101A28 100%);
    border-right: 1px solid #293B50;
}}

[data-testid="stSidebar"] > div:first-child {{
    padding-top: 1.5rem;
}}

[data-testid="stSidebar"] * {{
    color: {TEXT};
}}

[data-testid="stSidebar"] [data-testid="stFileUploader"] {{
    background: #1C2A3A;
    border: 1px dashed #466079;
    border-radius: 14px;
    padding: 10px;
}}

/* BRAND */

.brand {{
    font-size: 27px;
    font-weight: 800;
    letter-spacing: -1px;
    padding: 12px 0 5px 0;
    color: #FFFFFF;
}}

.brand-caption {{
    color: #91A4B9;
    font-size: 12px;
    margin-bottom: 28px;
    letter-spacing: 0.3px;
}}

/* SECTION LABELS */

.section-label {{
    font-size: 11px;
    font-weight: 800;
    color: #7F9BB2;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-top: 25px;
    margin-bottom: 13px;
}}

/* WELCOME SCREEN */

.main-title {{
    font-size: 43px;
    font-weight: 800;
    text-align: center;
    color: #F8FAFC;
    margin-top: 75px;
    letter-spacing: -1.8px;
    line-height: 1.2;
}}

.subtitle {{
    color: #A6B7C8;
    text-align: center;
    font-size: 15px;
    margin-top: 15px;
    margin-bottom: 48px;
}}

h3 {{
    color: #E5EDF5 !important;
    font-weight: 750 !important;
}}

/* SUGGESTION CARDS */

.suggestion-card {{
    background: linear-gradient(145deg, #203246, #182637);
    border: 1px solid #344A60;
    border-radius: 18px;
    padding: 23px;
    min-height: 112px;
    margin-bottom: 13px;
    transition: all 0.25s ease;
    box-shadow: 0 5px 18px rgba(0,0,0,0.15);
}}

.suggestion-card:hover {{
    border-color: {ACCENT};
    transform: translateY(-3px);
    box-shadow: 0 9px 25px rgba(0,0,0,0.25);
}}

.suggestion-title {{
    font-weight: 750;
    font-size: 15px;
    color: #F1F7FA;
    margin-bottom: 10px;
}}

.suggestion-desc {{
    font-size: 13px;
    color: #A7B8C9;
    line-height: 1.6;
}}

/* BUTTONS */

.stButton > button {{
    background: linear-gradient(135deg, #203449, #1B2A3B);
    color: #EAF2F8;
    border: 1px solid #3B5269;
    border-radius: 12px;
    min-height: 45px;
    font-weight: 650;
    transition: all 0.2s ease;
}}

.stButton > button:hover {{
    background: linear-gradient(135deg, #174C4A, #17665C);
    border: 1px solid {ACCENT};
    color: #FFFFFF;
    transform: translateY(-1px);
}}

.stButton > button:focus {{
    box-shadow: 0 0 0 2px rgba(32,214,181,0.25);
    border-color: {ACCENT};
}}

/* ==========================================
   CHAT MESSAGE BASE DESIGN
   ========================================== */

/* Remove unwanted default black backgrounds */

[data-testid="stChatMessage"] {{
    background-color: transparent !important;
    border: none !important;
}}

/* Message content area */

[data-testid="stChatMessageContent"] {{
    background-color: transparent !important;
}}

/* ==========================================
   USER MESSAGE
   ========================================== */

div[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) {{
    background: linear-gradient(
        135deg,
        #214C4A 0%,
        #193C40 100%
    ) !important;

    border: 1px solid #347D76 !important;
    border-radius: 18px 18px 5px 18px !important;

    padding: 18px 22px !important;

    margin-left: 12% !important;
    margin-right: 0 !important;
    margin-bottom: 22px !important;

    box-shadow: 0 5px 18px rgba(0,0,0,0.20);
}}

/* User inner content */

div[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) [data-testid="stChatMessageContent"] {{
    background: transparent !important;
    border: none !important;
}}

/* User text */

div[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) [data-testid="stMarkdownContainer"],
div[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) [data-testid="stMarkdownContainer"] p {{
    color: #F0FFFC !important;
    font-size: 15px;
    line-height: 1.8;
}}

/* User avatar */

div[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) [data-testid="chatAvatarIcon-user"] {{
    background: #20A895;
    border-radius: 50%;
}}

/* ==========================================
   ASSISTANT MESSAGE
   ========================================== */

div[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) {{
    background: linear-gradient(
        145deg,
        #273548 0%,
        #202D3E 100%
    ) !important;

    border: 1px solid #40536A !important;
    border-radius: 18px 18px 18px 5px !important;

    padding: 22px 24px !important;

    margin-left: 0 !important;
    margin-right: 8% !important;
    margin-bottom: 22px !important;

    box-shadow: 0 5px 18px rgba(0,0,0,0.20);
}}

/* Assistant inner content */

div[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) [data-testid="stChatMessageContent"] {{
    background: transparent !important;
    border: none !important;
}}

/* Assistant text */

div[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) [data-testid="stMarkdownContainer"],
div[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) [data-testid="stMarkdownContainer"] p {{
    color: #E7EEF6 !important;
    font-size: 15px;
    line-height: 1.85;
}}

/* Assistant headings */

div[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) [data-testid="stMarkdownContainer"] h1,
div[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) [data-testid="stMarkdownContainer"] h2,
div[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) [data-testid="stMarkdownContainer"] h3 {{
    color: #63E6D0 !important;
}}

/* Assistant bold text */

div[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) [data-testid="stMarkdownContainer"] strong {{
    color: #42DFC1 !important;
    font-weight: 750;
}}

/* Assistant lists */

div[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) [data-testid="stMarkdownContainer"] li {{
    color: #DCE7F1 !important;
    margin-bottom: 7px;
}}

/* Assistant code blocks */

div[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) pre {{
    background: #101C2A !important;
    border: 1px solid #40536A;
    border-radius: 12px;
    padding: 14px;
}}

div[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) code {{
    color: #70E4CE !important;
}}

/* ==========================================
   CHAT INPUT
   ========================================== */

[data-testid="stBottomBlockContainer"] {{
    background: linear-gradient(
        180deg,
        transparent,
        #101722 35%
    );
    padding-top: 18px;
}}

[data-testid="stChatInput"] {{
    background: #1B293B !important;
    border: 1px solid #40566D !important;
    border-radius: 20px !important;
    box-shadow: 0 8px 30px rgba(0,0,0,0.2);
}}

[data-testid="stChatInput"]:focus-within {{
    border-color: {ACCENT} !important;
    box-shadow: 0 0 0 2px rgba(32,214,181,0.12);
}}

[data-testid="stChatInput"] textarea {{
    color: #F1F5F9 !important;
    caret-color: {ACCENT} !important;
}}

[data-testid="stChatInput"] textarea::placeholder {{
    color: #8FA2B6 !important;
    opacity: 1 !important;
}}

[data-testid="stChatInputSubmitButton"] {{
    background: {ACCENT} !important;
    color: #101722 !important;
    border: none !important;
    border-radius: 12px !important;
}}

[data-testid="stChatInputSubmitButton"]:hover {{
    background: #62EBD1 !important;
}}

/* FILE UPLOADER */

[data-testid="stFileUploader"] {{
    background: #1B2A3B;
    border: 1px dashed #48627A;
    border-radius: 15px;
    padding: 12px;
}}

[data-testid="stFileUploader"] section {{
    background: transparent;
}}

/* INPUTS */

.stTextInput input,
.stTextArea textarea,
.stSelectbox div[data-baseweb="select"] {{
    background-color: {INPUT_BG} !important;
    color: {TEXT} !important;
    border-color: {BORDER} !important;
    border-radius: 10px !important;
}}

/* ALERTS */

[data-testid="stAlert"] {{
    border-radius: 12px;
    border: 1px solid {BORDER};
}}

/* EXPANDERS */

[data-testid="stExpander"] {{
    background: #1B2939;
    border: 1px solid #34485D;
    border-radius: 13px;
}}

/* SIDEBAR TEXT */

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
    color: #A8BACB;
}}

/* DIVIDERS */

hr {{
    border-color: #34475B !important;
    opacity: 0.75;
}}

/* FOOTER */

.footer-note {{
    color: #758CA3;
    text-align: center;
    font-size: 11px;
    margin-top: 30px;
    letter-spacing: 0.5px;
}}

/* SCROLLBAR */

::-webkit-scrollbar {{
    width: 7px;
}}

::-webkit-scrollbar-track {{
    background: #101722;
}}

::-webkit-scrollbar-thumb {{
    background: #40566D;
    border-radius: 10px;
}}

::-webkit-scrollbar-thumb:hover {{
    background: {ACCENT};
}}

::selection {{
    background: rgba(32,214,181,0.3);
    color: white;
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
