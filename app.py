
from pathlib import Path
from uuid import uuid4
import hashlib
import html

import streamlit as st

from config.settings import MAX_FILE_SIZE_MB, TOP_K
from src.ingestion.document_processor import DocumentProcessor
from src.retrieval.vector_store import DocumentVectorStore
from src.retrieval.hybrid_search import HybridRetriever
from src.generation.rag_pipeline import RAGPipeline
from src.monitoring.system_monitor import SystemMonitor
from src.monitoring.latency_tracker import LatencyTracker


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="DocuMind | Document Intelligence",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = PROJECT_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_SIZE_MB = MAX_FILE_SIZE_MB
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024


# ============================================================
# PROFESSIONAL UI STYLING
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(
            135deg, #0b1220 0%, #111c30 55%, #0f172a 100%
        );
        color: #e5eaf3;
    }

    [data-testid="stHeader"] {
        background: rgba(11, 18, 32, 0.95);
    }

    [data-testid="stAppViewContainer"] {
        background: transparent;
    }

    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    [data-testid="stSidebar"] {
        background: #111b2d;
        border-right: 1px solid #293951;
    }

    [data-testid="stSidebar"] * {
        color: #e5eaf3;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #cbd5e1;
    }

    .main-title {
        font-size: 2.65rem;
        font-weight: 800;
        letter-spacing: -1px;
        color: #f8fafc;
        margin-bottom: 2px;
    }

    .subtitle {
        color: #7dd3fc;
        font-size: 0.9rem;
        font-weight: 700;
        letter-spacing: 2px;
        margin-bottom: 22px;
    }

    .stApp p,
    .stApp label,
    .stApp li {
        color: #e2e8f0;
    }

    [data-testid="stMarkdownContainer"] {
        color: #e2e8f0;
    }

    h1, h2, h3, h4, h5 {
        color: #f8fafc !important;
    }

    div[data-testid="stMetric"] {
        background: #17263d;
        border: 1px solid #30445f;
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.18);
    }

    div[data-testid="stMetric"] label,
    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] p {
        color: #a9bdd5 !important;
        font-size: 0.86rem !important;
    }

    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] div {
        color: #f8fafc !important;
        font-weight: 750 !important;
    }

    div[data-testid="stMetricDelta"] {
        color: #7dd3fc !important;
    }

    .source-card {
        background: #192a42;
        border: 1px solid #344a66;
        border-left: 4px solid #38bdf8;
        padding: 14px 16px;
        border-radius: 9px;
        margin: 9px 0;
        color: #f1f5f9 !important;
        overflow-wrap: anywhere;
        line-height: 1.7;
    }

    .source-card b {
        color: #ffffff !important;
    }

    .debug-card {
        background: #1c2b40;
        border: 1px solid #3a4d66;
        border-left: 4px solid #818cf8;
        padding: 13px 15px;
        border-radius: 9px;
        margin: 8px 0;
        color: #f1f5f9 !important;
        overflow-wrap: anywhere;
        line-height: 1.7;
    }

    .debug-card b {
        color: #ffffff !important;
    }

    [data-testid="stExpander"] {
        background: #142238;
        border: 1px solid #34465e;
        border-radius: 10px;
    }

    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p {
        color: #f1f5f9 !important;
    }

    .stButton > button {
        background: #2563eb;
        color: #ffffff !important;
        border: 1px solid #3b82f6;
        border-radius: 8px;
        font-weight: 650;
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        background: #1d4ed8;
        border-color: #60a5fa;
        color: #ffffff !important;
    }

    .stButton > button:focus {
        color: #ffffff !important;
        border-color: #7dd3fc;
    }

    [data-testid="stChatMessage"] {
        background: #142238;
        border: 1px solid #2d4059;
        border-radius: 12px;
        padding: 14px;
        margin-bottom: 12px;
    }

    [data-testid="stChatInput"] {
        background: #f8fafc !important;
        border: 1px solid #94a3b8 !important;
        border-radius: 14px !important;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.16);
    }

    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInput"] textarea:focus,
    [data-testid="stChatInput"] textarea:active {
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
        caret-color: #2563eb !important;
        background: transparent !important;
        opacity: 1 !important;
        font-size: 1rem !important;
        font-weight: 500 !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: #64748b !important;
        -webkit-text-fill-color: #64748b !important;
        opacity: 1 !important;
    }

    [data-testid="stChatInput"] button {
        color: #2563eb !important;
    }

    [data-testid="stChatInput"] button svg {
        fill: #2563eb !important;
        color: #2563eb !important;
    }

    .stTextInput input,
    .stTextArea textarea {
        background: #f8fafc !important;
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
        border: 1px solid #94a3b8 !important;
    }

    .stTextInput input::placeholder,
    .stTextArea textarea::placeholder {
        color: #64748b !important;
        opacity: 1 !important;
    }

    [data-testid="stFileUploader"] {
        background: #17263d !important;
        border: 1px solid #3b526e !important;
        border-radius: 12px !important;
        padding: 12px !important;
    }

    [data-testid="stFileUploaderDropzone"] {
        background: #f8fafc !important;
        border: 1px dashed #64748b !important;
        border-radius: 10px !important;
    }

    [data-testid="stFileUploaderDropzone"] * {
        color: #1e293b !important;
        opacity: 1 !important;
    }

    [data-testid="stFileUploaderDropzone"] button {
        background: #2563eb !important;
        color: #ffffff !important;
        border: 1px solid #2563eb !important;
        border-radius: 8px !important;
    }

    [data-testid="stFileUploader"] small {
        color: #dbeafe !important;
    }

    [data-testid="stFileUploaderFile"] {
        background: #20334d !important;
        border: 1px solid #3b526e !important;
        border-radius: 8px !important;
    }

    [data-testid="stFileUploaderFile"] * {
        color: #f1f5f9 !important;
    }

    .upload-guidance {
        background: linear-gradient(135deg, #192a42, #1d3552);
        border: 1px solid #3b526e;
        border-left: 4px solid #38bdf8;
        border-radius: 10px;
        padding: 12px 14px;
        margin: 10px 0 16px 0;
        color: #f1f5f9 !important;
        font-size: 0.9rem;
        line-height: 1.65;
    }

    .upload-guidance-title {
        color: #7dd3fc !important;
        font-size: 0.72rem;
        font-weight: 750;
        letter-spacing: 1px;
    }

    .upload-note {
        color: #b8c8dc !important;
        font-size: 0.78rem;
        margin-top: 7px;
    }

    .stCode,
    [data-testid="stCode"] {
        border: 1px solid #3b4f69;
        border-radius: 9px;
    }

    [data-testid="stCode"] pre,
    [data-testid="stCode"] code {
        color: #e2e8f0 !important;
        background: #0d1727 !important;
        font-size: 0.88rem !important;
        line-height: 1.65 !important;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #34465e;
        border-radius: 9px;
        overflow: hidden;
    }

    [data-baseweb="select"] > div {
        background: #17263d;
        border-color: #425873;
        color: #ffffff;
    }

    [data-testid="stProgressBar"] > div > div {
        background: #38bdf8;
    }

    hr {
        border-color: #34465e !important;
    }

    .stCaption,
    [data-testid="stCaptionContainer"] {
        color: #a9bdd5 !important;
    }

    [data-testid="stAlert"] {
        border-radius: 9px;
    }

    .footer-text {
        color: #91a4bd;
        font-size: 0.82rem;
        text-align: center;
        padding: 18px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# COMPONENT INITIALIZATION
# ============================================================

@st.cache_resource(show_spinner="Initializing DocuMind...")
def initialize_components():

    from src.ingestion.embeddings import (
        get_embedding_model,
        embed_query,
    )

    get_embedding_model()
    embed_query("DocuMind initialization warmup")

    vector_store = DocumentVectorStore()
    retriever = HybridRetriever(vector_store)

    pipeline = RAGPipeline(
        retriever=retriever,
        top_k=TOP_K,
        use_reranker=False,
    )

    processor = DocumentProcessor(
        vector_store=vector_store,
        enable_ocr=True,
    )

    monitor = SystemMonitor()
    latency_tracker = LatencyTracker()

    return (
        vector_store,
        retriever,
        pipeline,
        processor,
        monitor,
        latency_tracker,
    )


try:
    (
        vector_store,
        retriever,
        pipeline,
        processor,
        monitor,
        latency_tracker,
    ) = initialize_components()

except Exception as exc:
    st.error(
        f"DocuMind initialization failed: "
        f"{type(exc).__name__}: {exc}"
    )
    st.stop()


# ============================================================
# SESSION STATE
# ============================================================

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = str(uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_citations" not in st.session_state:
    st.session_state.last_citations = []

if "processed_uploads" not in st.session_state:
    st.session_state.processed_uploads = set()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_document_source_names():
    return sorted({
        str(document.get("source", "Unknown"))
        for document in vector_store.documents
    })


def get_indexed_source_names():
    return {
        Path(str(document.get("source", ""))).name
        for document in vector_store.documents
        if document.get("source")
    }


def refresh_retriever():
    retriever.refresh_bm25()


def render_citations(citations):

    if not citations:
        st.caption("No source citations available.")
        return

    with st.expander("📑 View Sources"):

        for citation in citations:

            source = html.escape(
                str(citation.get("source", "Unknown"))
            )

            page = citation.get("page")

            page_text = (
                f"Page {page}"
                if page is not None
                else "Page unavailable"
            )

            st.markdown(
                f"""
                <div class="source-card">
                    📄 <b>{source}</b><br>
                    {page_text}
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_retrieval_debug(documents):

    if not documents:
        st.warning("No document passages were retrieved.")
        return

    with st.expander(
        "🔍 Retrieved Passages — Debug",
        expanded=False,
    ):

        st.write(
            f"Retrieved {len(documents)} document passages."
        )

        for index, document in enumerate(documents, start=1):

            source = html.escape(
                str(document.get("source", "Unknown"))
            )

            page = document.get("page")

            passage_text = str(
                document.get("text", "")
            ).strip()

            score = document.get("rrf_score")
            bm25_score = document.get("bm25_score")
            overlap = document.get("keyword_overlap")

            methods = document.get(
                "retrieval_methods",
                [],
            )

            st.markdown(
                f"""
                <div class="debug-card">
                    <b>Passage {index}</b><br>
                    📄 {source}<br>
                    Page: {page if page is not None else "Unavailable"}
                </div>
                """,
                unsafe_allow_html=True,
            )

            metric_col1, metric_col2, metric_col3 = st.columns(3)

            metric_col1.caption(
                f"RRF score: {score:.6f}"
                if isinstance(score, (int, float))
                else "RRF score: unavailable"
            )

            metric_col2.caption(
                f"BM25 score: {bm25_score:.4f}"
                if isinstance(bm25_score, (int, float))
                else "BM25 score: unavailable"
            )

            metric_col3.caption(
                f"Keyword overlap: {overlap:.3f}"
                if isinstance(overlap, (int, float))
                else "Keyword overlap: unavailable"
            )

            if methods:
                st.caption(
                    "Retrieval methods: " + ", ".join(methods)
                )

            st.code(passage_text, language="text")


def render_pipeline_timings(timings):

    if not isinstance(timings, dict) or not timings:
        st.caption("Detailed pipeline timing data unavailable.")
        return

    st.markdown("#### ⏱️ Pipeline Performance Breakdown")

    retrieval_ms = timings.get("retrieval_ms", 0)
    context_ms = timings.get("context_ms", 0)
    generation_ms = timings.get("generation_ms", 0)
    total_ms = timings.get("total_ms", 0)

    timing_col1, timing_col2 = st.columns(2)

    timing_col1.metric(
        "Retrieval Time",
        f"{retrieval_ms:.1f} ms",
    )

    timing_col2.metric(
        "Context Processing",
        f"{context_ms:.1f} ms",
    )

    timing_col3, timing_col4 = st.columns(2)

    timing_col3.metric(
        "Generation Time",
        f"{generation_ms:.1f} ms",
    )

    timing_col4.metric(
        "Total Pipeline Time",
        f"{total_ms:.1f} ms",
    )


# ============================================================
# SIDEBAR: DOCUMENT MANAGEMENT
# ============================================================

with st.sidebar:

    st.header("📂 Document Center")

    st.markdown(
        f"""
        <div class="upload-guidance">
            <div class="upload-guidance-title">
                DOCUMENT UPLOAD
            </div>
            Upload PDF or DOCX documents.
            <div class="upload-note">
                Maximum size: {MAX_UPLOAD_SIZE_MB} MB per file.
                Multiple documents can be selected together.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Select documents",
        type=["pdf", "docx"],
        accept_multiple_files=True,
        help=(
            f"PDF and DOCX files. "
            f"Maximum {MAX_UPLOAD_SIZE_MB} MB per file."
        ),
        key="document_uploader",
    )

    if st.button(
        "Process Uploaded Documents",
        use_container_width=True,
        disabled=not uploaded_files,
    ):

        successful = 0
        failed = 0
        skipped = 0

        indexed_names = get_indexed_source_names()

        progress = st.progress(0)

        for index, uploaded_file in enumerate(uploaded_files):

            file_bytes = uploaded_file.getvalue()

            if len(file_bytes) > MAX_UPLOAD_SIZE_BYTES:

                failed += 1

                actual_size_mb = (
                    len(file_bytes) / (1024 * 1024)
                )

                st.error(
                    f"{uploaded_file.name}: "
                    f"{actual_size_mb:.1f} MB. "
                    f"The limit is {MAX_UPLOAD_SIZE_MB} MB."
                )

                progress.progress(
                    (index + 1) / len(uploaded_files)
                )
                continue

            file_hash = hashlib.sha256(
                file_bytes
            ).hexdigest()

            safe_name = Path(
                uploaded_file.name
            ).name

            unique_name = (
                f"{file_hash[:16]}_{safe_name}"
            )

            destination = UPLOAD_DIR / unique_name

            if unique_name in indexed_names:

                st.info(
                    f"Already indexed: {safe_name}"
                )

                skipped += 1

                progress.progress(
                    (index + 1) / len(uploaded_files)
                )
                continue

            try:

                destination.write_bytes(file_bytes)

                with st.spinner(
                    f"Processing {safe_name}..."
                ):

                    result = processor.process_document(
                        destination
                    )

                if result.get("success"):

                    successful += 1
                    indexed_names.add(unique_name)

                    st.session_state.processed_uploads.add(
                        file_hash
                    )

                    st.success(
                        f"{safe_name}: "
                        f"{result.get('pages_extracted', 0)} pages, "
                        f"{result.get('indexed_chunks', 0)} "
                        f"chunks indexed."
                    )

                else:

                    failed += 1

                    try:
                        destination.unlink(missing_ok=True)
                    except OSError:
                        st.warning(
                            f"Could not remove failed upload: "
                            f"{safe_name}"
                        )

                    st.warning(
                        f"{safe_name}: "
                        f"{result.get('message', 'Processing failed')}"
                    )

            except Exception as exc:

                failed += 1

                try:
                    destination.unlink(missing_ok=True)
                except OSError:
                    st.warning(
                        f"Could not remove failed upload: "
                        f"{safe_name}"
                    )

                st.error(
                    f"Could not process {safe_name}: "
                    f"{type(exc).__name__}: {exc}"
                )

            progress.progress(
                (index + 1) / len(uploaded_files)
            )

        if successful:
            try:
                refresh_retriever()
            except Exception as exc:
                st.error(
                    "Documents were indexed, but keyword search "
                    f"could not refresh: {exc}"
                )

        st.divider()
        st.write(
            f"**Upload summary:** {successful} successful, "
            f"{failed} failed, {skipped} skipped."
        )

        st.rerun()

    st.divider()

    st.subheader("📚 Indexed Documents")

    current_sources = get_document_source_names()

    if not current_sources:

        st.info("No documents have been indexed yet.")

    else:

        st.caption(
            f"{len(current_sources)} document(s) available"
        )

        for source in current_sources:

            display_name = Path(source).name

            with st.container():

                st.markdown(
                    f"📄 **{display_name}**"
                )

                delete_key = (
                    "delete_"
                    + hashlib.sha256(
                        source.encode("utf-8")
                    ).hexdigest()[:16]
                )

                if st.button(
                    "Delete document",
                    key=delete_key,
                    use_container_width=True,
                ):

                    try:

                        deleted_count = (
                            vector_store.delete_document(source)
                        )

                        refresh_retriever()

                        # Delete the physical upload only when
                        # it is safely inside the upload directory.
                        upload_path = (
                            UPLOAD_DIR / Path(source).name
                        ).resolve()

                        upload_root = UPLOAD_DIR.resolve()

                        if (
                            upload_path.parent == upload_root
                            and upload_path.is_file()
                        ):
                            upload_path.unlink()

                        st.session_state.messages = []
                        st.session_state.last_citations = []
                        st.session_state.conversation_id = str(uuid4())

                        st.success(
                            f"Deleted {display_name}. "
                            f"Removed {deleted_count} indexed chunk(s)."
                        )

                        st.rerun()

                    except Exception as exc:

                        st.error(
                            f"Could not delete {display_name}: "
                            f"{type(exc).__name__}: {exc}"
                        )

    st.divider()

    if st.button(
        "Clear Chat History",
        use_container_width=True,
    ):

        st.session_state.messages = []
        st.session_state.last_citations = []
        st.session_state.conversation_id = str(uuid4())

        st.success("Chat history cleared.")
        st.rerun()


# ============================================================
# APPLICATION HEADER
# ============================================================

st.markdown(
    '<div class="main-title">📚 DocuMind</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'ENTERPRISE RETRIEVAL-AUGMENTED DOCUMENT INTELLIGENCE'
    '</div>',
    unsafe_allow_html=True,
)

st.write(
    "Upload documents, ask questions in natural language, "
    "and receive answers grounded in your document collection."
)


# ============================================================
# MAIN DASHBOARD
# ============================================================

indexed_sources = get_document_source_names()

col1, col2, col3 = st.columns(3)

col1.metric(
    "Documents Indexed",
    len(indexed_sources),
)

col2.metric(
    "Knowledge Chunks",
    vector_store.count,
)

latency_summary = latency_tracker.summary()

col3.metric(
    "Average Query Latency",
    f"{latency_summary['average_ms']:.1f} ms",
)


# ============================================================
# CHAT INTERFACE
# ============================================================

st.divider()

st.subheader("💬 Ask Your Documents")

if vector_store.count == 0:

    st.info(
        "Upload and process at least one PDF or DOCX document "
        "using the sidebar to begin."
    )


# ============================================================
# DISPLAY CONVERSATION HISTORY
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("citations"):
            render_citations(message["citations"])

        if message.get("timings_ms"):
            render_pipeline_timings(
                message["timings_ms"]
            )

        if message.get("retrieved_documents"):
            render_retrieval_debug(
                message["retrieved_documents"]
            )


# ============================================================
# ACCEPT NEW QUESTIONS
# ============================================================

question = st.chat_input(
    "Ask a question about your uploaded documents..."
)

if question:

    if vector_store.count == 0:

        st.warning(
            "Upload documents before asking questions."
        )

    else:

        st.session_state.messages.append({
            "role": "user",
            "content": question,
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                start_time = latency_tracker.start()

                try:

                    result = pipeline.ask(
                        question=question,
                        conversation_id=(
                            st.session_state.conversation_id
                        ),
                    )

                    latency = latency_tracker.stop(
                        start_time,
                        operation="document_question",
                        target_ms=5000,
                    )

                    answer = result.get(
                        "answer",
                        "No answer was generated.",
                    )

                    citations = result.get(
                        "citations",
                        [],
                    )

                    retrieved_documents = result.get(
                        "retrieved_documents",
                        [],
                    )

                    timings = result.get(
                        "timings_ms",
                        {},
                    )

                    st.markdown(answer)

                    if citations:
                        render_citations(citations)

                    st.caption(
                        f"Retrieved passages: "
                        f"{result.get('retrieval_count', 0)} | "
                        f"Response time: "
                        f"{latency['latency_ms']} ms"
                    )

                    render_pipeline_timings(timings)

                    render_retrieval_debug(
                        retrieved_documents
                    )

                    st.session_state.last_citations = citations

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "citations": citations,
                        "retrieved_documents": retrieved_documents,
                        "timings_ms": timings,
                    })

                except Exception as exc:

                    latency_tracker.stop(
                        start_time,
                        operation="failed_question",
                        target_ms=5000,
                    )

                    error_message = (
                        "I could not complete the document query."
                    )

                    st.error(error_message)

                    st.error(
                        f"Error: {type(exc).__name__}: {exc}"
                    )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_message,
                        "citations": [],
                        "retrieved_documents": [],
                    })

        st.rerun()


# ============================================================
# SYSTEM HEALTH MONITORING
# ============================================================

st.divider()

st.subheader("🖥️ System Health Monitoring")

try:

    metrics = monitor.get_snapshot()

    health_col1, health_col2, health_col3, health_col4 = (
        st.columns(4)
    )

    health_col1.metric(
        "CPU Usage",
        f"{metrics['cpu_percent']:.1f}%",
    )

    health_col2.metric(
        "RAM Usage",
        f"{metrics['ram_percent']:.1f}%",
    )

    health_col3.metric(
        "Process Memory",
        f"{metrics['process_memory_mb']:.1f} MB",
    )

    health_col4.metric(
        "Disk Usage",
        f"{metrics['disk_percent']:.1f}%",
    )

    st.write(
        f"**System Status:** {metrics['status']} | "
        f"**Available RAM:** {metrics['ram_available_gb']} GB | "
        f"**Free Disk:** {metrics['disk_free_gb']} GB"
    )

except Exception as exc:

    st.warning(
        f"System monitoring unavailable: {exc}"
    )


# ============================================================
# QUERY PERFORMANCE REPORT
# ============================================================

st.divider()

st.subheader("⚡ Query Performance Report")

latency_summary = latency_tracker.summary()

performance_col1, performance_col2, performance_col3 = (
    st.columns(3)
)

performance_col1.metric(
    "Queries Recorded",
    latency_summary["count"],
)

performance_col2.metric(
    "95th Percentile",
    f"{latency_summary['p95_ms']:.1f} ms",
)

performance_col3.metric(
    "Under 5 Seconds",
    f"{latency_summary['target_met_percent']:.1f}%",
)

with st.expander("View detailed latency statistics"):

    st.json(latency_summary)

    if latency_tracker.records:

        st.dataframe(
            latency_tracker.records,
            use_container_width=True,
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer-text">
        DocuMind | Enterprise Document Intelligence<br>
        Answers are generated from retrieved document evidence.
        Always verify important information against cited sources.
    </div>
    """,
    unsafe_allow_html=True,
)
