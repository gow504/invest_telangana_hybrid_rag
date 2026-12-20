import streamlit as st
from config import PDF_PATH
from src.pipeline.rag_pipeline import RAGPipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)
st.set_page_config(page_title="Invest Telangana Hybrid RAG", page_icon="📘", layout="wide")
st.title("📘 Invest Telangana Global Summit 2026")
st.subheader("Hybrid RAG Assistant")
st.caption("Ask questions grounded in the reference report.")

@st.cache_resource
def get_pipeline():
    return RAGPipeline()

try:
    pipeline = get_pipeline()
    status = pipeline.index_status()
except Exception as exc:
    st.error(f"Could not initialize the RAG system: {exc}")
    st.stop()

with st.sidebar:
    st.header("Document index")
    st.write("**PDF:**", PDF_PATH.name)
    st.write("**Status:**", "Indexed" if status["indexed"] else "Not indexed")
    st.metric("Indexed chunks", status["chunks"])
    st.metric("Pages represented", status["pages"])
    if st.button("Download and index report", use_container_width=True):
        try:
            with st.spinner("Downloading, extracting, chunking and indexing PDF..."):
                result = pipeline.ingest(download_if_missing=True)
            st.success(f"Indexed {result['chunks']} chunks from {result['pages']} non-empty pages.")
            st.rerun()
        except Exception as exc:
            logger.exception("Ingestion failed")
            st.error(f"Ingestion failed: {exc}")
    if st.button("Index local PDF", use_container_width=True):
        try:
            with st.spinner("Indexing local PDF..."):
                result = pipeline.ingest(download_if_missing=False)
            st.success(f"Indexed {result['chunks']} chunks from {result['pages']} non-empty pages.")
            st.rerun()
        except Exception as exc:
            logger.exception("Local ingestion failed")
            st.error(f"Indexing failed: {exc}")

if not status["indexed"]:
    st.info("No document indexed yet. Use a sidebar button to index the report.")
else:
    st.success("Report index is ready.")

with st.form("question_form"):
    question = st.text_area("Ask a question about the report", height=90)
    submitted = st.form_submit_button("Get answer", type="primary")

if submitted:
    if not question.strip():
        st.warning("Please enter a question.")
    elif not status["indexed"]:
        st.warning("Index the PDF before asking questions.")
    else:
        try:
            with st.spinner("Searching the report and generating an answer..."):
                result = pipeline.ask(question)
            st.markdown("### Answer")
            st.write(result["answer"])
            st.markdown("### Retrieved sources")
            for i, source in enumerate(result["sources"], start=1):
                with st.expander(f"{i}. {source['source']} — page {source['page']} (RRF {source['rrf_score']:.6f})"):
                    st.write(source["content"])
        except Exception as exc:
            logger.exception("Question answering failed")
            st.error(f"Could not answer this question: {exc}")

st.divider()
st.caption("Verify important claims against the cited report pages.")
