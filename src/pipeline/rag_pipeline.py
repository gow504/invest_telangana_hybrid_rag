from pathlib import Path
from langchain_core.documents import Document
from config import PDF_PATH
from src.ingestion.pdf_loader import download_pdf, load_pdf
from src.ingestion.chunking import split_documents
from src.database.chroma_db import ChromaStore
from src.retrieval.retriever import HybridRetriever
from src.generation.llm import get_llm
from src.generation.prompt import SYSTEM_PROMPT
from src.utils.logger import get_logger

logger = get_logger(__name__)


class RAGPipeline:
    def __init__(self, store: ChromaStore | None = None):
        self.store = store or ChromaStore()
        self.retriever = HybridRetriever(self.store)

    def ingest(self, pdf_path: Path = PDF_PATH, download_if_missing: bool = True) -> dict:
        if not pdf_path.exists():
            if not download_if_missing:
                raise FileNotFoundError(f"Report PDF not found: {pdf_path}")
            download_pdf(destination=pdf_path)
        pages = load_pdf(pdf_path)
        chunks = split_documents(pages)
        added = self.store.add_documents(chunks)
        self.retriever.refresh_bm25()
        return {
            "pages": len(pages),
            "chunks": len(chunks),
            "indexed": added,
            "source": pdf_path.name,
        }

    def index_status(self) -> dict:
        docs = self.store.get_all_documents()
        pages = {doc.metadata.get("page") for doc in docs}
        return {"chunks": len(docs), "pages": len(pages), "indexed": bool(docs)}

    @staticmethod
    def _format_context(results: list[tuple[Document, float]]) -> str:
        blocks = []
        for index, (document, score) in enumerate(results, start=1):
            source = document.metadata.get("source", "Unknown source")
            page = document.metadata.get("page", "Unknown page")
            blocks.append(
                f"[Source {index}: {source}, page {page}, RRF score {score:.6f}]\n"
                f"{document.page_content}"
            )
        return "\n\n".join(blocks)

    @staticmethod
    def _extract_text(response: object) -> str:
        """Extract readable text from LangChain/Gemini response content.

        Gemini integrations may return content as a string, a list of typed
        blocks, or structured dictionaries. Ignore signatures and other
        non-text metadata so it is not shown to the user.
        """
        content = getattr(response, "content", response)

        if isinstance(content, str):
            return content.strip()

        if isinstance(content, dict):
            if content.get("type") == "text":
                return str(content.get("text", "")).strip()
            text_value = content.get("text")
            return str(text_value).strip() if text_value is not None else ""

        if isinstance(content, (list, tuple)):
            text_parts: list[str] = []
            for block in content:
                if isinstance(block, str):
                    text_parts.append(block)
                elif isinstance(block, dict) and block.get("type") == "text":
                    value = block.get("text")
                    if value is not None:
                        text_parts.append(str(value))
                elif getattr(block, "type", None) == "text":
                    value = getattr(block, "text", None)
                    if value is not None:
                        text_parts.append(str(value))
            return "\n".join(part.strip() for part in text_parts if part.strip())

        return str(content).strip() if content is not None else ""

    def ask(self, question: str) -> dict:
        question = question.strip()
        if not question:
            raise ValueError("Please enter a question.")

        self.retriever.refresh_bm25()
        results = self.retriever.retrieve(question)
        if not results:
            return {
                "answer": "This information was not found in the report.",
                "sources": [],
            }

        context = self._format_context(results)
        prompt = SYSTEM_PROMPT.format(context=context, question=question)
        response = get_llm().invoke(prompt)
        answer = self._extract_text(response)
        if not answer:
            answer = "The model returned no readable text. Please try again."

        sources = [
            {
                "source": doc.metadata.get("source", "Unknown"),
                "page": doc.metadata.get("page", "Unknown"),
                "rrf_score": score,
                "content": doc.page_content,
            }
            for doc, score in results
        ]
        return {"answer": answer, "sources": sources}
