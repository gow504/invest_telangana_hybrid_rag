from pathlib import Path
import requests
from pypdf import PdfReader
from langchain_core.documents import Document
from config import PDF_PATH, PDF_URL
from src.utils.logger import get_logger

logger = get_logger(__name__)

def download_pdf(url: str = PDF_URL, destination: Path = PDF_PATH) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 8:
        _validate_pdf(destination)
        return destination
    logger.info("Downloading reference PDF from %s", url)
    response = requests.get(url, timeout=(15, 120), stream=True)
    response.raise_for_status()
    with destination.open("wb") as output:
        for block in response.iter_content(chunk_size=1024 * 128):
            if block:
                output.write(block)
    try:
        _validate_pdf(destination)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return destination

def _validate_pdf(path: Path) -> None:
    if not path.exists() or path.stat().st_size < 8:
        raise ValueError(f"PDF is missing or empty: {path}")
    with path.open("rb") as handle:
        if not handle.read(5).startswith(b"%PDF-"):
            raise ValueError(f"Not a valid PDF: {path}")
    reader = PdfReader(str(path))
    if not reader.pages:
        raise ValueError("The PDF contains no pages.")

def load_pdf(path: Path = PDF_PATH) -> list[Document]:
    _validate_pdf(path)
    reader = PdfReader(str(path))
    documents = []
    for page_index, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if not text:
            logger.warning("Skipping empty PDF page %s", page_index + 1)
            continue
        documents.append(Document(
            page_content=text,
            metadata={"source": path.name, "page": page_index + 1, "page_index": page_index},
        ))
    if not documents:
        raise ValueError("No extractable text was found in the PDF.")
    logger.info("Extracted text from %s non-empty pages", len(documents))
    return documents
