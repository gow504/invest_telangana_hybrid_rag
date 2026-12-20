from pathlib import Path
import os
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")

PROJECT_NAME = "Invest Telangana Global Summit 2026 - Hybrid RAG Assistant"
PDF_FILENAME = "Invest Telangana Global Summit 2026 Report.pdf"
PDF_URL = os.getenv(
    "PDF_URL",
    "https://raw.githubusercontent.com/list-tuple/Dec2026_Internship/main/Invest%20Telangana%20Global%20Summit%202026%20Report.pdf",
)
UPLOAD_DIR = ROOT_DIR / "data" / "uploads"
PDF_PATH = UPLOAD_DIR / PDF_FILENAME
VECTORSTORE_DIR = ROOT_DIR / "vectorstore"
LOG_DIR = ROOT_DIR / "logs"

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "6"))
RRF_K = int(os.getenv("RRF_K", "60"))
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "invest_telangana_report")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
BM25_TOKEN_PATTERN = r"(?u)\b\w+\b"

for directory in (UPLOAD_DIR, VECTORSTORE_DIR, LOG_DIR):
    directory.mkdir(parents=True, exist_ok=True)

if CHUNK_SIZE <= 0:
    raise ValueError("CHUNK_SIZE must be greater than zero.")
if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE.")
