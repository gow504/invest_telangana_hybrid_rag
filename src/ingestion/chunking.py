from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP

def split_documents(documents: list[Document], chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> list[Document]:
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Require chunk_size > chunk_overlap >= 0.")
    if not documents:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
        strip_whitespace=True,
    )
    chunks = splitter.split_documents(documents)
    unique = {}
    for chunk in chunks:
        metadata = dict(chunk.metadata)
        metadata.setdefault("source", "unknown")
        metadata.setdefault("page", 0)
        metadata.setdefault("start_index", 0)
        key = (metadata["source"], metadata["page"], metadata["start_index"], chunk.page_content)
        unique.setdefault(key, Document(page_content=chunk.page_content, metadata=metadata))
    return list(unique.values())
