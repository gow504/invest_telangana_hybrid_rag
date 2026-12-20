import hashlib
from pathlib import Path
from langchain_core.documents import Document
from langchain_chroma import Chroma
from config import VECTORSTORE_DIR, COLLECTION_NAME
from src.embeddings.embedding_model import get_embedding_model
from src.utils.logger import get_logger

logger = get_logger(__name__)

class ChromaStore:
    def __init__(self, persist_directory: Path = VECTORSTORE_DIR):
        self.embedding_function = get_embedding_model()
        self.vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=str(persist_directory),
            embedding_function=self.embedding_function,
        )

    @staticmethod
    def document_id(document: Document) -> str:
        metadata = document.metadata
        identity = "|".join([
            str(metadata.get("source", "")),
            str(metadata.get("page", "")),
            str(metadata.get("start_index", "")),
            document.page_content,
        ])
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    def add_documents(self, documents: list[Document]) -> int:
        if not documents:
            return 0
        ids = [self.document_id(doc) for doc in documents]
        self.vectorstore.add_documents(documents=documents, ids=ids)
        logger.info("Upserted %s chunks into ChromaDB", len(documents))
        return len(documents)

    def similarity_search(self, query: str, k: int = 6):
        return self.vectorstore.similarity_search_with_score(query, k=k)

    def get_all_documents(self) -> list[Document]:
        result = self.vectorstore.get(include=["documents", "metadatas"])
        docs = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        ids = result.get("ids") or []
        return [
            Document(page_content=content, metadata={**(metadata or {}), "chunk_id": ids[index]})
            for index, (content, metadata) in enumerate(zip(docs, metadatas))
            if content
        ]

    def count(self) -> int:
        return len(self.get_all_documents())

    def clear(self) -> None:
        self.vectorstore.reset_collection()
