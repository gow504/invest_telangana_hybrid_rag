import re
from collections import defaultdict
from typing import Iterable
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from config import RETRIEVAL_K, RRF_K, BM25_TOKEN_PATTERN
from src.database.chroma_db import ChromaStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

def tokenize(text: str) -> list[str]:
    return re.findall(BM25_TOKEN_PATTERN, text.lower())

def _chunk_key(document: Document) -> str:
    metadata = document.metadata
    return str(metadata.get("chunk_id") or f"{metadata.get('source','')}|{metadata.get('page','')}|{metadata.get('start_index','')}|{document.page_content}")

def reciprocal_rank_fusion(ranked_lists: Iterable[list[Document]], top_k: int = RETRIEVAL_K, rrf_k: int = RRF_K) -> list[tuple[Document, float]]:
    scores = defaultdict(float)
    docs = {}
    for ranked_docs in ranked_lists:
        for rank, document in enumerate(ranked_docs, start=1):
            key = _chunk_key(document)
            scores[key] += 1.0 / (rrf_k + rank)
            docs.setdefault(key, document)
    ordered = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [(docs[key], scores[key]) for key in ordered[:top_k]]

class HybridRetriever:
    def __init__(self, store: ChromaStore, top_k: int = RETRIEVAL_K, rrf_k: int = RRF_K):
        self.store = store
        self.top_k = top_k
        self.rrf_k = rrf_k
        self._bm25_docs = []
        self._bm25 = None
        self.refresh_bm25()

    def refresh_bm25(self) -> None:
        self._bm25_docs = self.store.get_all_documents()
        corpus = [tokenize(doc.page_content) for doc in self._bm25_docs]
        self._bm25 = BM25Okapi(corpus) if corpus and any(corpus) else None
        logger.info("Rebuilt BM25 index from %s Chroma documents", len(self._bm25_docs))

    def dense_retrieve(self, query: str, k: int | None = None) -> list[Document]:
        results = self.store.similarity_search(query, k=k or self.top_k)
        return [document for document, _distance in results]

    def bm25_retrieve(self, query: str, k: int | None = None) -> list[Document]:
        if self._bm25 is None or not self._bm25_docs:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        limit = k or self.top_k
        return [self._bm25_docs[i] for i in indices[:limit] if scores[i] > 0]

    def retrieve(self, query: str) -> list[tuple[Document, float]]:
        return reciprocal_rank_fusion(
            [self.dense_retrieve(query), self.bm25_retrieve(query)],
            top_k=self.top_k,
            rrf_k=self.rrf_k,
        )
