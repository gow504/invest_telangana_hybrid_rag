from langchain_core.documents import Document
from src.ingestion.chunking import split_documents
from src.retrieval.retriever import reciprocal_rank_fusion, tokenize

def test_empty_documents_return_empty_chunks():
    assert split_documents([]) == []

def test_chunking_preserves_source_and_page():
    source = Document(page_content=("Telangana investment report. " * 100), metadata={"source": "report.pdf", "page": 4})
    chunks = split_documents([source], chunk_size=120, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "report.pdf" for chunk in chunks)
    assert all(chunk.metadata["page"] == 4 for chunk in chunks)
    assert all("start_index" in chunk.metadata for chunk in chunks)
    assert all(len(chunk.page_content) <= 120 for chunk in chunks)

def test_tokenizer_handles_terms_and_numbers():
    assert tokenize("AI investment 2026") == ["ai", "investment", "2026"]

def test_rrf_fuses_rankings_and_deduplicates():
    shared = Document(page_content="shared", metadata={"chunk_id": "shared"})
    dense_only = Document(page_content="dense", metadata={"chunk_id": "dense"})
    sparse_only = Document(page_content="sparse", metadata={"chunk_id": "sparse"})
    fused = reciprocal_rank_fusion([[shared, dense_only], [shared, sparse_only]], top_k=3, rrf_k=60)
    assert len(fused) == 3
    assert fused[0][0].metadata["chunk_id"] == "shared"
    assert fused[0][1] > fused[1][1]

def test_rrf_preserves_metadata():
    doc = Document(page_content="investment", metadata={"source": "report.pdf", "page": 2, "chunk_id": "a"})
    fused = reciprocal_rank_fusion([[doc]], top_k=1)
    assert fused[0][0].metadata["page"] == 2
