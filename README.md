# Invest Telangana Global Summit 2026 — Hybrid RAG Assistant

A local Streamlit application that downloads the reference report, chunks it, indexes it in persistent ChromaDB, retrieves with dense vector search + BM25, fuses rankings with Reciprocal Rank Fusion (RRF), and answers with Gemini using retrieved passages only.

## Requirements
- Python 3.10–3.12 recommended. Python 3.13 may work, but ML dependencies can vary by platform.
- A Google Gemini API key from Google AI Studio.
- Internet access for the first PDF and Hugging Face model downloads.

## Setup (Windows PowerShell)
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Configure Gemini
Copy `.env.example` to `.env`, then set:
```env
GOOGLE_API_KEY=your_real_api_key_here
```
Do not commit `.env` to GitHub.

## Run
```powershell
streamlit run app.py
```
On first run, choose **Download and index report**. The PDF is downloaded into `data/uploads/`, validated, extracted page-by-page, chunked and stored in `vectorstore/`.

## Tests
```powershell
pytest -q
```
Unit tests mock external services where applicable; they do not require a Gemini API key.

## Retrieval overview
1. PDF text extraction preserves source filename and 1-based page number.
2. Recursive chunking defaults to 1,000 characters with 200-character overlap.
3. Hugging Face embeddings are stored in persistent ChromaDB.
4. Dense retrieval and BM25 keyword retrieval are fused with RRF.
5. BM25 is rebuilt in memory from persisted Chroma documents; it is not separately persisted.
6. Gemini receives only retrieved context and the user's question.

The PDF is not bundled in the repository. The app downloads it on first indexing or you can supply it manually.
