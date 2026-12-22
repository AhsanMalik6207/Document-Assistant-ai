# Streamlit AI Document Assistant

A small Retrieval-Augmented Generation (RAG) app. Upload PDF, DOCX, TXT or Markdown files, or load public Google Drive files/folders. The app extracts text, splits it into overlapping chunks, embeds the chunks once, searches them with FAISS plus keyword matching, and asks Groq to answer only from retrieved context.

## 1. Requirements

- Python 3.11 recommended (the FAISS and PyTorch dependency stack is simplest on Python 3.11).
- A Groq API key
- Public Google Drive sharing links for Drive import

## 2. Install

```bash
python -m venv .venv
```

Activate the environment, then:

```bash
pip install -r requirements.txt
```

## 3. Add your Groq API key

Create this file:

```text
.streamlit/secrets.toml
```

Add:

```toml
GROQ_API_KEY = "your_groq_api_key_here"
```

Do not commit `secrets.toml` to GitHub. Alternatively, set the `GROQ_API_KEY` environment variable.

## 4. Run the app

```bash
streamlit run app.py
```

## 5. How to use

1. Upload one or more PDF, DOCX, TXT or MD files.
2. Optionally paste a public Google Drive file or folder URL.
3. Click **Process documents**.
4. Review extracted document information and the chunk count.
5. Ask a question. The app shows its answer and the exact retrieved text chunks beneath it.

## How the pipeline works

1. **Extraction:** PDF extraction keeps a separate record for each page. DOCX, TXT and MD are extracted as text; page numbers are not available for these formats.
2. **Chunking:** Text is split into 900-character chunks with 150 characters of overlap.
3. **Embeddings:** `all-MiniLM-L6-v2` creates one vector per chunk.
4. **FAISS:** normalized vectors are stored in an inner-product FAISS index (equivalent to cosine similarity for normalized vectors).
5. **Keyword search:** important question words are matched against each chunk.
6. **Hybrid search:** semantic and keyword scores are combined to rank chunks.
7. **Groq:** the question and retrieved chunks are sent to Groq. The system prompt instructs the model to use only that context.

## Reuse and performance

- The embedding model is cached with `st.cache_resource`.
- Processed chunks, FAISS index and a document fingerprint are kept in Streamlit session state.
- Asking another question reuses the existing index; it does not re-embed the documents.
- If you replace the documents, click **Process documents** again to rebuild the index.

## Google Drive notes

- Only files shared as **Anyone with the link** can be downloaded without Google sign-in.
- Supported extensions: `.pdf`, `.docx`, `.txt`, `.md`.
- Folder import uses `gdown`; very large folders or Google Drive quota/permission limits may prevent download.
- Duplicate filenames from local uploads and Drive can appear as separate sources.

## Limitations

- Scanned/image-only PDFs are not OCR'd. They may produce no extracted text.
- DOCX, TXT and Markdown do not have reliable page numbers, so their source page is shown as unavailable.
- The app is intentionally a simple single-user/session demonstration, not a production document store.
- Groq model availability can change. The app defaults to `openai/gpt-oss-120b`, a Groq production model recommended as the replacement for the retired Llama 3.3 70B model. Check Groq's live model catalog if model availability changes.

## Project files

```text
.
├── app.py
├── requirements.txt
└── README.md
```
