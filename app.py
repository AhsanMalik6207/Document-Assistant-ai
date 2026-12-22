import hashlib
import io
import os
import re
import tempfile
from pathlib import Path

import faiss
import gdown
import numpy as np
import streamlit as st
import fitz  # PyMuPDF
from docx import Document
from groq import Groq
from sentence_transformers import SentenceTransformer


# ----------------------------- App configuration -----------------------------
st.set_page_config(page_title="AI Document Assistant", page_icon="📚", layout="wide")
st.title("📚 AI Document Assistant")
st.write("Upload documents or load public Google Drive files, then ask questions using their content.")

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL_NAME = "openai/gpt-oss-120b"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 5


# ----------------------------- Text extraction -------------------------------
def extract_pdf(file_bytes: bytes, filename: str) -> list[dict]:
    """Extract one record per PDF page. Page numbers are 1-based."""
    records = []
    with fitz.open(stream=file_bytes, filetype="pdf") as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                records.append({"filename": filename, "page": page_number, "text": text})
    return records


def extract_docx(file_bytes: bytes, filename: str) -> list[dict]:
    """Extract paragraphs and tables from a DOCX document."""
    document = Document(io.BytesIO(file_bytes))
    parts = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            line = " | ".join(value for value in cells if value)
            if line:
                parts.append(line)
    text = "\n".join(parts).strip()
    return [{"filename": filename, "page": None, "text": text}] if text else []


def extract_text_file(file_bytes: bytes, filename: str) -> list[dict]:
    """Extract UTF-8 text, replacing undecodable bytes safely."""
    text = file_bytes.decode("utf-8-sig", errors="replace").strip()
    return [{"filename": filename, "page": None, "text": text}] if text else []


def extract_md(file_bytes: bytes, filename: str) -> list[dict]:
    """Markdown is text; preserve its headings and formatting markers."""
    return extract_text_file(file_bytes, filename)


def extract_document(file_bytes: bytes, filename: str) -> list[dict]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(file_bytes, filename)
    if suffix == ".docx":
        return extract_docx(file_bytes, filename)
    if suffix == ".txt":
        return extract_text_file(file_bytes, filename)
    if suffix == ".md":
        return extract_md(file_bytes, filename)
    raise ValueError(f"Unsupported file type: {suffix or 'no extension'}")


# -------------------------------- Chunking ------------------------------------
def split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE,
                      overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text by character count with overlap, preferring word boundaries."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + chunk_size // 2:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def build_chunks(records: list[dict]) -> list[dict]:
    chunks = []
    for record in records:
        for chunk_number, chunk_text in enumerate(split_into_chunks(record["text"])):
            chunks.append({
                "filename": record["filename"],
                "page": record.get("page"),
                "chunk_number": chunk_number + 1,
                "text": chunk_text,
            })
    return chunks


# -------------------------- Embedding and indexing ----------------------------
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def make_index(chunks: list[dict]) -> tuple[faiss.Index, np.ndarray]:
    model = load_embedding_model()
    texts = [item["text"] for item in chunks]
    vectors = model.encode(
        texts, convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=False
    ).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index, vectors


def semantic_search(question: str, index: faiss.Index, chunks: list[dict],
                    limit: int = TOP_K) -> dict[int, float]:
    model = load_embedding_model()
    query_vector = model.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    count = min(limit * 3, len(chunks))
    scores, indices = index.search(query_vector, count)
    return {
        int(idx): float(score)
        for idx, score in zip(indices[0], scores[0]) if idx >= 0
    }


# ------------------------------ Hybrid search ---------------------------------
STOP_WORDS = {
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be",
    "been", "being", "to", "of", "in", "on", "for", "with", "about", "what",
    "when", "where", "who", "why", "how", "does", "do", "did", "can", "could",
    "would", "should", "please", "explain", "tell", "me", "this", "that"
}


def important_words(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z0-9_]+", text.lower())
    return {word for word in words if len(word) > 1 and word not in STOP_WORDS}


def hybrid_search(question: str, index: faiss.Index, chunks: list[dict],
                  limit: int = TOP_K) -> list[dict]:
    semantic_scores = semantic_search(question, index, chunks, limit)
    query_words = important_words(question)
    keyword_scores = {}
    for idx, chunk in enumerate(chunks):
        chunk_words = important_words(chunk["text"])
        if query_words:
            keyword_scores[idx] = len(query_words & chunk_words) / len(query_words)
        else:
            keyword_scores[idx] = 0.0

    # Min-max normalize semantic scores among retrieved candidates.
    candidates = set(semantic_scores)
    candidates.update(
        idx for idx, score in keyword_scores.items() if score > 0
    )
    if not candidates:
        return []

    semantic_values = [semantic_scores.get(idx, 0.0) for idx in candidates]
    low, high = min(semantic_values), max(semantic_values)
    ranked = []
    for idx in candidates:
        sem = semantic_scores.get(idx, 0.0)
        sem_norm = (sem - low) / (high - low) if high > low else (1.0 if sem else 0.0)
        key_norm = keyword_scores.get(idx, 0.0)
        combined = 0.70 * sem_norm + 0.30 * key_norm
        ranked.append((combined, idx))
    ranked.sort(reverse=True)
    results = []
    for score, idx in ranked[:limit]:
        result = dict(chunks[idx])
        result["score"] = score
        results.append(result)
    return results


# ----------------------------- Google Drive ----------------------------------
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def load_drive_files(drive_url: str) -> list[tuple[str, bytes]]:
    """Download a public Drive file or folder using gdown."""
    with tempfile.TemporaryDirectory() as temp_dir:
        url = drive_url.strip()
        folder_id_match = re.search(r"/folders/([a-zA-Z0-9_-]+)", url)
        if folder_id_match:
            downloaded = gdown.download_folder(
                url=url, output=temp_dir, quiet=True, use_cookies=False
            )
            if not downloaded:
                raise RuntimeError(
                    "Could not download the Drive folder. Check that link sharing "
                    "is set to 'Anyone with the link'."
                )
        else:
            # Let gdown use the filename supplied by Google Drive so the
            # downloaded file keeps its extension for format detection.
            result = gdown.download(url=url, output=None, quiet=True, fuzzy=True)
            if not result:
                raise RuntimeError(
                    "Could not download the Drive file. Check the link and its "
                    "sharing permissions."
                )
            downloaded_path = Path(result)
            if downloaded_path.exists():
                target_path = Path(temp_dir) / downloaded_path.name
                target_path.write_bytes(downloaded_path.read_bytes())
                downloaded_path.unlink(missing_ok=True)

        found = []
        for path in Path(temp_dir).rglob("*"):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                found.append((path.name, path.read_bytes()))
        if not found:
            raise RuntimeError("No supported PDF, DOCX, TXT or MD files were found.")
        return found


def fingerprint_documents(documents: list[tuple[str, bytes]]) -> str:
    digest = hashlib.sha256()
    for filename, data in sorted(documents, key=lambda item: item[0]):
        digest.update(filename.encode("utf-8"))
        digest.update(data)
    return digest.hexdigest()


# ------------------------------- Session state -------------------------------
for key, default in {
    "chunks": [],
    "index": None,
    "fingerprint": None,
    "document_info": [],
    "processing_error": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# --------------------------------- Sidebar ------------------------------------
with st.sidebar:
    st.header("Settings")
    st.caption(f"Embedding model: `{EMBEDDING_MODEL_NAME}`")
    st.caption(f"Groq model: `{GROQ_MODEL_NAME}`")
    st.caption("Make sure GROQ_API_KEY is set in `.streamlit/secrets.toml`.")


# ------------------------------ Document input --------------------------------
st.subheader("1. Add documents")
uploaded_files = st.file_uploader(
    "Upload PDF, DOCX, TXT or MD files",
    type=["pdf", "docx", "txt", "md"],
    accept_multiple_files=True,
)
drive_url = st.text_input(
    "Or paste a public Google Drive file/folder link",
    placeholder="https://drive.google.com/file/d/... or /drive/folders/..."
)
process_button = st.button("Process documents", type="primary")

if process_button:
    source_documents: list[tuple[str, bytes]] = []
    for uploaded in uploaded_files or []:
        source_documents.append((uploaded.name, uploaded.getvalue()))

    if drive_url.strip():
        with st.spinner("Downloading Google Drive files..."):
            try:
                source_documents.extend(load_drive_files(drive_url))
            except Exception as exc:
                st.error(f"Google Drive error: {exc}")

    if not source_documents:
        st.warning("Upload at least one document or provide a public Google Drive link.")
    else:
        fingerprint = fingerprint_documents(source_documents)
        if fingerprint == st.session_state.fingerprint and st.session_state.index is not None:
            st.success("These documents are already processed. Reusing the existing index.")
        else:
            all_records = []
            document_info = []
            errors = []
            for filename, file_bytes in source_documents:
                try:
                    extracted = extract_document(file_bytes, filename)
                    all_records.extend(extracted)
                    document_info.append({
                        "filename": filename,
                        "characters": sum(len(record["text"]) for record in extracted),
                        "pages": len(extracted) if Path(filename).suffix.lower() == ".pdf" else None,
                    })
                except Exception as exc:
                    errors.append(f"{filename}: {exc}")

            chunks = build_chunks(all_records)
            if not chunks:
                st.error("No text could be extracted. The files may be empty or scanned images.")
            else:
                try:
                    with st.spinner("Creating embeddings and building the search index..."):
                        index, _ = make_index(chunks)
                    st.session_state.chunks = chunks
                    st.session_state.index = index
                    st.session_state.fingerprint = fingerprint
                    st.session_state.document_info = document_info
                    st.success(f"Processed {len(document_info)} document(s) into {len(chunks)} chunks.")
                except Exception as exc:
                    st.error(f"Could not build the search index: {exc}")
            for error in errors:
                st.warning(error)


# -------------------------------- Document info -------------------------------
if st.session_state.document_info:
    st.subheader("2. Extracted document information")
    st.dataframe(st.session_state.document_info, use_container_width=True, hide_index=True)
    st.write(f"**Total chunks created:** {len(st.session_state.chunks)}")
    with st.expander("Preview text chunks"):
        for item in st.session_state.chunks[:10]:
            page_label = f" | Page {item['page']}" if item["page"] else ""
            st.markdown(f"**{item['filename']}{page_label} — Chunk {item['chunk_number']}**")
            st.write(item["text"])


# -------------------------------- Ask question --------------------------------
st.subheader("3. Ask a question")
question = st.text_input("Ask something about your documents", placeholder="What are the main points?")
ask_button = st.button("Ask AI")

if ask_button:
    if not st.session_state.chunks or st.session_state.index is None:
        st.warning("Please process documents before asking a question.")
    elif not question.strip():
        st.warning("Please enter a question.")
    else:
        api_key = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))
        if not api_key:
            st.error(
                "Groq API key not found. Add GROQ_API_KEY to "
                "`.streamlit/secrets.toml` or your environment variables."
            )
        else:
            try:
                with st.spinner("Searching documents and generating an answer..."):
                    sources = hybrid_search(
                        question, st.session_state.index, st.session_state.chunks
                    )
                    if not sources:
                        st.warning("No relevant text chunks were found in the documents.")
                    else:
                        context = "\n\n".join(
                            f"[Source {i} | File: {item['filename']} | Page: "
                            f"{item['page'] if item['page'] is not None else 'N/A'}]\n"
                            f"{item['text']}"
                            for i, item in enumerate(sources, start=1)
                        )
                        client = Groq(api_key=api_key)
                        completion = client.chat.completions.create(
                            model=GROQ_MODEL_NAME,
                            messages=[
                                {
                                    "role": "system",
                                    "content": (
                                        "You are a document question-answering assistant. "
                                        "Answer using only the supplied document context. "
                                        "Do not use outside knowledge or make up facts. "
                                        "If the context does not contain the answer, say: "
                                        "'I could not find that information in the provided documents.' "
                                        "When possible, mention the source filename and page."
                                    ),
                                },
                                {
                                    "role": "user",
                                    "content": f"DOCUMENT CONTEXT:\n{context}\n\nQUESTION:\n{question}",
                                },
                            ],
                            temperature=0.1,
                        )
                        st.markdown("### Answer")
                        st.write(completion.choices[0].message.content)
                        st.markdown("### Retrieved sources")
                        for i, item in enumerate(sources, start=1):
                            page_label = item["page"] if item["page"] is not None else "Not available"
                            with st.expander(
                                f"{i}. {item['filename']} | Page: {page_label} "
                                f"| Chunk: {item['chunk_number']} | Score: {item['score']:.3f}",
                                expanded=(i == 1),
                            ):
                                st.write(item["text"])
            except Exception as exc:
                st.error(f"Something went wrong while answering: {exc}")


st.divider()
st.caption(
    "Note: Google Drive files must be shared publicly ('Anyone with the link'). "
    "Scanned PDFs need OCR, which is not included in this simple version."
)
