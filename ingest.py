"""Load documents, split them into chunks, embed them with Ollama and store them in ChromaDB.

Run this once, and again whenever you add or change documents in the docs/ folder.
"""
import time
from pathlib import Path

import chromadb
import ollama
from pypdf import PdfReader

DOCS_DIR = Path("docs")          # put your PDFs / .txt / .md files here
DB_DIR = "chroma_db"             # ChromaDB saves its data in this folder
COLLECTION = "docs"
EMBED_MODEL = "nomic-embed-text"
CHUNK_WORDS = 300                # roughly a few paragraphs per chunk
OVERLAP_WORDS = 50               # overlap so sentences aren't cut off between chunks
BATCH_SIZE = 32                  # how many chunks to embed per call to Ollama
SUPPORTED = {".pdf", ".txt", ".md"}


def read_file(path: Path) -> str:
    """Return the plain text of a PDF, .txt or .md file."""
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str) -> list[str]:
    """Split text into overlapping chunks of CHUNK_WORDS words."""
    words = text.split()
    step = CHUNK_WORDS - OVERLAP_WORDS
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + CHUNK_WORDS]))
        if start + CHUNK_WORDS >= len(words):
            break
    return chunks


def main() -> None:
    files = sorted(p for p in DOCS_DIR.rglob("*") if p.suffix.lower() in SUPPORTED)
    if not files:
        print(f"No documents found. Put PDF, .txt or .md files in the '{DOCS_DIR}' folder.")
        return

    client = chromadb.PersistentClient(path=DB_DIR)
    # Start fresh each time so re-running doesn't create duplicates.
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION)

    start_time = time.perf_counter()
    total_chunks = 0

    for path in files:
        chunks = chunk_text(read_file(path))
        if not chunks:
            print(f"  skipped {path.name} (no text found)")
            continue

        for b in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[b:b + BATCH_SIZE]
            embeddings = ollama.embed(model=EMBED_MODEL, input=batch)["embeddings"]
            collection.add(
                ids=[f"{path.name}-{b + i}" for i in range(len(batch))],
                documents=batch,
                embeddings=embeddings,
                metadatas=[{"source": path.name, "chunk": b + i} for i in range(len(batch))],
            )

        total_chunks += len(chunks)
        print(f"  {path.name}: {len(chunks)} chunks")

    elapsed = time.perf_counter() - start_time
    print(f"\nIndexed {total_chunks} chunks from {len(files)} files in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()