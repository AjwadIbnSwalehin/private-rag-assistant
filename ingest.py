"""Keep the ChromaDB index in step with the docs/ folder."""
import hashlib
import time
from pathlib import Path

import chromadb
import ollama
from pypdf import PdfReader

DOCS_DIR = Path("docs")
DB_DIR = "chroma_db"
COLLECTION = "docs"
EMBED_MODEL = "nomic-embed-text"
CHUNK_WORDS = 300
OVERLAP_WORDS = 50
BATCH_SIZE = 32
SUPPORTED = {".pdf", ".txt", ".md"}


def read_file(path):
    if path.suffix.lower() == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text):
    words = text.split()
    chunks = []
    for start in range(0, len(words), CHUNK_WORDS - OVERLAP_WORDS):
        chunks.append(" ".join(words[start:start + CHUNK_WORDS]))
        if start + CHUNK_WORDS >= len(words):
            break
    return chunks


def fingerprint(path):
    """Changes if the file's contents or the indexing settings change."""
    settings = f"{EMBED_MODEL}-{CHUNK_WORDS}-{OVERLAP_WORDS}-v2".encode()
    return hashlib.sha256(path.read_bytes() + settings).hexdigest()


def main():
    if not DOCS_DIR.is_dir():
        print("No docs folder found. Run this from your project folder.")
        return
    start_time = time.perf_counter()
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_or_create_collection(COLLECTION)

    stored = collection.get(include=["metadatas"])["metadatas"]
    indexed = {m["source"]: m.get("hash") for m in stored}
    files = {p.relative_to(DOCS_DIR).as_posix(): p
             for p in DOCS_DIR.rglob("*") if p.suffix.lower() in SUPPORTED}

    for name in indexed.keys() - files.keys():
        collection.delete(where={"source": name})
        print(f"  removed   {name}")

    unchanged = 0
    for name, path in sorted(files.items()):
        file_hash = fingerprint(path)
        if indexed.get(name) == file_hash:
            unchanged += 1
            continue

        chunks = chunk_text(read_file(path))
        embeddings = []
        for b in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[b:b + BATCH_SIZE]
            embeddings += ollama.embed(model=EMBED_MODEL, input=batch)["embeddings"]

        status = "updated" if name in indexed else "added"
        collection.delete(where={"source": name})  # drop the old version
        if not chunks:
            print(f"  skipped   {name} (no text found)")
            continue
        collection.add(
            ids=[f"{name}-{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=embeddings,
            metadatas=[{"source": name, "chunk": i, "hash": file_hash,
                        "restricted": name.startswith("restricted/")}
                        for i in range(len(chunks))],
        )
        print(f"  {status:9} {name}")

    print(f"\n{unchanged} unchanged. Done in {time.perf_counter() - start_time:.1f}s.")


if __name__ == "__main__":
    main()