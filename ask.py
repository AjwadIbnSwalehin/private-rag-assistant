"""Ask questions about your documents using a local LLM.

Usage:
    python ask.py "How much holiday are full-time workers entitled to?"
    python ask.py            (starts an interactive loop; press Enter on a blank line to quit)
"""
import sys
import time

import chromadb
import ollama

DB_DIR = "chroma_db"
COLLECTION = "docs"
EMBED_MODEL = "nomic-embed-text"   # must match the model used in ingest.py
CHAT_MODEL = "llama3.2"            # any chat model you've pulled with `ollama pull`
TOP_K = 4                          # how many chunks to give the model as context

PROMPT = """You are a helpful assistant that answers questions using ONLY the sources below.
If the sources do not contain the answer, say that you don't know. Do not make anything up.
After each fact, cite the source number it came from, like [1] or [2].

Sources:
{sources}

Question: {question}
Answer:"""


def answer(collection, question: str) -> None:
    start = time.perf_counter()

    # 1. Turn the question into an embedding, using the same model as the documents.
    question_embedding = ollama.embed(model=EMBED_MODEL, input=question)["embeddings"][0]

    # 2. Find the chunks whose embeddings are closest to the question's.
    results = collection.query(query_embeddings=[question_embedding], n_results=TOP_K)
    chunks = results["documents"][0]
    metadatas = results["metadatas"][0]

    # 3. Number the chunks so the model can cite them.
    sources = "\n\n".join(
        f"[{i}] (from {meta['source']})\n{chunk}"
        for i, (chunk, meta) in enumerate(zip(chunks, metadatas), start=1)
    )

    # 4. Ask the local LLM to answer from those chunks only.
    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": PROMPT.format(sources=sources, question=question)}],
        options={"temperature": 0},
    )
    elapsed = time.perf_counter() - start

    print("\n" + response["message"]["content"])
    print("\nSources:")
    for i, meta in enumerate(metadatas, start=1):
        print(f"  [{i}] {meta['source']} (chunk {meta['chunk']})")

    # Speed figures for your evaluation and slides.
    tokens = response["eval_count"]
    duration_ns = response["eval_duration"]
    speed = f", {tokens / (duration_ns / 1e9):.1f} tokens/sec" if tokens and duration_ns else ""
    print(f"\nAnswered in {elapsed:.1f}s{speed}\n")


def main() -> None:
    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        collection = client.get_collection(COLLECTION)
    except Exception:
        print("No documents indexed yet. Run `python ingest.py` first.")
        return

    if len(sys.argv) > 1:
        answer(collection, " ".join(sys.argv[1:]))
        return

    print("Ask a question about your documents (blank line to quit).")
    while True:
        question = input("\n> ").strip()
        if not question:
            break
        answer(collection, question)


if __name__ == "__main__":
    main()