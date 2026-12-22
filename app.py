from pathlib import Path

import chromadb
import streamlit as st

import ask
import ingest

st.title("Private Document Assistant")
ingest.DOCS_DIR.mkdir(exist_ok=True)

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Add or update", type=["pdf", "txt", "md"],
                               accept_multiple_files=True)
    if uploads and st.button("Save and index"):
        for file in uploads:
            # .name strips any folder path from the filename
            (ingest.DOCS_DIR / Path(file.name).name).write_bytes(file.getvalue())
        with st.spinner("Indexing..."):
            ingest.main()
        st.success("Documents indexed")

    names = sorted(p.name for p in ingest.DOCS_DIR.iterdir() if p.is_file())
    choice = st.selectbox("Remove a document", names, index=None)
    if choice and st.button("Remove"):
        (ingest.DOCS_DIR / choice).unlink()
        ingest.main()
        st.rerun()

client = chromadb.PersistentClient(path=ask.DB_DIR)
collection = client.get_or_create_collection(ask.COLLECTION)
question = st.chat_input("Ask a question about your documents")

if question:
    if collection.count() == 0:
        st.warning("Add some documents first.")
    else:
        st.chat_message("user").write(question)
        with st.spinner("Searching your documents..."):
            text, metadatas, elapsed = ask.get_answer(collection, question)
        with st.chat_message("assistant"):
            st.write(text)
            st.caption(f"Answered in {elapsed:.1f}s")
            with st.expander("Sources"):
                for i, meta in enumerate(metadatas, start=1):
                    st.write(f"[{i}] {meta['source']} (chunk {meta['chunk']})")