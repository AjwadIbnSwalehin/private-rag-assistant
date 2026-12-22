from pathlib import Path
import hmac
import os
import chromadb
import streamlit as st

import ask
import ingest

st.title("Private Document Assistant")
ingest.DOCS_DIR.mkdir(exist_ok=True)

with st.sidebar:
    st.header("Admin")
    password = st.text_input("Admin password", type="password")
    expected = os.environ.get("ADMIN_PASSWORD", "")
    is_admin = bool(expected) and hmac.compare_digest(password.encode(), expected.encode())

    if password and not is_admin:
        st.error("Incorrect password")

    if is_admin:
        uploads = st.file_uploader("Add or update", type=["pdf", "txt", "md"],
                                   accept_multiple_files=True)
        managers_only = st.checkbox("Managers only")
        if uploads and st.button("Save and index"):
            folder = ingest.DOCS_DIR / "restricted" if managers_only else ingest.DOCS_DIR
            folder.mkdir(exist_ok=True)
            for file in uploads:
                (folder / Path(file.name).name).write_bytes(file.getvalue())
            with st.spinner("Indexing..."):
                ingest.main()
            st.success("Documents indexed")

        names = sorted(p.relative_to(ingest.DOCS_DIR).as_posix()
                       for p in ingest.DOCS_DIR.rglob("*") if p.is_file())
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
            text, metadatas, elapsed, stats = ask.get_answer(collection, question, include_restricted=is_admin)
        with st.chat_message("assistant"):
            st.write(text)
            st.caption(f"Answered in {elapsed:.1f}s · {stats['in']} tokens in · "
           f"{stats['out']} out · {stats['speed']:.0f} tokens/sec")
            with st.expander("Sources"):
                for i, meta in enumerate(metadatas, start=1):
                    st.write(f"[{i}] {meta['source']} (chunk {meta['chunk']})")