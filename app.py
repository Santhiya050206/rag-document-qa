"""Streamlit interface: upload PDFs, ask questions, see answers with sources."""
import streamlit as st
from dotenv import load_dotenv

from rag import answer_question, build_index, get_embeddings, get_llm, load_pdfs, split_documents

load_dotenv()

st.set_page_config(page_title="AI Document Q&A Assistant", page_icon="📄")
st.title("📄 AI Document Q&A Assistant")
st.caption("Upload PDFs and ask questions. Answers come only from your documents.")


@st.cache_resource(show_spinner="Loading embedding model (first run downloads it)...")
def load_embeddings():
    return get_embeddings()


st.session_state.setdefault("index", None)
st.session_state.setdefault("messages", [])

# ---- Sidebar: upload and process documents ----
with st.sidebar:
    st.header("1. Upload documents")
    files = st.file_uploader("PDF files", type="pdf", accept_multiple_files=True)
    if st.button("Process documents", type="primary"):
        if not files:
            st.warning("Please upload at least one PDF.")
        else:
            with st.spinner("Reading, chunking and indexing..."):
                docs = load_pdfs(files)
                if not docs:
                    st.error("No text found. Scanned/image-only PDFs are not supported.")
                else:
                    chunks = split_documents(docs)
                    st.session_state.index = build_index(chunks, load_embeddings())
                    st.session_state.messages = []
                    st.success(f"Indexed {len(files)} file(s) into {len(chunks)} chunks.")

# ---- Main area: chat ----
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption("Sources: " + ", ".join(msg["sources"]))

question = st.chat_input("Ask a question about your documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if st.session_state.index is None:
            reply, source_labels, chunks = "Please upload and process a PDF first.", [], []
        else:
            try:
                with st.spinner("Thinking..."):
                    reply, chunks = answer_question(st.session_state.index, get_llm(), question)
                source_labels = sorted(
                    {f"{d.metadata['source']} (page {d.metadata['page']})" for d in chunks}
                )
            except Exception as e:  # e.g. missing API key
                reply, source_labels, chunks = f"Error: {e}", [], []

        st.markdown(reply)
        if source_labels:
            st.caption("Sources: " + ", ".join(source_labels))
            with st.expander("Show retrieved text"):
                for d in chunks:
                    st.markdown(f"**{d.metadata['source']} – page {d.metadata['page']}**")
                    st.text(d.page_content)

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": source_labels}
    )