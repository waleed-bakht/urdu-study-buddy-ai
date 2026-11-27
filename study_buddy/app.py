import streamlit as st
from study_buddy.chatbot import generate_answer
from study_buddy.config import EMBEDDING_MODEL, TOP_K
from study_buddy.documents import chunk_pages, extract_document
from study_buddy.retrieval import FaissRetriever

st.set_page_config(page_title="Study Buddy", page_icon="📚", layout="wide")
st.title("📚 Urdu / Roman Urdu Study Buddy")
st.caption("Ask questions from your course PDFs and text files. Uploads stay in this session.")

if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Your study material")
    uploads = st.file_uploader("Upload PDF or TXT files", type=["pdf", "txt"], accept_multiple_files=True)
    if st.button("Index documents", type="primary", disabled=not uploads):
        try:
            with st.spinner("Reading documents and preparing multilingual search…"):
                retriever = FaissRetriever(EMBEDDING_MODEL)
                for upload in uploads:
                    import tempfile
                    from pathlib import Path
                    suffix = Path(upload.name).suffix
                    if suffix.lower() == ".pdf":
                        # Read the upload bytes directly; on Windows the still-open
                        # NamedTemporaryFile can be inaccessible to PyMuPDF by path.
                        pages = extract_document(upload.getvalue(), source=upload.name)
                    else:
                        with tempfile.NamedTemporaryFile(suffix=suffix) as temp:
                            temp.write(upload.getvalue()); temp.flush()
                            pages = extract_document(Path(temp.name))
                    chunks = chunk_pages(pages)
                    # Replace temporary filename with the actual uploaded filename for citations.
                    for chunk in chunks:
                        chunk.source = upload.name
                    retriever.add(chunks)
                st.session_state.retriever = retriever
            st.success(f"Indexed {len(retriever.chunks)} text chunks.")
        except Exception as exc:
            st.error(str(exc))
    st.caption(f"Embedding model: `{EMBEDDING_MODEL}`")
    st.caption("Scanned image-only PDFs need OCR before upload.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask in English, اردو, or Roman Urdu…")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        if st.session_state.retriever is None:
            st.info("Upload and index your study material first.")
        else:
            try:
                from study_buddy.classifier import classify_query
                intent = classify_query(question)
                results = st.session_state.retriever.search(question, TOP_K)
                if not results or results[0]["score"] < 0.15:
                    answer = "I could not find relevant information in the indexed documents. Try another question or upload the relevant notes."
                else:
                    answer, sources = generate_answer(question, results, intent)
                    answer += "\n\n**Sources**\n" + "\n".join(
                        f"- {s['source']}" + (f", page {s['page']}" if s.get("page") else "") + f" [Source {s['number']}]" for s in sources
                    )
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as exc:
                st.error(str(exc))

