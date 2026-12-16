"""app.py - Streamlit UI: chat with PDFs, saved history, follow-ups, study tools."""

import hashlib
import io
import shutil

import streamlit as st

import database as db
from embeddings import build_index, load_index, save_index
from llm import NOT_FOUND, ask_llm, get_api_key, rewrite_question
from loader import load_and_chunk
from retriever import retrieve
from study_tools import make_questions, summarize

INDEX_ROOT = "index_store"  # each PDF gets its own folder: index_store/<id>

st.set_page_config(page_title="Document Q&A Chatbot", page_icon="📄")
st.title("📄 Document Q&A Chatbot (RAG)")

db.init_db()

# ---------- Session state (keeps data between reruns) ----------
defaults = {
    "doc_id": None,        # id of the PDF that is open
    "doc_name": None,
    "index": None,         # FAISS index of the open PDF
    "chunks": [],          # chunks of the open PDF
    "messages": [],        # chat history of the open PDF
    "last_upload": None,   # remembers which upload was already processed
    "tool_output": None,   # result of the Summary / Exam questions tool
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def index_folder(doc_id):
    """Folder where the FAISS index of one PDF is saved."""
    return f"{INDEX_ROOT}/{doc_id}"


def open_document(doc_id):
    """Load a saved PDF (index, chunks and chat history) into the session."""
    doc = db.get_document(doc_id)
    index, chunks = load_index(index_folder(doc_id))
    st.session_state.doc_id = doc_id
    st.session_state.doc_name = doc["name"]
    st.session_state.index = index
    st.session_state.chunks = chunks
    st.session_state.messages = db.get_messages(doc_id)
    st.session_state.tool_output = None


def process_upload(uploaded_file):
    """Index a newly uploaded PDF (or reopen it if it was uploaded before)."""
    data = uploaded_file.getvalue()
    file_hash = hashlib.md5(data).hexdigest()

    existing = db.get_document_by_hash(file_hash)
    if existing:                      # same PDF as before: no need to re-process
        open_document(existing["id"])
        return

    chunks = load_and_chunk(io.BytesIO(data))
    index = build_index(chunks)
    doc_id = db.add_document(uploaded_file.name, file_hash, len(chunks))
    save_index(index, chunks, index_folder(doc_id))
    open_document(doc_id)


def add_message(role, content, sources=None):
    """Save a chat message to the database and to the screen history."""
    db.save_message(st.session_state.doc_id, role, content, sources)
    st.session_state.messages.append(
        {"role": role, "content": content, "sources": sources or []}
    )


def show_sources(sources):
    """Show the passages used for the answer, with page number and relevance."""
    with st.expander(f"📚 Sources ({len(sources)} passages used)"):
        for n, s in enumerate(sources, start=1):
            score = min(max(s["score"], 0.0), 1.0)
            with st.container(border=True):
                st.markdown(f"**Source {n} · Page {s['page']}**")
                st.progress(score, text=f"Relevance: {int(score * 100)}%")
                st.text(s["text"])


def run_study_tool(tool, start_page, end_page, kind, count):
    """Run the chosen study tool and store the result in session state."""
    chunks = st.session_state.chunks
    if tool == "Summary":
        text, used = summarize(chunks, start_page, end_page)
        title = "📝 Summary"
    else:
        text, used = make_questions(chunks, start_page, end_page, kind, count)
        title = f"❓ Exam questions ({kind.lower()})"
    st.session_state.tool_output = {
        "title": title,
        "text": text,
        "note": f"Made from {used} passages in pages {start_page}-{end_page}.",
    }


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Upload PDF")
    uploaded = st.file_uploader("Choose a PDF file", type=["pdf"])

    # Process each new upload only once
    if uploaded is not None:
        upload_key = (uploaded.name, uploaded.size)
        if st.session_state.last_upload != upload_key:
            with st.spinner("Reading PDF and building index..."):
                try:
                    process_upload(uploaded)
                    st.session_state.last_upload = upload_key
                    st.success("PDF is ready!")
                except ValueError as e:      # empty / scanned / unreadable PDF
                    st.session_state.last_upload = upload_key
                    st.error(str(e))
                except Exception as e:
                    st.error(f"Something went wrong: {e}")

    # Library of PDFs saved earlier
    docs = db.get_documents()
    if docs:
        st.divider()
        st.subheader("Your documents")
        ids = [d["id"] for d in docs]
        labels = {d["id"]: d["name"] for d in docs}
        current = st.session_state.doc_id
        choice = st.selectbox(
            "Open a saved PDF",
            ids,
            index=ids.index(current) if current in ids else None,
            format_func=lambda i: labels[i],
            placeholder="Choose a document",
        )
        if choice is not None and choice != current:
            open_document(choice)
            st.rerun()

    # Tools and actions for the open PDF
    if st.session_state.doc_id:
        doc_key = st.session_state.doc_id
        last_page = max(c["page"] for c in st.session_state.chunks)

        st.divider()
        st.subheader("🛠 Study tools")
        tool = st.selectbox("Tool", ["Summary", "Exam questions"], key=f"tool_{doc_key}")
        start_page = st.number_input("From page", 1, last_page, 1, key=f"from_{doc_key}")
        end_page = st.number_input("To page", 1, last_page, last_page, key=f"to_{doc_key}")

        kind, count = "Short answer", 5
        if tool == "Exam questions":
            kind = st.selectbox(
                "Question type",
                ["Short answer", "Long answer", "Multiple choice"],
                key=f"kind_{doc_key}",
            )
            count = st.slider("How many questions", 3, 10, 5, key=f"count_{doc_key}")

        if st.button("✨ Generate"):
            if start_page > end_page:
                st.error("'From page' must not be greater than 'To page'.")
            else:
                with st.spinner("Working on it..."):
                    try:
                        run_study_tool(tool, start_page, end_page, kind, count)
                    except Exception as e:
                        st.error(f"Error: {e}")

        st.divider()
        st.info(f"Open: {st.session_state.doc_name}")
        if st.button("🧹 Clear chat history"):
            db.clear_messages(doc_key)
            st.session_state.messages = []
            st.rerun()
        if st.button("🗑 Delete this document"):
            db.delete_document(doc_key)
            shutil.rmtree(index_folder(doc_key), ignore_errors=True)
            for key, value in defaults.items():
                st.session_state[key] = value
            st.rerun()

# ---------- API key check ----------
if get_api_key() is None:
    st.warning("GROQ_API_KEY is missing. Add it to the .env file and restart the app.")

if st.session_state.doc_id is None:
    st.info("👈 Upload a PDF, or open a saved one from the sidebar, to start.")

# ---------- Study tool result ----------
output = st.session_state.tool_output
if output:
    with st.container(border=True):
        st.subheader(output["title"])
        st.caption(output["note"])
        st.markdown(output["text"])
        col1, col2 = st.columns(2)
        col1.download_button(
            "⬇ Download as .txt", output["text"], file_name="study_notes.txt"
        )
        if col2.button("✖ Close"):
            st.session_state.tool_output = None
            st.rerun()

# ---------- Chat history ----------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg["sources"]:
            show_sources(msg["sources"])

# ---------- Chat input ----------
question = st.chat_input("Ask a question about your PDF...")

if question:
    if st.session_state.index is None:
        st.warning("Please upload or open a PDF first.")
    else:
        # Earlier messages (without errors) help us understand follow-up questions
        history = [
            m for m in st.session_state.messages
            if not m["content"].startswith("Error:")
        ]

        add_message("user", question)
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            standalone = question
            with st.spinner("Thinking..."):
                try:
                    standalone = rewrite_question(question, history)
                    sources = retrieve(
                        standalone, st.session_state.index, st.session_state.chunks
                    )
                    if sources:
                        answer = ask_llm(standalone, sources)
                    else:  # nothing relevant found: no guessing
                        answer = NOT_FOUND
                except Exception as e:
                    answer, sources = f"Error: {e}", []

            if standalone != question:
                st.caption(f"🔎 Searched as: {standalone}")
            st.write(answer)
            if sources:
                show_sources(sources)

        add_message("assistant", answer, sources)