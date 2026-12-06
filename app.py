import json
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from core.rag import RAGEngine
from core.llm import stream_answer, backend_ready
from core.evaluation import estimate_metrics

load_dotenv()
st.set_page_config(
    page_title="SmartDoc AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Visual theme -----------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root { --sd-bg:#0b0d14; --sd-panel:#141927; --sd-border:#293149; --sd-purple:#8178ff; }
    html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
    .stApp {background:radial-gradient(ellipse at 8% 0%,rgba(85,78,180,.18),transparent 36%),#0b0d14;color:#eef0fa;}
    [data-testid="stSidebar"] {background:#10131d;border-right:1px solid #252a3a;}
    h1,h2,h3 {font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.035em;}
    .hero {padding:1.5rem 1.7rem;border:1px solid #303650;border-radius:22px;background:linear-gradient(120deg,rgba(91,85,190,.25),rgba(20,26,43,.94));margin-bottom:1.15rem;}
    .eyebrow {color:#aaa4ff;text-transform:uppercase;letter-spacing:.15em;font-size:.72rem;font-weight:700;}
    .hero h1 {font-size:2.35rem;margin:.3rem 0 .4rem;color:#f5f5ff;}
    .muted {color:#a4abc0;font-size:.94rem;}
    .stat {background:linear-gradient(145deg,#171e30,#121725);border:1px solid #2b344c;border-radius:17px;padding:16px 18px;min-height:106px;}
    .stat .n {font-size:1.65rem;font-weight:700;color:#f1efff;font-family:'Space Grotesk';}
    .stat .l {font-size:.79rem;color:#a5acc0;margin-top:2px;}
    [data-testid="stChatMessage"] {border:1px solid #252c40;border-radius:16px;background:rgba(20,25,39,.78);padding:.8rem;}
    .stButton>button {border-radius:11px;border:1px solid #5b55b5;background:#5148a8;color:white;font-weight:600;min-height:2.55rem;}
    .stButton>button:hover {border-color:#aaa4ff;background:#6259c7;color:white;}
    .stTextInput input,.stTextArea textarea,.stSelectbox div[data-baseweb="select"] {border-radius:10px!important;}
    div[data-testid="stMetric"] {background:#141927;border:1px solid #293149;padding:12px 14px;border-radius:14px;}
    .small-note {color:#929bb1;font-size:.82rem;}
    hr {border-color:#272d40;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- RAG engine -----------------------------
@st.cache_resource(show_spinner="Loading the semantic embedding model…")
def get_engine():
    return RAGEngine()

try:
    engine = get_engine()
except Exception as exc:
    st.error(f"Could not initialise the RAG engine: {exc}")
    st.info("Check dependencies and internet access for the first embedding-model download.")
    st.stop()

# ----------------------------- Session state -----------------------------
def initialise_state():
    if "chat_sessions" not in st.session_state:
        st.session_state.chat_sessions = {
            "Chat 1": {"messages": [], "created": datetime.now().isoformat(timespec="minutes")}
        }
    if "active_chat" not in st.session_state:
        st.session_state.active_chat = "Chat 1"
    if "rag_settings" not in st.session_state:
        st.session_state.rag_settings = None
    if "last_eval" not in st.session_state:
        st.session_state.last_eval = None

initialise_state()

# ----------------------------- Sidebar -----------------------------
with st.sidebar:
    st.markdown("## ✦ SmartDoc AI")
    st.caption("Your documents. Your knowledge workspace.")
    page = st.radio(
        "WORKSPACE",
        ["Overview", "Chat with documents", "Knowledge library", "Evaluation"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("### 01 · Add knowledge")
    uploads = st.file_uploader(
        "Upload PDF or TXT",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="Text-based PDFs and UTF-8 TXT files are supported. Maximum 25 MB per file.",
    )
    st.divider()
    st.markdown("### 02 · RAG settings")
    chunk_size = st.slider("Chunk size", 300, 2000, 1000, 100)
    overlap = st.slider("Chunk overlap", 0, 500, 200, 25)
    mode = st.selectbox("Retrieval strategy", ["Top-K", "MMR"])
    k = st.slider("Top-K chunks", 1, 10, 4)
    fetch_k = st.slider("MMR candidate pool", max(5, k), 40, 20) if mode == "MMR" else 20
    mmr_lambda = st.slider("MMR relevance balance", 0.0, 1.0, 0.5, 0.05) if mode == "MMR" else 0.5

    backend = st.selectbox("LLM provider", ["Groq", "OpenAI", "Ollama"])
    defaults = {
        "Groq": "openai/gpt-oss-120b",
        "OpenAI": "gpt-4o-mini",
        "Ollama": "llama3.2",
    }
    model = st.text_input("Model name", value=defaults[backend])
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    env_key_names = {"Groq": "GROQ_API_KEY", "OpenAI": "OPENAI_API_KEY", "Ollama": ""}
    env_key = __import__("os").getenv(env_key_names[backend]) if env_key_names[backend] else "ollama"
    api_key = st.text_input(
        "API key (optional; .env preferred)",
        value="",
        type="password",
        help="Leave blank to use the key from your .env file. Never share API keys.",
    )
    if env_key:
        st.caption(f"{env_key_names[backend] or 'Local Ollama'}: {'configured' if backend_ready(backend, env_key) else 'not detected'}")

    if st.button("Apply settings", use_container_width=True):
        if overlap >= chunk_size:
            st.error("Overlap must be smaller than chunk size.")
        else:
            st.session_state.rag_settings = {
                "chunk_size": chunk_size,
                "overlap": overlap,
                "mode": mode,
                "k": k,
                "fetch_k": fetch_k,
                "lambda": mmr_lambda,
                "backend": backend,
                "model": model.strip(),
                "temperature": temperature,
                "api_key": api_key.strip(),
            }
            st.success("Settings saved for this session.")

    settings = st.session_state.rag_settings or {
        "chunk_size": chunk_size,
        "overlap": overlap,
        "mode": mode,
        "k": k,
        "fetch_k": fetch_k,
        "lambda": mmr_lambda,
        "backend": backend,
        "model": model.strip(),
        "temperature": temperature,
        "api_key": api_key.strip(),
    }

    st.divider()
    if st.button("＋  Process & index files", use_container_width=True, disabled=not uploads):
        progress = st.progress(0)
        status = st.empty()
        indexed, failures = 0, 0
        for number, uploaded in enumerate(uploads, start=1):
            try:
                status.write(f"Indexing **{uploaded.name}**…")
                result = engine.index_file(
                    uploaded.name,
                    uploaded.getvalue(),
                    uploaded.type,
                    chunk_size=chunk_size,
                    chunk_overlap=overlap,
                )
                indexed += 1
                st.toast(f"Indexed {uploaded.name}: {result['chunks']} chunks")
            except Exception as exc:
                failures += 1
                st.error(f"{uploaded.name}: {exc}")
            progress.progress(number / len(uploads))
        if failures == 0:
            status.success(f"Indexing complete. {indexed} file(s) indexed.")
        else:
            status.warning(f"Indexing finished: {indexed} succeeded, {failures} failed.")

    st.caption("Index storage: local ChromaDB · files remain on this computer")

docs = engine.list_documents()
chunk_total = engine.count_chunks()

# ----------------------------- Helpers -----------------------------
def show_sources(hits, expanded=False):
    if not hits:
        return
    with st.expander(f"⌕ Evidence · {len(hits)} retrieved passages", expanded=expanded):
        for index, source in enumerate(hits, start=1):
            st.markdown(
                f"**{index}. {source['source']} · Page {source['page']}**  \n"
                f"<span class='small-note'>Cosine similarity: {source['score']:.3f}</span>",
                unsafe_allow_html=True,
            )
            st.write(source["text"])
            if index != len(hits):
                st.divider()

def answer_markdown(question, answer, hits):
    lines = [
        "# SmartDoc AI — Answer",
        "",
        f"**Question:** {question}",
        "",
        answer,
        "",
        "## Sources",
    ]
    for hit in hits or []:
        lines.extend([
            f"- **{hit['source']}**, page {hit['page']} (similarity {hit['score']:.3f})",
            f"  - {hit['text'].replace(chr(10), ' ')}",
        ])
    return "\n".join(lines)

# ----------------------------- Overview -----------------------------
if page == "Overview":
    st.markdown(
        """<div class="hero"><div class="eyebrow">Intelligent document workspace</div>
        <h1>Welcome to SmartDoc AI.</h1>
        <div class="muted">Upload your documents, retrieve relevant passages, and ask grounded questions with evidence you can inspect.</div></div>""",
        unsafe_allow_html=True,
    )
    cards = [
        (len(docs), "Indexed documents"),
        (chunk_total, "Knowledge chunks"),
        (settings["mode"], "Retrieval strategy"),
        (settings["backend"], "LLM provider"),
    ]
    cols = st.columns(4)
    for col, (value, label) in zip(cols, cards):
        col.markdown(
            f"<div class='stat'><div class='n'>{value}</div><div class='l'>{label}</div></div>",
            unsafe_allow_html=True,
        )
    st.markdown("### Get started")
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("**Your workflow**")
        st.markdown("1. Upload a PDF or TXT file in the sidebar.\n2. Click **Process & index files**.\n3. Open **Chat with documents** and ask a question.\n4. Expand the evidence section to inspect source pages.")
    with right:
        st.markdown("**System components**")
        st.markdown("- SentenceTransformer embeddings\n- Persistent ChromaDB vector storage\n- Top-K and MMR retrieval\n- Groq, OpenAI or local Ollama generation")
    if not docs:
        st.info("Your knowledge library is empty. Upload your first PDF or TXT file from the sidebar.")
    else:
        st.success(f"{len(docs)} document(s) are ready to search.")
        st.dataframe(
            [{"Document": name, "Chunks": engine.document_chunk_count(name)} for name in docs],
            use_container_width=True,
            hide_index=True,
        )

# ----------------------------- Chat -----------------------------
elif page == "Chat with documents":
    st.markdown(
        """<div class="hero"><div class="eyebrow">Grounded AI conversation</div>
        <h1>Ask your documents anything.</h1>
        <div class="muted">Answers are generated from retrieved passages in your selected documents.</div></div>""",
        unsafe_allow_html=True,
    )
    if not docs:
        st.info("Upload and index a PDF or TXT document to start chatting.")
        st.stop()

    top_left, top_right = st.columns([3, 1])
    with top_left:
        selected = st.multiselect("Search within documents", docs, default=docs)
    with top_right:
        st.write("")
        if st.button("＋ New chat", use_container_width=True):
            names = list(st.session_state.chat_sessions)
            next_number = 1
            while f"Chat {next_number}" in names:
                next_number += 1
            new_name = f"Chat {next_number}"
            st.session_state.chat_sessions[new_name] = {
                "messages": [],
                "created": datetime.now().isoformat(timespec="minutes"),
            }
            st.session_state.active_chat = new_name
            st.rerun()

    chat_names = list(st.session_state.chat_sessions.keys())
    if st.session_state.active_chat not in chat_names:
        st.session_state.active_chat = chat_names[0]
    selected_chat = st.selectbox(
        "Conversation",
        chat_names,
        index=chat_names.index(st.session_state.active_chat),
    )
    st.session_state.active_chat = selected_chat
    session = st.session_state.chat_sessions[selected_chat]

    for item in session["messages"]:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
            if item.get("sources"):
                show_sources(item["sources"])

    question = st.chat_input("Ask a question about your indexed documents…")
    if question:
        if not selected:
            st.warning("Select at least one document.")
            st.stop()
        session["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        try:
            hits = engine.retrieve(
                question,
                mode=settings["mode"].lower(),
                k=settings["k"],
                fetch_k=settings["fetch_k"],
                lam=settings["lambda"],
                sources=selected,
            )
            if not hits or hits[0]["score"] < 0.18:
                answer = (
                    "I could not find sufficiently relevant information in the selected "
                    "documents. Try rephrasing the question or indexing a document that "
                    "covers this topic."
                )
                with st.chat_message("assistant"):
                    st.markdown(answer)
            else:
                with st.chat_message("assistant"):
                    output = st.empty()
                    parts = []
                    for token in stream_answer(
                        question,
                        hits,
                        settings["backend"],
                        settings["model"],
                        settings["temperature"],
                        settings["api_key"],
                    ):
                        parts.append(token)
                        output.markdown("".join(parts) + " ▌")
                    answer = "".join(parts)
                    output.markdown(answer)
                    show_sources(hits, expanded=True)
                    st.download_button(
                        "Download answer with sources (.md)",
                        data=answer_markdown(question, answer, hits),
                        file_name="smartdoc_answer.md",
                        mime="text/markdown",
                    )
            session["messages"].append(
                {"role": "assistant", "content": answer, "sources": hits or []}
            )
            st.session_state.last_eval = {
                "question": question,
                "answer": answer,
                "contexts": [hit["text"] for hit in hits],
                "sources": hits,
            }
        except Exception as exc:
            st.error(f"Generation failed: {exc}")
            st.info("Check the selected provider, model name, API key, internet connection, or Ollama service.")
            # Remove the unanswered user turn when generation fails, so it can be retried.
            if session["messages"] and session["messages"][-1]["role"] == "user":
                session["messages"].pop()
    if session["messages"]:
        if st.button("Clear this conversation"):
            session["messages"] = []
            st.rerun()

# ----------------------------- Knowledge library -----------------------------
elif page == "Knowledge library":
    st.markdown("## Knowledge library")
    st.caption("Manage the documents and chunks stored in your local ChromaDB index.")
    if docs:
        query = st.text_input("Search document names", placeholder="Type a filename to filter…")
        visible_docs = [name for name in docs if query.lower() in name.lower()]
        st.caption(f"Showing {len(visible_docs)} of {len(docs)} indexed documents")
        for name in visible_docs:
            with st.container(border=True):
                left, middle, right = st.columns([4, 1.2, 1])
                left.markdown(f"**📄 {name}**")
                left.caption("Indexed and available for retrieval")
                middle.metric("Chunks", engine.document_chunk_count(name))
                if right.button("Remove", key=f"remove_{name}", use_container_width=True):
                    st.session_state[f"confirm_remove_{name}"] = True
                if st.session_state.get(f"confirm_remove_{name}", False):
                    st.warning(f"Remove **{name}** and its indexed chunks?")
                    yes, no = st.columns(2)
                    if yes.button("Confirm remove", key=f"yes_{name}"):
                        engine.remove_document(name)
                        st.session_state.pop(f"confirm_remove_{name}", None)
                        st.success(f"{name} removed from the index.")
                        st.rerun()
                    if no.button("Cancel", key=f"no_{name}"):
                        st.session_state.pop(f"confirm_remove_{name}", None)
                        st.rerun()
        st.caption("Removing a document deletes its indexed chunks and embeddings, not the original file on your computer.")
    else:
        st.info("No documents indexed yet. Upload a PDF or TXT file in the sidebar.")

# ----------------------------- Evaluation -----------------------------
else:
    st.markdown("## RAG evaluation")
    st.caption(
        "Metrics: faithfulness, answer relevancy, context precision, context recall, "
        "and answer correctness."
    )
    last = st.session_state.last_eval
    if not last:
        st.info("Ask a question in Chat with documents to create an evaluation example.")
    else:
        st.markdown("### Latest answer")
        st.markdown(f"**Question:** {last['question']}")
        st.write(last["answer"])
        reference = st.text_area(
            "Reference answer (needed for reference-based checks)",
            placeholder="Enter a trusted expected answer for this question…",
        )
        if st.button("Calculate evaluation indicators"):
            scores = estimate_metrics(
                last["answer"], last["contexts"], last["question"], reference
            )
            st.session_state.eval_scores = scores
        scores = st.session_state.get("eval_scores")
        if scores:
            labels = [
                ("Faithfulness", "faithfulness"),
                ("Answer relevancy", "answer_relevancy"),
                ("Context precision", "context_precision"),
                ("Context recall", "context_recall"),
                ("Answer correctness", "answer_correctness"),
            ]
            columns = st.columns(5)
            for column, (label, key) in zip(columns, labels):
                value = scores.get(key)
                column.metric(label, "—" if value is None else f"{value:.0%}")
            st.warning(
                "These are lightweight heuristic indicators, not official RAGAS scores. "
                "For academic reporting, evaluate a reviewed test dataset with a validated "
                "RAGAS setup and report the actual measured outputs."
            )
            export = {
                "question": last["question"],
                "answer": last["answer"],
                "metrics": scores,
                "note": "Heuristic indicators; not official RAGAS results.",
            }
            st.download_button(
                "Download evaluation JSON",
                data=json.dumps(export, indent=2),
                file_name="smartdoc_evaluation.json",
                mime="application/json",
            )

st.markdown(
    "<div style='margin-top:3rem;border-top:1px solid #252c40;padding-top:1rem;"
    "color:#777f96;font-size:.78rem'>SMARTDOC AI · RAG DOCUMENT INTELLIGENCE · "
    "PDF / TXT · CHROMADB PERSISTENCE</div>",
    unsafe_allow_html=True,
)
