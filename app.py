import os
import time

import streamlit as st
from dotenv import load_dotenv
from google import genai

import rag

MAX_FULL_TEXT = 200_000  # characters sent for whole-document tasks
TASKS = {
    "Summarise": "Summarise the main points under short headings.",
    "Quiz me": "Write 5 practice questions, then an answer key with page numbers.",
    "Key terms": "List the key terms with a one-line meaning for each.",
    "Interview prep": "Write 6 likely interview questions with short model answers.",
}

load_dotenv()
st.set_page_config(page_title="AskPage", page_icon="📄", layout="centered")
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=Lexend:wght@400;500&display=swap');
    .stApp {background: radial-gradient(at 0% 0%, #DDE3FF 0, transparent 45%),
        radial-gradient(at 100% 10%, #D4F5EC 0, transparent 40%),
        radial-gradient(at 80% 100%, #FFE9D6 0, transparent 45%), #F8F9FF;
        background-attachment: fixed;}
    header[data-testid="stHeader"], [data-testid="stBottom"] > div {background: transparent;}
    .stApp p, .stApp li, .stApp textarea {font-family: 'Lexend', sans-serif; font-size: 1.08rem;}
    .stApp h1, .stApp h2, .stApp h3 {font-family: 'Bricolage Grotesque', sans-serif;}
    .block-container {max-width: 840px; padding-top: 3rem;}
    .hero {background: linear-gradient(120deg, #1B1F5E, #4B3FD6 60%, #0F9D8A);
        border-radius: 24px; padding: 2rem; margin-bottom: 1.2rem; color: #fff;
        box-shadow: 0 18px 40px -18px #4B3FD6;}
    .hero h1 {color: #fff; font-size: 3.4rem; font-weight: 800; margin: 0; padding: 0;}
    .hero h1 span {color: #FFE66D;}
    .hero p {margin: .6rem 0 0;}
    .stElementContainer:has(.stButton, .stDownloadButton), .stButton, .stDownloadButton {width: 100% !important;}
    .stButton button, .stDownloadButton button {width: 100%; min-height: 3rem;
        border-radius: 14px; border: 1.5px solid #C9CCF5; background: #fff;
        transition: transform .15s, box-shadow .15s;}
    .stButton button:hover {transform: translateY(-2px); border-color: #4B3FD6;
        box-shadow: 0 10px 20px -12px #4B3FD6;}
    .st-key-suggested button {background: linear-gradient(135deg, #fff, #EEF0FF);
        justify-content: flex-start; text-align: left; min-height: 4rem;}
    @media (max-width: 640px) {
        .block-container {padding: 3rem 1rem 7rem;}
        .hero {padding: 1.4rem;}
        .hero h1 {font-size: 2.5rem !important;}
    }
    @media (prefers-reduced-motion: reduce) {.stButton button {transition: none;}}
    </style>
    <div class="hero"><h1>📄 Ask<span>Page</span></h1>
    <p>Chat with your PDFs and check every answer against the page.</p></div>
    """,
    unsafe_allow_html=True,
)

api_key = os.getenv("GEMINI_API_KEY") or st.text_input(
    "Gemini API key", type="password"
)
if not api_key:
    st.info("Enter your Gemini API key to start, or add it to a .env file.")
    st.stop()

files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
if not files:
    for column, (title, text) in zip(st.columns(3), [
        ("Ask", "Get answers with page numbers."),
        ("Revise", "Summaries and key terms."),
        ("Practise", "Quiz questions from your notes."),
    ]):
        with column.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(text)
    st.stop()

client = genai.Client(api_key=api_key)

# Index once per set of files, and start a fresh chat for it.
file_ids = [f.file_id for f in files]
if st.session_state.get("file_ids") != file_ids:
    try:
        with st.spinner("Reading your PDFs (first time only)..."):
            chunks, pages, texts = [], 0, []
            for f in files:
                doc_pages = rag.read_pdf(f)
                pages += len(doc_pages)
                texts += [{"doc": f.name, "page": n, "text": t} for n, t in doc_pages]
                chunks += [{**c, "doc": f.name} for c in rag.chunk_pages(doc_pages)]
            if not chunks:
                st.error("No text found. Upload PDFs with selectable text.")
                st.stop()
            index = rag.build_index(client, chunks)
    except Exception as error:
        st.error(f"Couldn't read these PDFs: {error}")
        st.stop()
    st.session_state.update(
        file_ids=file_ids, chunks=chunks, index=index,
        pages=pages, texts=texts, history=[],
        suggestions=rag.suggest_questions(client, texts),
    )

state = st.session_state
st.caption(f"Ready: {len(files)} file(s), {state.pages} page(s) with text.")

picked = None
icons = ["📝", "🎯", "🔑", "💼"]
columns = st.columns(2)
for i, name in enumerate(TASKS):
    if columns[i % 2].button(f"{icons[i]} {name}"):
        picked = name

suggested = None
asked = {t["question"] for t in state.history}
remaining = [q for q in state.suggestions if q not in asked]
if remaining:
    st.subheader("You might ask")
    with st.container(key="suggested"):
        columns = st.columns(2)
        for i, text in enumerate(remaining[:4]):
            if columns[i % 2].button(f"💬 {text}"):
                suggested = text

left, right = st.columns(2)
detailed = left.toggle("Detailed answers")
simple = right.toggle("Explain simply")


def show_sources(found):
    with st.expander("Passages used"):
        for chunk in found:
            st.markdown(f"**{chunk['doc']}, page {chunk['page']}**")
            st.text(chunk["text"])


for turn in state.history:
    st.chat_message("user").write(turn["question"])
    with st.chat_message("assistant"):
        st.markdown(turn["reply"])
        st.caption(turn["note"])
        if turn["found"]:
            show_sources(turn["found"])

typed = st.chat_input("Ask about your PDFs")
question = picked or suggested or typed
if question:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        started = time.time()
        try:
            with st.spinner("Thinking..."):
                if picked:  # whole-document task
                    used, total = [], 0
                    for page in state.texts:
                        total += len(page["text"])
                        if total > MAX_FULL_TEXT:
                            st.warning("Long document: only the first part was used.")
                            break
                        used.append(page)
                    request, found = TASKS[picked], []
                else:
                    found = used = rag.retrieve(
                        client, state.index, state.chunks, question
                    )
                    request = question
                if simple:
                    request += " Use very simple words and one everyday example. Keep the page citations."
            reply = st.write_stream(
                rag.stream_answer(client, request, used, detailed or bool(picked))
            )
        except Exception as error:
            if getattr(error, "code", None) == 429:
                st.error("Free-tier limit reached. Wait a minute, then try again.")
            else:
                st.error(f"Couldn't get an answer. Try again. ({error})")
            st.stop()
        note = f"Answered in {time.time() - started:.1f} s"
        st.caption(note)
        if found:
            show_sources(found)
    state.history.append(
        {"question": question, "reply": reply, "note": note, "found": found}
    )
    st.rerun()  # refresh the suggested questions

if state.history:
    left, right = st.columns(2)
    left.download_button(
        "Download chat",
        "\n\n".join(f"## {t['question']}\n\n{t['reply']}" for t in state.history),
        file_name="askpage-chat.md",
    )
    if right.button("Clear chat"):
        state.history = []
        st.rerun()
