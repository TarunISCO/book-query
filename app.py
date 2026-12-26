from collections.abc import Sequence
import logging
import os
from pathlib import Path
import sqlite3

import streamlit as st

from answers import REMOTE_SUMMARY_CHARS, answer_question, summarize
from documents import MAX_FILE_MB, DocumentError
from library import Library, Passage, SavedDocument, describe_location
from models import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    EMBED_BATCH,
    GROQ_MODELS,
    LM_STUDIO_URL,
    ChatModel,
    ModelError,
    Ollama,
    OllamaChat,
    groq_chat,
    lm_studio_chat,
)

LOGGER = logging.getLogger(__name__)
OLLAMA = "This PC (Ollama)"
LM_STUDIO = "This PC (LM Studio)"
GROQ = "Groq (online)"


def filename_label(name: str) -> str:
    return name.replace("\\", "\\\\").replace("[", "\\[").replace("<", "\\<").replace("*", "\\*").replace("_", "\\_")


def safe_markdown(text: str) -> str:
    """Model output may echo document text, so stop images from loading and dollar signs from becoming math."""
    return text.replace("![", "!\\[").replace("$", "\\$")


def library_path() -> Path:
    local_data = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    return local_data / "Document QA" / "library.sqlite3"


@st.cache_resource(show_spinner=False)
def open_library(path: str) -> Library:
    return Library(Path(path))


def build_vectors(library: Library, client: Ollama, model: str) -> None:
    total = library.missing_vectors(model)
    if not total:
        return
    bar = st.progress(0.0, text="Preparing meaning search...")
    done = after = 0
    while rows := library.passages_without_vectors(model, after, EMBED_BATCH):
        vectors = client.embed(model, [body for _, _, body in rows])
        library.save_vectors(model, [(passage_id, document_id) for passage_id, document_id, _ in rows], vectors)
        after = rows[-1][0]
        done += len(rows)
        bar.progress(min(done / total, 1.0), text=f"Preparing meaning search: {done:,} of {total:,} passages")
    bar.empty()


def read_document(library: Library, document: SavedDocument) -> None:
    bar = st.progress(0.0, text=f"Reading {document.name}...")
    library.index(
        document.id,
        lambda done, total: bar.progress(done / total, text=f"Reading {document.name}: page {done:,} of {total:,}"),
    )
    bar.empty()


def show_sources(passages: Sequence[Passage]) -> None:
    st.subheader("Sources")
    for number, passage in enumerate(passages, 1):
        with st.expander(f"[{number}] {filename_label(passage.name)} - {passage.location}"):
            st.text(passage.text)


def sidebar(library: Library, client: Ollama, installed: list[str] | None) -> tuple[ChatModel | None, str, str]:
    with st.sidebar:
        st.header("Add documents")
        uploads = st.file_uploader(
            "Choose PDF, DOCX, or PPTX files",
            type=["pdf", "docx", "pptx"],
            accept_multiple_files=True,
            help=f"Up to {MAX_FILE_MB} MB per file. Scanned pages and images are not read.",
        )
        add_clicked = st.button("Add to library", disabled=not uploads)

        st.header("AI settings")
        provider = st.radio(
            "Answers come from",
            [OLLAMA, LM_STUDIO, GROQ],
            key="provider",
            help="Searching your library always happens on this PC.",
        )
        with st.expander("Model names"):
            chat_model = st.text_input("Ollama answer model", DEFAULT_CHAT_MODEL, key="ollama_model").strip()
            embed_model = st.text_input("Ollama search model", DEFAULT_EMBED_MODEL, key="embed_model").strip()
        chat: ChatModel | None = None
        if provider == OLLAMA and chat_model:
            chat = OllamaChat(chat_model, client)
        elif provider == LM_STUDIO:
            lm_model = st.text_input("LM Studio model name", key="lm_model", help="Copy the model name shown in LM Studio.")
            lm_url = st.text_input("LM Studio address", LM_STUDIO_URL, key="lm_url")
            if lm_model.strip():
                chat = lm_studio_chat(lm_model.strip(), lm_url.strip())
        elif provider == GROQ:
            key = st.text_input("Groq API key", type="password")
            groq_model = st.selectbox("Groq model", GROQ_MODELS)
            st.caption("The key is not saved. [Get a free key from Groq](https://console.groq.com/keys).")
            st.caption("Only files you allow under Library > 'May be sent to Groq' are used with Groq.")
            if key.strip():
                chat = groq_chat(key.strip(), groq_model)

        if installed is None:
            st.warning(
                "Ollama is not running, so search uses keywords only. Install Ollama from ollama.com, "
                "or open it from the Start menu, then refresh this page."
            )
        else:
            wanted = [embed_model] + ([chat_model] if provider == OLLAMA else [])
            missing = [model for model in dict.fromkeys(wanted) if model and not Ollama.has_model(installed, model)]
            if missing:
                st.info("Download the AI models once (about 4 GB) to use search by meaning and answers on this PC.")
                if st.button("Download AI models", type="primary"):
                    for model in missing:
                        bar = st.progress(0.0, text=f"Downloading {model}...")

                        def show(status: str, completed: int, total: int, bar=bar, model=model) -> None:
                            fraction = completed / total if total else 0.0
                            bar.progress(min(fraction, 1.0), text=f"{model}: {status}")

                        try:
                            client.pull(model, show)
                        except ModelError as exc:
                            st.error(str(exc))
                            break
                    else:
                        st.rerun()

    if add_clicked and uploads:
        for upload in uploads:
            label = filename_label(upload.name)
            bar = st.progress(0.0, text=f"Reading {upload.name}...")
            upload.seek(0)
            try:
                _, added = library.import_file(
                    upload.name,
                    upload,
                    lambda done, total, name=upload.name: bar.progress(
                        done / total, text=f"Reading {name}: page {done:,} of {total:,}"
                    ),
                )
            except DocumentError as exc:
                st.error(f"{label}: {exc}")
            else:
                st.success(f"Added: {label}" if added else f"Already in your library: {label}")
            bar.empty()
    meaning_ready = installed is not None and bool(embed_model) and Ollama.has_model(installed, embed_model)
    if meaning_ready and library.missing_vectors(embed_model):
        try:
            build_vectors(library, client, embed_model)
        except ModelError as exc:
            st.warning(f"Search by meaning is not ready: {exc}")
    return chat, provider, embed_model if meaning_ready else ""


def pick_documents(
    documents: Sequence[SavedDocument], chosen: Sequence[int], chat: ChatModel | None
) -> list[int] | None:
    ids = list(chosen) or [document.id for document in documents]
    if chat is None or not chat.remote:
        return ids
    allowed = [document.id for document in documents if document.id in ids and document.online_allowed]
    blocked = [document.name for document in documents if document.id in ids and not document.online_allowed]
    if not allowed:
        st.warning("None of these files may be sent to Groq. Allow them in the Library tab, or use a model on this PC.")
        return None
    if blocked:
        st.info("Skipped because they may not be sent to Groq: " + ", ".join(filename_label(name) for name in blocked))
    return allowed


def find(library: Library, client: Ollama, embed_model: str, question: str, ids: list[int], limit: int) -> list[Passage]:
    vector = None
    if embed_model:
        try:
            vector = client.embed_query(embed_model, question)
        except ModelError:
            LOGGER.warning("Meaning search unavailable; using keywords only", exc_info=True)
    return library.search(question, ids, limit=limit, query_vector=vector, model=embed_model or None)


def ask_tab(library: Library, client: Ollama, chat: ChatModel | None, embed_model: str, documents: list[SavedDocument]) -> None:
    names = {document.id: document.name for document in documents}
    chosen = st.multiselect(
        "Search in (leave empty for all files)", list(names), format_func=lambda item: f"{names[item]} (#{item})", key="ask_docs"
    )
    with st.form("ask_form"):
        question = st.text_area("Question", max_chars=2000, placeholder="What are the first-line treatments for panic disorder?")
        submitted = st.form_submit_button("Ask", type="primary")
    if submitted:
        st.session_state.pop("ask_result", None)
        if not question.strip():
            st.warning("Enter a question first.")
        elif chat is None:
            st.warning("Finish the AI settings in the sidebar first.")
        elif (ids := pick_documents(documents, chosen, chat)) is not None:
            with st.spinner("Searching and writing the answer..."):
                passages = find(library, client, embed_model, question.strip(), ids, 8)
                try:
                    answer = answer_question(chat, question.strip(), passages)
                except ModelError as exc:
                    st.error(str(exc))
                else:
                    st.session_state.ask_result = (question.strip(), answer, passages)
    if result := st.session_state.get("ask_result"):
        asked, answer, passages = result
        st.subheader("Answer")
        st.caption(asked)
        st.markdown(safe_markdown(answer))
        show_sources(passages)


def compare_tab(library: Library, client: Ollama, chat: ChatModel | None, embed_model: str, documents: list[SavedDocument]) -> None:
    names = {document.id: document.name for document in documents}
    chosen = st.multiselect(
        "Files to compare (2 to 6)",
        list(names),
        format_func=lambda item: f"{names[item]} (#{item})",
        max_selections=6,
        key="compare_docs",
    )
    with st.form("compare_form"):
        topic = st.text_area("What should be compared?", max_chars=2000, placeholder="How do these sources recommend treating insomnia?")
        submitted = st.form_submit_button("Compare", type="primary")
    if submitted:
        st.session_state.pop("compare_result", None)
        if len(chosen) < 2:
            st.warning("Choose at least two files.")
        elif not topic.strip():
            st.warning("Enter what should be compared.")
        elif chat is None:
            st.warning("Finish the AI settings in the sidebar first.")
        elif (ids := pick_documents(documents, chosen, chat)) is not None:
            with st.spinner("Searching each file and comparing..."):
                per_file = max(2, 16 // len(ids))
                passages = [passage for item in ids for passage in find(library, client, embed_model, topic.strip(), [item], per_file)]
                try:
                    answer = answer_question(chat, topic.strip(), passages, compare=True)
                except ModelError as exc:
                    st.error(str(exc))
                else:
                    st.session_state.compare_result = (topic.strip(), answer, passages)
    if result := st.session_state.get("compare_result"):
        asked, answer, passages = result
        st.subheader("Comparison")
        st.caption(asked)
        st.markdown(safe_markdown(answer))
        show_sources(passages)


def summarize_tab(library: Library, chat: ChatModel | None, documents: list[SavedDocument]) -> None:
    ready = [document for document in documents if document.ready]
    if not ready:
        st.info("Summaries are available once a file has been fully read.")
        return
    by_id = {document.id: document for document in ready}
    document = by_id[st.selectbox(
        "File", list(by_id), format_func=lambda item: f"{by_id[item].name} (#{item})", key="summary_doc"
    )]
    sections = library.sections(document.id)
    scopes = ["Whole file"] + (["A chapter"] if sections else []) + ["A page range"]
    scope = st.radio("What to summarize", scopes, horizontal=True, key="summary_scope")
    start, end = 1, document.page_count
    if scope == "A chapter":
        position = st.selectbox(
            "Chapter",
            range(len(sections)),
            format_func=lambda item: "    " * (sections[item].level - 1) + sections[item].title,
            key=f"summary_chapter_{document.id}",
        )
        start, end = sections[position].start, sections[position].end
    elif scope == "A page range":
        unit = "Slide" if document.kind == "pptx" else "Section" if document.kind == "docx" else "PDF page"
        first, last = st.columns(2)
        start = first.number_input(f"From {unit.lower()}", 1, document.page_count, 1, key=f"summary_start_{document.id}")
        end = last.number_input(
            f"To {unit.lower()}", 1, document.page_count, min(document.page_count, start + 19), key=f"summary_end_{document.id}"
        )
    start, end = int(start), int(end)
    characters = library.text_length(document.id, start, end) if end >= start else 0
    parts = max(1, characters // 9_000)
    minutes = max(1, parts * 6 // 60)
    if characters:
        st.caption(
            f"Covers {describe_span(library, document, start, end)}: about {parts:,} part{'s' * (parts != 1)} to read. "
            f"A model on this PC takes roughly {minutes:,} minute{'s' * (minutes != 1)}. You can stop and continue later "
            "because finished parts are saved."
        )
    if st.button("Summarize", type="primary", key="summary_button"):
        st.session_state.pop("summary_result", None)
        if end < start:
            st.warning("The end must come after the start.")
        elif chat is None:
            st.warning("Finish the AI settings in the sidebar first.")
        elif chat.remote and not document.online_allowed:
            st.warning("This file may not be sent to Groq. Allow it in the Library tab, or use a model on this PC.")
        elif chat.remote and characters > REMOTE_SUMMARY_CHARS:
            st.warning("This part is too long for Groq's free daily limit. Choose fewer pages, or use a model on this PC.")
        else:
            bar = st.progress(0.0, text="Reading the pages...")
            try:
                summary = summarize(
                    chat, library, document, start, end,
                    lambda done, total: bar.progress(done / total, text=f"Taking notes: part {done:,} of {total:,}"),
                )
            except ModelError as exc:
                st.error(str(exc))
            else:
                st.session_state.summary_result = (document.id, start, end, summary)
            bar.empty()
    if (result := st.session_state.get("summary_result")) and result[:3] == (document.id, start, end):
        st.subheader("Summary")
        st.markdown(safe_markdown(result[3]))


def describe_span(library: Library, document: SavedDocument, start: int, end: int) -> str:
    first = describe_location(document.kind, start, library.page_label(document.id, start))
    return first if start == end else f"{first} to {describe_location(document.kind, end, library.page_label(document.id, end))}"


def library_tab(library: Library, documents: list[SavedDocument]) -> None:
    st.dataframe(
        [
            {
                "File": document.name,
                "Type": document.kind.upper(),
                "Size (MB)": round(document.size / 1024 / 1024, 1),
                "Pages/slides/sections": document.page_count,
                "Status": "Ready" if document.ready else f"Reading stopped at {document.pages_done:,} of {document.page_count:,}",
                "May be sent to Groq": "Yes" if document.online_allowed else "No",
            }
            for document in documents
        ],
        hide_index=True,
    )
    names = {document.id: document for document in documents}
    manage_id = st.selectbox(
        "Select a saved file", list(names), format_func=lambda item: f"{names[item].name} (#{item})", key="manage_document"
    )
    if manage_id is None:
        return
    document = names[manage_id]
    allowed = st.checkbox(
        "May be sent to Groq (online)",
        value=document.online_allowed,
        key=f"online_{manage_id}",
        help="When Groq is chosen, matching excerpts of this file are sent to Groq. Only allow files you may share.",
    )
    if allowed != document.online_allowed:
        library.set_online_allowed(manage_id, allowed)
        st.rerun()
    path = library.original_path(manage_id)
    if path is not None and path.exists():
        st.download_button(
            "Download original", data=path.read_bytes, file_name=document.name, on_click="ignore", key=f"download_{manage_id}"
        )
    confirmed = st.checkbox("Confirm removal of this file", key=f"remove_confirm_{manage_id}")
    if st.button("Remove from library", disabled=not confirmed, key=f"remove_{manage_id}"):
        for key in ("ask_result", "compare_result", "summary_result"):
            st.session_state.pop(key, None)
        st.session_state.removal_notice = library.remove(manage_id)
        st.rerun()


def main() -> None:
    st.title("Document Q&A")
    st.caption("Add large PDF, Word, or PowerPoint files, then ask questions, compare files, or get summaries.")
    library = open_library(str(library_path()))
    if library.has_legacy_documents():
        with st.spinner("Moving files from the previous version of this app..."):
            for name, error in library.migrate_legacy_documents():
                if error:
                    st.warning(f"{filename_label(name)} could not be moved: {error}")
    client = Ollama()
    installed = client.installed_models()
    chat, provider, embed_model = sidebar(library, client, installed)

    documents = library.documents()
    if not documents:
        st.info("Add a file using the sidebar to get started.")
        return
    for document in [item for item in documents if not item.ready]:
        st.warning(
            f"Reading of {filename_label(document.name)} stopped at {document.pages_done:,} of "
            f"{document.page_count:,} pages. It can already be searched up to that point."
        )
        if st.button(f"Continue reading {document.name}", key=f"resume_{document.id}"):
            try:
                read_document(library, document)
            except DocumentError as exc:
                st.error(str(exc))
            st.rerun()
    if provider == GROQ:
        st.info("Groq is an online service. Your question and matching excerpts from allowed files are sent to Groq.")
    if not embed_model:
        st.caption("Search by meaning is off, so only exact words are matched. See the sidebar to turn it on.")

    ask, compare, summary, manage = st.tabs(["Ask", "Compare", "Summarize", f"Library ({len(documents)})"])
    with ask:
        ask_tab(library, client, chat, embed_model, documents)
    with compare:
        compare_tab(library, client, chat, embed_model, documents)
    with summary:
        summarize_tab(library, chat, documents)
    with manage:
        library_tab(library, documents)


if __name__ == "__main__":
    st.set_page_config(page_title="Document Q&A", layout="wide")
    if "removal_notice" in st.session_state:
        if st.session_state.pop("removal_notice"):
            st.success("Removed the file and its searchable text from the library.")
        else:
            st.warning("That file was already removed.")
    try:
        main()
    except (OSError, sqlite3.Error):
        LOGGER.exception("Local document library error")
        st.error("The local library could not be accessed. Check disk space and permissions, then restart the app.")
