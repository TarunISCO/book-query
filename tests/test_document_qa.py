from io import BytesIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from docx import Document
from pptx import Presentation
from pptx.util import Inches
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import requests
from streamlit.testing.v1 import AppTest

from answers import AnswerError, answer_question, summarize
from documents import DocumentError
from library import Library, Passage
from models import GROQ_URL, ModelError, Ollama, OllamaChat, groq_chat

FONT = DictionaryObject({
    NameObject("/Font"): DictionaryObject({
        NameObject("/F1"): DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }),
    }),
})


def pdf_file(pages: list[str], *, roman_front: int = 0, chapters: tuple[tuple[str, int], ...] = ()) -> bytes:
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(300, 300)
        if text:
            page[NameObject("/Resources")] = FONT
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 10 Tf 10 150 Td ({text}) Tj ET".encode("latin-1"))
            page.replace_contents(stream)
    if roman_front:
        writer.set_page_label(0, roman_front - 1, style="/r")
        writer.set_page_label(roman_front, len(pages) - 1, style="/D", start=1)
    for title, page_index in chapters:
        writer.add_outline_item(title, page_index)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def word_file(*paragraphs: tuple[str, str]) -> bytes:
    output = BytesIO()
    doc = Document()
    for style, text in paragraphs:
        if style == "heading":
            doc.add_heading(text, level=1)
        else:
            doc.add_paragraph(text)
    doc.add_table(rows=1, cols=1).cell(0, 0).text = "Review meeting"
    doc.save(output)
    return output.getvalue()


def slide_file() -> bytes:
    output = BytesIO()
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[0])
    slide.shapes.title.text = "Launch deadline is July 10."
    slide.shapes.add_table(1, 1, Inches(1), Inches(2), Inches(4), Inches(1)).table.cell(0, 0).text = "Austin"
    deck.save(output)
    return output.getvalue()


class Interrupt(Exception):
    pass


class FakeChat:
    def __init__(self, name: str = "fake:model", remote: bool = False, note: str = "note", fail_at: int = 0):
        self.name, self.remote, self.note, self.fail_at = name, remote, note, fail_at
        self.calls: list[tuple[str, dict]] = []

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        if self.fail_at and len(self.calls) + 1 == self.fail_at:
            raise ModelError("stopped")
        self.calls.append((system, json.loads(user)))
        return f"{self.note} {len(self.calls)}"


def big_book() -> bytes:
    filler = "Clinical evidence on psychotherapy outcomes and follow up. " * 68
    pages = [filler] * 260
    pages[4] = "Sertraline is a first line option for panic disorder. " + filler
    return pdf_file(pages, roman_front=2, chapters=(("Chapter 1 Basics", 2), ("Chapter 2 Treatment", 100)))


class LibraryTests(unittest.TestCase):
    def test_large_book_without_text_cap_keeps_printed_pages_and_chapters(self):
        data = big_book()
        with TemporaryDirectory() as directory:
            library = Library(Path(directory) / "library.sqlite3")
            document_id, added = library.import_file("book.pdf", BytesIO(data))
            self.assertTrue(added)
            [document] = library.documents()
            self.assertTrue(document.ready)
            self.assertEqual(document.page_count, 260)
            self.assertGreater(sum(len(page.text) for page in library.pages(document_id, 1, 260)), 1_000_000)
            [hit] = library.search("sertraline", limit=1)
            self.assertEqual(hit.location, "p. 3 (PDF page 5)")
            self.assertEqual(
                [(section.title, section.start, section.end) for section in library.sections(document_id)],
                [("Chapter 1 Basics", 3, 100), ("Chapter 2 Treatment", 101, 260)],
            )
            self.assertEqual(library.original_path(document_id).read_bytes(), data)
            self.assertEqual(library.import_file("copy.pdf", BytesIO(data)), (document_id, False))

    def test_interrupted_reading_resumes_without_duplicates(self):
        data = big_book()
        with TemporaryDirectory() as directory:
            library = Library(Path(directory) / "library.sqlite3")

            def stop(done: int, total: int) -> None:
                raise Interrupt

            with self.assertRaises(Interrupt):
                library.import_file("book.pdf", BytesIO(data), stop)
            [partial] = library.documents()
            self.assertFalse(partial.ready)
            self.assertEqual(partial.pages_done, 20)
            self.assertEqual(len(library.search("sertraline")), 1)
            self.assertEqual(library.import_file("book.pdf", BytesIO(data)), (partial.id, True))
            [document] = library.documents()
            self.assertTrue(document.ready)
            with TemporaryDirectory() as fresh_directory:
                fresh = Library(Path(fresh_directory) / "library.sqlite3")
                fresh.import_file("book.pdf", BytesIO(data))
                self.assertEqual(document.passages, fresh.documents()[0].passages)

    def test_office_files_keyword_search_and_removal(self):
        with TemporaryDirectory() as directory:
            library = Library(Path(directory) / "library.sqlite3")
            pdf_id, _ = library.import_file("launch.pdf", BytesIO(pdf_file(["Launch deadline is June 3."])))
            library.import_file("launch.pptx", BytesIO(slide_file()))
            word_id, _ = library.import_file(
                "plan.docx", BytesIO(word_file(("heading", "Timeline"), ("body", "Launch deadline is May 1.")))
            )
            self.assertCountEqual(
                [hit.location for hit in library.search("launch deadline")],
                ["p. 1", "slide 1", "section 1 (Timeline)"],
            )
            self.assertEqual([section.title for section in library.sections(word_id)], ["Timeline"])
            self.assertIn("Austin", library.search("Austin")[0].text)
            self.assertEqual([hit.name for hit in library.search("deadline", [pdf_id])], ["launch.pdf"])
            original = library.original_path(pdf_id)
            self.assertTrue(library.remove(pdf_id))
            self.assertFalse(original.exists())
            self.assertEqual(library.search("June"), [])

    def test_unreadable_files_leave_nothing_behind(self):
        with TemporaryDirectory() as directory:
            library = Library(Path(directory) / "library.sqlite3")
            with self.assertRaisesRegex(DocumentError, "No selectable text"):
                library.import_file("scan.pdf", BytesIO(pdf_file([""])))
            with self.assertRaisesRegex(DocumentError, "Could not read"):
                library.import_file("broken.docx", BytesIO(b"not a Word file"))
            pictures = BytesIO()
            Document().save(pictures)
            pictures.seek(0)
            with self.assertRaisesRegex(DocumentError, "No selectable text"):
                library.import_file("pictures.docx", pictures, lambda done, total: done / total)
            self.assertEqual(library.documents(), [])
            self.assertEqual(list(library.files.iterdir()), [])

    def test_meaning_search_finds_passages_without_shared_words(self):
        with TemporaryDirectory() as directory:
            library = Library(Path(directory) / "library.sqlite3")
            library.import_file("cardio.docx", BytesIO(word_file(("body", "Atrial fibrillation needs anticoagulation."))))
            library.import_file("other.docx", BytesIO(word_file(("body", "Budget approved for spring."))))
            rows = library.passages_without_vectors("fake", 0, 100)
            vectors = [[1.0, 0.0] if "fibrillation" in body else [0.0, 1.0] for _, _, body in rows]
            library.save_vectors("fake", [(passage_id, document_id) for passage_id, document_id, _ in rows], vectors)
            self.assertEqual(library.missing_vectors("fake"), 0)
            self.assertEqual(library.search("irregular heartbeat"), [])
            hits = library.search("irregular heartbeat", query_vector=[0.9, 0.1], model="fake", limit=1)
            self.assertEqual([hit.name for hit in hits], ["cardio.docx"])
            other = next(document.id for document in library.documents() if document.name == "other.docx")
            library.remove(other)
            other, _ = library.import_file("other.docx", BytesIO(word_file(("body", "Budget approved for spring."))))
            rows = library.passages_without_vectors("fake", 0, 100)
            library.save_vectors("fake", [(passage_id, document_id) for passage_id, document_id, _ in rows], [[0.0, 1.0]])
            hits = library.search("money", [other], query_vector=[0.1, 0.9], model="fake")
            self.assertEqual([hit.name for hit in hits], ["other.docx"])

    def test_library_from_previous_version_is_moved(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "library.sqlite3"
            with sqlite3.connect(path) as db:
                db.executescript("""
                    CREATE TABLE documents (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
                        digest TEXT NOT NULL UNIQUE, original BLOB NOT NULL);
                    CREATE VIRTUAL TABLE passages USING fts5(document_id UNINDEXED, location UNINDEXED, body);
                """)
                db.execute(
                    "INSERT INTO documents (name, digest, original) VALUES (?, ?, ?)",
                    ("old.docx", "x", word_file(("body", "Saved before the upgrade."))),
                )
                db.execute(
                    "INSERT INTO documents (name, digest, original) VALUES (?, ?, ?)",
                    ("scan.pdf", "y", pdf_file([""])),
                )
            db.close()
            library = Library(path)
            self.assertTrue(library.has_legacy_documents())
            (moved, error), (unmoved, reason) = library.migrate_legacy_documents()
            self.assertEqual((moved, error, unmoved), ("old.docx", None, "scan.pdf"))
            self.assertIn("No selectable text", reason)
            self.assertEqual((Path(directory) / "Files that could not be moved" / "scan.pdf").read_bytes(), pdf_file([""]))
            self.assertFalse(library.has_legacy_documents())
            self.assertEqual([hit.name for hit in library.search("upgrade")], ["old.docx"])


class AnswerTests(unittest.TestCase):
    def test_question_sends_only_retrieved_excerpts_with_page_locations(self):
        chat = FakeChat()
        passage = Passage(1, 1, "book.pdf", "pdf", 5, "3", "Sertraline is first line.")
        self.assertEqual(answer_question(chat, "What is first line?", [passage]), "note 1")
        self.assertEqual(chat.calls[0][1], {
            "question": "What is first line?",
            "excerpts": [{"id": 1, "document": "book.pdf", "location": "p. 3 (PDF page 5)", "text": "Sertraline is first line."}],
        })
        answer_question(chat, "Compare", [passage], compare=True)
        self.assertIn("Compare what each named document says", chat.calls[1][0])
        with self.assertRaisesRegex(AnswerError, "No matching passages"):
            answer_question(chat, "When?", [])
        self.assertEqual(len(chat.calls), 2)

    def test_summary_map_reduce_resumes_and_is_cached(self):
        pages = [f"Page {number} findings. " + "Detail " * 420 for number in range(30)]
        with TemporaryDirectory() as directory:
            library = Library(Path(directory) / "library.sqlite3")
            document_id, _ = library.import_file("book.pdf", BytesIO(pdf_file(pages)))
            [document] = library.documents()
            with self.assertRaisesRegex(ModelError, "stopped"):
                summarize(FakeChat(note="x" * 5000, fail_at=4), library, document, 1, 30)
            chat = FakeChat(note="x" * 5000)
            progress = []
            summarize(chat, library, document, 1, 30, lambda done, total: progress.append((done, total)))
            notes_calls = [call for call in chat.calls if "taking notes" in call[0]]
            self.assertEqual(len(notes_calls), 7)
            self.assertEqual(progress[-1], (10, 10))
            final = chat.calls[-1][1]
            self.assertIn("Write a clear summary", chat.calls[-1][0])
            self.assertLessEqual(sum(len(note["notes"]) for note in final["notes"]), 12_000)
            self.assertEqual(final["part"], "p. 1 to p. 30")
            again = FakeChat(note="x" * 5000)
            self.assertEqual(summarize(again, library, document, 1, 30), f"{'x' * 5000} {len(chat.calls)}")
            self.assertEqual(again.calls, [])
            with patch("answers.REMOTE_SUMMARY_CHARS", 50_000), self.assertRaisesRegex(AnswerError, "too long for Groq"):
                summarize(FakeChat(name="groq:x", remote=True), library, document, 1, 30)

    def test_summary_rejects_pages_without_text(self):
        with TemporaryDirectory() as directory:
            library = Library(Path(directory) / "library.sqlite3")
            library.import_file("book.pdf", BytesIO(pdf_file(["Some text.", ""])))
            [document] = library.documents()
            with self.assertRaisesRegex(AnswerError, "no readable text"):
                summarize(FakeChat(), library, document, 2, 2)


class ModelTests(unittest.TestCase):
    @patch("models.requests.post")
    def test_ollama_chat_turns_off_thinking_and_retries_for_older_models(self, post):
        rejected = Mock(status_code=400, text='{"error":"model does not support thinking"}')
        accepted = Mock(status_code=200)
        accepted.json.return_value = {"message": {"content": "Answer [1]"}}
        post.side_effect = [rejected, accepted]
        self.assertEqual(OllamaChat("qwen3.5:4b").complete("system", "user", 100), "Answer [1]")
        self.assertFalse(post.call_args_list[0].kwargs["json"]["think"])
        self.assertNotIn("think", post.call_args_list[1].kwargs["json"])
        self.assertEqual(post.call_args.kwargs["json"]["options"]["num_predict"], 100)

    @patch("models.requests.post", side_effect=requests.ConnectionError)
    def test_ollama_not_running_is_actionable(self, post):
        with self.assertRaisesRegex(ModelError, "Ollama is not running"):
            Ollama().embed("qwen3-embedding:0.6b", ["text"])

    @patch("models.time.sleep")
    @patch("models.requests.post")
    def test_groq_waits_for_rate_limit_then_answers(self, post, sleep):
        limited = Mock(status_code=429, headers={"retry-after": "7"})
        accepted = Mock(status_code=200)
        accepted.json.return_value = {"choices": [{"message": {"content": "Done"}, "finish_reason": "stop"}]}
        post.side_effect = [limited, accepted]
        self.assertEqual(groq_chat("key", "openai/gpt-oss-120b").complete("system", "user", 50), "Done")
        sleep.assert_called_once_with(7.0)
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["max_completion_tokens"], 50)
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assertEqual(post.call_args.args[0], f"{GROQ_URL}/chat/completions")
        self.assertFalse(post.call_args.kwargs["allow_redirects"])


def fake_local_ai(url: str, **kwargs) -> Mock:
    response = Mock(status_code=200)
    if url.endswith("/api/embed"):
        response.json.return_value = {
            "embeddings": [[1.0, 0.0] if "June" in text or "deadline" in text else [0.0, 1.0] for text in kwargs["json"]["input"]]
        }
    elif url.endswith("/api/chat"):
        response.json.return_value = {"message": {"content": "June 3 [1]."}}
    else:
        response.json.return_value = {"choices": [{"message": {"content": "Online June 3 [1]."}, "finish_reason": "stop"}]}
    return response


class AppTests(unittest.TestCase):
    def test_upload_ask_locally_then_groq_only_with_permission(self):
        tags = Mock(status_code=200)
        tags.json.return_value = {"models": [{"name": "qwen3.5:4b"}, {"name": "qwen3-embedding:0.6b"}]}
        with (
            TemporaryDirectory() as directory,
            patch.dict("os.environ", {"LOCALAPPDATA": directory}),
            patch("models.requests.get", return_value=tags),
            patch("models.requests.post", side_effect=fake_local_ai) as post,
        ):
            app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=30).run()
            self.assertFalse(app.exception)
            app.file_uploader[0].set_value([
                ("launch.pdf", pdf_file(["Launch deadline is June 3."]), "application/pdf"),
                (
                    "plan.docx",
                    word_file(("body", "Budget approved in spring.")),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ),
            ]).run()
            next(button for button in app.button if button.label == "Add to library").click().run()
            self.assertFalse(app.exception)
            library = Library(Path(directory) / "Document QA" / "library.sqlite3")
            self.assertCountEqual([doc.name for doc in library.documents()], ["launch.pdf", "plan.docx"])
            self.assertEqual(library.missing_vectors("qwen3-embedding:0.6b"), 0)

            next(item for item in app.text_area if item.label == "Question").set_value("When is launch?")
            next(button for button in app.button if button.label == "Ask").click().run()
            self.assertFalse(app.exception)
            self.assertIn("June 3 [1].", [element.value for element in app.markdown])
            self.assertTrue(any(element.label == "[1] launch.pdf - p. 1" for element in app.expander))

            app.multiselect(key="compare_docs").set_value([doc.id for doc in library.documents()]).run()
            next(item for item in app.text_area if item.label == "What should be compared?").set_value("Deadlines")
            post.reset_mock()
            next(button for button in app.button if button.label == "Compare").click().run()
            self.assertFalse(app.exception)
            compared = json.loads(next(
                call for call in post.call_args_list if call.args[0].endswith("/api/chat")
            ).kwargs["json"]["messages"][1]["content"])
            self.assertEqual({excerpt["document"] for excerpt in compared["excerpts"]}, {"launch.pdf", "plan.docx"})

            app.button(key="summary_button").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.markdown[-1].value, "June 3 [1].")

            app.radio(key="provider").set_value("Groq (online)").run()
            next(item for item in app.text_input if item.label == "Groq API key").set_value("test-key").run()
            post.reset_mock()
            next(button for button in app.button if button.label == "Ask").click().run()
            self.assertTrue(any("None of these files may be sent to Groq" in item.value for item in app.warning))
            self.assertFalse(any(call.args[0].startswith(GROQ_URL) for call in post.call_args_list))

            pdf_id = next(doc.id for doc in library.documents() if doc.name == "launch.pdf")
            app.selectbox(key="manage_document").set_value(pdf_id).run()
            app.checkbox(key=f"online_{pdf_id}").check().run()
            next(button for button in app.button if button.label == "Ask").click().run()
            self.assertFalse(app.exception)
            groq_calls = [call for call in post.call_args_list if call.args[0].startswith(GROQ_URL)]
            self.assertEqual(len(groq_calls), 1)
            sent = json.loads(groq_calls[0].kwargs["json"]["messages"][1]["content"])
            self.assertEqual({excerpt["document"] for excerpt in sent["excerpts"]}, {"launch.pdf"})
            self.assertIn("Online June 3 [1].", [element.value for element in app.markdown])

            app.checkbox(key=f"remove_confirm_{pdf_id}").check().run()
            next(button for button in app.button if button.label == "Remove from library").click().run()
            self.assertFalse(app.exception)
            self.assertIsNone(library.original_path(pdf_id))
