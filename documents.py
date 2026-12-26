from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table
from docx.text.paragraph import Paragraph
from lxml.etree import XMLSyntaxError
from pptx import Presentation
from pptx.shapes.autoshape import Shape
from pptx.shapes.base import BaseShape
from pptx.shapes.graphfrm import GraphicFrame
from pptx.shapes.group import GroupShape
from pypdf import PdfReader
from pypdf.errors import DependencyError, PyPdfError

MAX_FILE_MB = 500
MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024
MAX_OFFICE_UNPACKED_BYTES = 2 * 1024 * 1024 * 1024
MAX_OFFICE_XML_BYTES = 300 * 1024 * 1024
SUPPORTED_TYPES = ("pdf", "docx", "pptx")
WORD_PART_CHARS = 4_000
CHUNK_SIZE = 1_200
CHUNK_OVERLAP = 180
READ_ERROR = "Could not read this file. Check that it opens normally and matches its extension."


class DocumentError(ValueError):
    pass


@dataclass(frozen=True)
class Page:
    number: int
    label: str
    text: str


@dataclass(frozen=True)
class Section:
    title: str
    level: int
    start: int
    end: int


def clean_text(raw: str) -> str:
    return " ".join(re.sub(r"([a-z])-[ \t]*\r?\n\s*([a-z])", r"\1\2", raw).split())


def split_text(text: str) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + CHUNK_SIZE - CHUNK_OVERLAP, end)
            if boundary != -1:
                end = boundary
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - CHUNK_OVERLAP
    return [chunk for chunk in chunks if chunk]


def _sections_with_ends(items: list[tuple[str, int, int]], count: int) -> list[Section]:
    sections = []
    for index, (title, level, start) in enumerate(items):
        end = next((later for _, later_level, later in items[index + 1:] if later_level <= level), count + 1) - 1
        if 1 <= start <= count and end >= start:
            sections.append(Section(title, level, start, end))
    return sections


class PdfDocument:
    def __init__(self, reader: PdfReader):
        self.reader = reader
        self.count = len(reader.pages)
        try:
            self.labels = list(reader.page_labels)
        except (PyPdfError, ValueError, KeyError, TypeError, IndexError):
            self.labels = []

    def label(self, number: int) -> str:
        return self.labels[number - 1] if len(self.labels) == self.count else str(number)

    def pages(self, start: int = 1) -> Iterator[Page]:
        for number in range(start, self.count + 1):
            try:
                text = clean_text(self.reader.pages[number - 1].extract_text() or "")
            except Exception:  # A damaged page should not stop a whole book from importing.
                text = ""
            yield Page(number, self.label(number), text)

    def sections(self) -> list[Section]:
        items: list[tuple[str, int, int]] = []

        def walk(entries: list, level: int) -> None:
            for entry in entries:
                if isinstance(entry, list):
                    if level < 3:
                        walk(entry, level + 1)
                    continue
                try:
                    page = self.reader.get_destination_page_number(entry)
                    title = " ".join(str(entry.title).split())
                except Exception:
                    continue
                if page is not None and page >= 0 and title:
                    items.append((title[:200], level, page + 1))

        try:
            walk(self.reader.outline, 1)
        except Exception:
            return []
        return _sections_with_ends(items, self.count)


class WordDocument:
    def __init__(self, path: Path):
        self.parts: list[Page] = []
        headings: list[tuple[str, int, int]] = []
        heading = ""
        lines: list[str] = []
        size = 0

        def flush() -> None:
            nonlocal lines, size
            text = clean_text("\n".join(lines))
            if text:
                self.parts.append(Page(len(self.parts) + 1, heading, text))
            lines, size = [], 0

        for block in Document(str(path)).iter_inner_content():
            if isinstance(block, Paragraph):
                style = block.style.name if block.style is not None else ""
                level = 1 if style == "Title" else int(match.group(1)) if (match := re.fullmatch(r"Heading (\d)", style)) else 0
                if level and block.text.strip():
                    flush()
                    heading = " ".join(block.text.split())[:200]
                    if level <= 2:
                        headings.append((heading, level, len(self.parts) + 1))
                line = block.text
            elif isinstance(block, Table):
                line = "\n".join(" | ".join(cell.text for cell in row.cells) for row in block.rows)
            else:
                continue
            if size and size + len(line) > WORD_PART_CHARS:
                flush()
            lines.append(line)
            size += len(line) + 1
        flush()
        self.count = len(self.parts)
        self._sections = _sections_with_ends(headings, self.count)

    def pages(self, start: int = 1) -> Iterator[Page]:
        yield from self.parts[start - 1:]

    def sections(self) -> list[Section]:
        return self._sections


def _slide_text(shapes: Iterator[BaseShape]) -> Iterator[str]:
    for shape in shapes:
        if isinstance(shape, GroupShape):
            yield from _slide_text(iter(shape.shapes))
        elif isinstance(shape, GraphicFrame) and shape.has_table:
            for row in shape.table.rows:
                yield " | ".join(cell.text for cell in row.cells)
        elif isinstance(shape, Shape) and shape.has_text_frame:
            yield shape.text


class SlideDocument:
    def __init__(self, path: Path):
        self.slides = list(Presentation(str(path)).slides)
        self.count = len(self.slides)

    def pages(self, start: int = 1) -> Iterator[Page]:
        for number in range(start, self.count + 1):
            slide = self.slides[number - 1]
            yield Page(number, str(number), clean_text("\n".join(_slide_text(iter(slide.shapes)))))

    def sections(self) -> list[Section]:
        return []


OpenDocument = PdfDocument | WordDocument | SlideDocument


def document_kind(name: str) -> str:
    kind = Path(name).suffix.lower().lstrip(".")
    if kind not in SUPPORTED_TYPES:
        raise DocumentError("Choose a PDF, DOCX, or PPTX file.")
    return kind


@contextmanager
def open_document(path: Path, kind: str) -> Iterator[OpenDocument]:
    if path.stat().st_size > MAX_FILE_BYTES:
        raise DocumentError(f"Files must be {MAX_FILE_MB} MB or smaller.")
    stream = None
    try:
        if kind == "pdf":
            stream = path.open("rb")
            reader = PdfReader(stream)
            if reader.is_encrypted and not reader.decrypt(""):
                raise DocumentError("Password-protected PDFs are not supported.")
            document: OpenDocument = PdfDocument(reader)
        else:
            with ZipFile(path) as archive:
                entries = archive.infolist()
                if sum(entry.file_size for entry in entries) > MAX_OFFICE_UNPACKED_BYTES or sum(
                    entry.file_size for entry in entries if entry.filename.endswith((".xml", ".rels"))
                ) > MAX_OFFICE_XML_BYTES:
                    raise DocumentError("This Office file is too large after decompression.")
            document = WordDocument(path) if kind == "docx" else SlideDocument(path)
    except Exception as exc:
        if stream is not None:
            stream.close()
        if isinstance(exc, DocumentError):
            raise
        if isinstance(exc, DependencyError):
            raise DocumentError("This PDF uses encryption that this app cannot read.") from exc
        if isinstance(exc, (BadZipFile, KeyError, PackageNotFoundError, PyPdfError, XMLSyntaxError, ValueError)):
            raise DocumentError(READ_ERROR) from exc
        raise
    try:
        yield document
    finally:
        if stream is not None:
            stream.close()
