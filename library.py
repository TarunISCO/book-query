from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import logging
import os
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import BinaryIO

import numpy as np

from documents import MAX_FILE_BYTES, MAX_FILE_MB, DocumentError, Page, Section, document_kind, open_document, split_text

Progress = Callable[[int, int], None]
LOGGER = logging.getLogger(__name__)
RESULT_LIMIT = 8
CANDIDATES = 60
RRF_K = 60
PAGE_BATCH = 20
COPY_BLOCK = 8 * 1024 * 1024
STOP_WORDS = frozenset(
    "a an and are as at be by can could did do does for from had has have how i in is it me of "
    "on or please say should tell than that the their them there these they this to was were "
    "what when where which who why will with would you about between compare explain summarize".split()
)


def describe_location(kind: str, page: int, label: str) -> str:
    if kind == "pdf":
        return f"p. {label}" if label == str(page) else f"p. {label} (PDF page {page})"
    if kind == "pptx":
        return f"slide {page}"
    return f"section {page}" + (f" ({label})" if label else "")


@dataclass(frozen=True)
class SavedDocument:
    id: int
    name: str
    kind: str
    size: int
    page_count: int
    pages_done: int
    ready: bool
    passages: int
    online_allowed: bool


@dataclass(frozen=True)
class Passage:
    id: int
    document_id: int
    name: str
    kind: str
    page: int
    label: str
    text: str

    @property
    def location(self) -> str:
        return describe_location(self.kind, self.page, self.label)


class Library:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.files = path.parent / "files"
        self.files.mkdir(exist_ok=True)
        self._lock = Lock()
        self._vectors: tuple[tuple, np.ndarray, np.ndarray, np.ndarray] | None = None
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            columns = {row[1] for row in db.execute("PRAGMA table_info(documents)")}
            if "original" in columns:
                db.execute("ALTER TABLE documents RENAME TO legacy_documents")
                db.execute("DROP TABLE IF EXISTS passages")
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
                    digest TEXT NOT NULL UNIQUE, kind TEXT NOT NULL, size INTEGER NOT NULL,
                    page_count INTEGER NOT NULL DEFAULT 0, pages_done INTEGER NOT NULL DEFAULT 0,
                    passage_count INTEGER NOT NULL DEFAULT 0, ready INTEGER NOT NULL DEFAULT 0,
                    online_allowed INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS pages (
                    document_id INTEGER NOT NULL, number INTEGER NOT NULL,
                    label TEXT NOT NULL, text TEXT NOT NULL,
                    PRIMARY KEY (document_id, number)
                ) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS sections (
                    document_id INTEGER NOT NULL, position INTEGER NOT NULL, title TEXT NOT NULL,
                    level INTEGER NOT NULL, start_page INTEGER NOT NULL, end_page INTEGER NOT NULL,
                    PRIMARY KEY (document_id, position)
                ) WITHOUT ROWID;
                CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(
                    document_id UNINDEXED, page UNINDEXED, body, tokenize='porter unicode61'
                );
                CREATE TABLE IF NOT EXISTS vectors (
                    passage_id INTEGER NOT NULL, model TEXT NOT NULL,
                    document_id INTEGER NOT NULL, vector BLOB NOT NULL,
                    PRIMARY KEY (passage_id, model)
                ) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS summaries (
                    document_id INTEGER NOT NULL, start_page INTEGER NOT NULL, end_page INTEGER NOT NULL,
                    model TEXT NOT NULL, stage TEXT NOT NULL, text TEXT NOT NULL,
                    PRIMARY KEY (document_id, start_page, end_page, model, stage)
                ) WITHOUT ROWID;
            """)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        try:
            with db:
                yield db
        finally:
            db.close()

    def _file(self, digest: str, kind: str) -> Path:
        return self.files / f"{digest}.{kind}"

    def import_file(self, name: str, source: BinaryIO, progress: Progress | None = None) -> tuple[int, bool]:
        """Copy a file into the library and index it. Returns (document id, whether it was new or resumed)."""
        kind = document_kind(name)
        hasher = sha256()
        size = 0
        with NamedTemporaryFile(dir=self.files, suffix=".part", delete=False) as temp:
            temp_path = Path(temp.name)
            try:
                while block := source.read(COPY_BLOCK):
                    size += len(block)
                    if size > MAX_FILE_BYTES:
                        raise DocumentError(f"Files must be {MAX_FILE_MB} MB or smaller.")
                    hasher.update(block)
                    temp.write(block)
            except BaseException:
                temp.close()
                temp_path.unlink(missing_ok=True)
                raise
        digest = hasher.hexdigest()
        with self._connect() as db:
            row = db.execute("SELECT id, kind, ready FROM documents WHERE digest = ?", (digest,)).fetchone()
            if row and row[2]:
                temp_path.unlink(missing_ok=True)
                return row[0], False
            if row:
                document_id, kind = row[0], row[1]
            else:
                document_id = db.execute(
                    "INSERT INTO documents (name, digest, kind, size) VALUES (?, ?, ?, ?)",
                    (name, digest, kind, size),
                ).lastrowid
        os.replace(temp_path, self._file(digest, kind))
        try:
            self.index(document_id, progress)
        except DocumentError:
            self.remove(document_id)
            raise
        return document_id, True

    def index(self, document_id: int, progress: Progress | None = None) -> None:
        """Index pages that are not stored yet, so an interrupted import continues where it stopped."""
        with self._connect() as db:
            digest, kind, done = db.execute(
                "SELECT digest, kind, pages_done FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        path = self._file(digest, kind)
        if not path.exists():
            raise DocumentError("The saved copy of this file is missing. Remove it and add it again.")
        with open_document(path, kind) as document:
            total = document.count
            if not total:
                raise DocumentError("No selectable text was found. Scanned pages and images are not supported.")
            with self._connect() as db:
                db.execute("UPDATE documents SET page_count = ? WHERE id = ?", (total, document_id))
                if not done:
                    db.execute("DELETE FROM sections WHERE document_id = ?", (document_id,))
                    db.executemany(
                        "INSERT INTO sections VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            (document_id, position, section.title, section.level, section.start, section.end)
                            for position, section in enumerate(document.sections())
                        ),
                    )
            batch: list[Page] = []
            for page in document.pages(done + 1):
                batch.append(page)
                if len(batch) == PAGE_BATCH:
                    self._save_pages(document_id, batch)
                    batch = []
                    if progress:
                        progress(page.number, total)
            if batch:
                self._save_pages(document_id, batch)
            if progress:
                progress(total, total)
        with self._connect() as db:
            if not db.execute("SELECT passage_count FROM documents WHERE id = ?", (document_id,)).fetchone()[0]:
                raise DocumentError("No selectable text was found. Scanned pages and images are not supported.")
            db.execute("UPDATE documents SET ready = 1 WHERE id = ?", (document_id,))

    def _save_pages(self, document_id: int, pages: list[Page]) -> None:
        rows = [(document_id, page.number, chunk) for page in pages for chunk in split_text(page.text)]
        with self._connect() as db:
            db.executemany(
                "INSERT OR REPLACE INTO pages VALUES (?, ?, ?, ?)",
                ((document_id, page.number, page.label, page.text) for page in pages),
            )
            db.executemany("INSERT INTO passages (document_id, page, body) VALUES (?, ?, ?)", rows)
            db.execute(
                "UPDATE documents SET pages_done = ?, passage_count = passage_count + ? WHERE id = ?",
                (pages[-1].number, len(rows), document_id),
            )

    def documents(self) -> list[SavedDocument]:
        with self._connect() as db:
            return [
                SavedDocument(*row[:6], bool(row[6]), row[7], bool(row[8]))
                for row in db.execute(
                    "SELECT id, name, kind, size, page_count, pages_done, ready, passage_count, online_allowed "
                    "FROM documents ORDER BY id DESC"
                )
            ]

    def set_online_allowed(self, document_id: int, allowed: bool) -> None:
        with self._connect() as db:
            db.execute("UPDATE documents SET online_allowed = ? WHERE id = ?", (int(allowed), document_id))

    def original_path(self, document_id: int) -> Path | None:
        with self._connect() as db:
            row = db.execute("SELECT digest, kind FROM documents WHERE id = ?", (document_id,)).fetchone()
        return self._file(*row) if row else None

    def remove(self, document_id: int) -> bool:
        with self._connect() as db:
            row = db.execute("SELECT digest, kind FROM documents WHERE id = ?", (document_id,)).fetchone()
            for table in ("passages", "pages", "sections", "vectors", "summaries"):
                db.execute(f"DELETE FROM {table} WHERE document_id = ?", (document_id,))
            db.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        with self._lock:
            self._vectors = None
        if row:
            self._file(*row).unlink(missing_ok=True)
        return bool(row)

    def sections(self, document_id: int) -> list[Section]:
        with self._connect() as db:
            return [
                Section(*row)
                for row in db.execute(
                    "SELECT title, level, start_page, end_page FROM sections WHERE document_id = ? ORDER BY position",
                    (document_id,),
                )
            ]

    def pages(self, document_id: int, start: int, end: int) -> list[Page]:
        with self._connect() as db:
            return [
                Page(*row)
                for row in db.execute(
                    "SELECT number, label, text FROM pages WHERE document_id = ? AND number BETWEEN ? AND ? "
                    "ORDER BY number",
                    (document_id, start, end),
                )
            ]

    def text_length(self, document_id: int, start: int, end: int) -> int:
        with self._connect() as db:
            return db.execute(
                "SELECT coalesce(sum(length(text)), 0) FROM pages WHERE document_id = ? AND number BETWEEN ? AND ?",
                (document_id, start, end),
            ).fetchone()[0]

    def page_label(self, document_id: int, number: int) -> str:
        with self._connect() as db:
            row = db.execute(
                "SELECT label FROM pages WHERE document_id = ? AND number = ?", (document_id, number)
            ).fetchone()
        return row[0] if row else str(number)

    def summary(self, document_id: int, start: int, end: int, model: str, stage: str) -> str | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT text FROM summaries WHERE document_id = ? AND start_page = ? AND end_page = ? "
                "AND model = ? AND stage = ?",
                (document_id, start, end, model, stage),
            ).fetchone()
        return row[0] if row else None

    def save_summary(self, document_id: int, start: int, end: int, model: str, stage: str, text: str) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO summaries VALUES (?, ?, ?, ?, ?, ?)",
                (document_id, start, end, model, stage, text),
            )

    def missing_vectors(self, model: str) -> int:
        with self._connect() as db:
            total = db.execute("SELECT coalesce(sum(passage_count), 0) FROM documents").fetchone()[0]
            done = db.execute("SELECT count(*) FROM vectors WHERE model = ?", (model,)).fetchone()[0]
        return max(total - done, 0)

    def passages_without_vectors(self, model: str, after: int, limit: int) -> list[tuple[int, int, str]]:
        with self._connect() as db:
            return db.execute(
                "SELECT rowid, document_id, body FROM passages WHERE rowid > ? AND NOT EXISTS "
                "(SELECT 1 FROM vectors WHERE passage_id = passages.rowid AND model = ?) ORDER BY rowid LIMIT ?",
                (after, model, limit),
            ).fetchall()

    def save_vectors(self, model: str, rows: Sequence[tuple[int, int]], vectors: Sequence[Sequence[float]]) -> None:
        matrix = np.asarray(vectors, dtype=np.float32)
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        with self._connect() as db:
            db.executemany(
                "INSERT OR REPLACE INTO vectors VALUES (?, ?, ?, ?)",
                (
                    (passage_id, model, document_id, vector.astype(np.float16).tobytes())
                    for (passage_id, document_id), vector in zip(rows, matrix, strict=True)
                ),
            )
        with self._lock:
            self._vectors = None

    def _vector_matrix(self, model: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with self._connect() as db:
            version = (model, *db.execute(
                "SELECT count(*), coalesce(sum(passage_id), 0), coalesce(max(passage_id), 0) FROM vectors WHERE model = ?",
                (model,),
            ).fetchone())
            with self._lock:
                if self._vectors and self._vectors[0] == version:
                    return self._vectors[1:]
            rows = db.execute(
                "SELECT passage_id, document_id, vector FROM vectors WHERE model = ? ORDER BY passage_id", (model,)
            ).fetchall()
        ids = np.array([row[0] for row in rows], dtype=np.int64)
        documents = np.array([row[1] for row in rows], dtype=np.int64)
        matrix = (
            np.frombuffer(b"".join(row[2] for row in rows), dtype=np.float16).reshape(len(rows), -1).astype(np.float32)
            if rows else np.zeros((0, 0), dtype=np.float32)
        )
        with self._lock:
            self._vectors = (version, ids, documents, matrix)
        return ids, documents, matrix

    def _keyword_ids(self, question: str, document_ids: Sequence[int] | None, limit: int) -> list[int]:
        words = re.findall(r"[^\W_]+", question.lower())
        terms = list(dict.fromkeys(word for word in words if word not in STOP_WORDS))[:32]
        if not terms:
            return []
        query = " OR ".join(f'"{term}"' for term in terms)
        sql = "SELECT rowid FROM passages WHERE passages MATCH ?"
        parameters: list = [query]
        if document_ids:
            sql += f" AND document_id IN ({','.join('?' * len(document_ids))})"
            parameters.extend(document_ids)
        with self._connect() as db:
            return [row[0] for row in db.execute(f"{sql} ORDER BY rank LIMIT ?", (*parameters, limit))]

    def _meaning_ids(
        self, query_vector: Sequence[float], model: str, document_ids: Sequence[int] | None, limit: int
    ) -> list[int]:
        ids, documents, matrix = self._vector_matrix(model)
        if not len(ids):
            return []
        query = np.asarray(query_vector, dtype=np.float32)
        if query.shape != (matrix.shape[1],):
            return []
        if document_ids:
            keep = np.isin(documents, list(document_ids))
            ids, matrix = ids[keep], matrix[keep]
            if not len(ids):
                return []
        scores = matrix @ (query / max(float(np.linalg.norm(query)), 1e-12))
        top = np.argpartition(-scores, min(limit, len(scores)) - 1)[:limit]
        return [int(ids[index]) for index in top[np.argsort(-scores[top])]]

    def search(
        self,
        question: str,
        document_ids: Sequence[int] | None = None,
        limit: int = RESULT_LIMIT,
        query_vector: Sequence[float] | None = None,
        model: str | None = None,
    ) -> list[Passage]:
        """Hybrid search: keyword (BM25) and meaning (vector) rankings merged with reciprocal rank fusion."""
        rankings = [self._keyword_ids(question, document_ids, CANDIDATES)]
        if query_vector is not None and model:
            rankings.append(self._meaning_ids(query_vector, model, document_ids, CANDIDATES))
        scores: dict[int, float] = {}
        for ranking in rankings:
            for rank, passage_id in enumerate(ranking):
                scores[passage_id] = scores.get(passage_id, 0.0) + 1 / (RRF_K + rank + 1)
        chosen = sorted(scores, key=lambda passage_id: (-scores[passage_id], passage_id))[:limit]
        if not chosen:
            return []
        with self._connect() as db:
            rows = db.execute(
                f"""
                SELECT passages.rowid, passages.document_id, documents.name, documents.kind,
                       passages.page, coalesce(pages.label, passages.page), passages.body
                FROM passages
                JOIN documents ON documents.id = passages.document_id
                LEFT JOIN pages ON pages.document_id = passages.document_id AND pages.number = passages.page
                WHERE passages.rowid IN ({','.join('?' * len(chosen))})
                """,
                chosen,
            ).fetchall()
        found = {row[0]: Passage(row[0], row[1], row[2], row[3], row[4], str(row[5]), row[6]) for row in rows}
        return [found[passage_id] for passage_id in chosen if passage_id in found]

    def has_legacy_documents(self) -> bool:
        with self._connect() as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'legacy_documents'").fetchone():
                return False
            return bool(db.execute("SELECT 1 FROM legacy_documents LIMIT 1").fetchone())

    def migrate_legacy_documents(self) -> list[tuple[str, str | None]]:
        """Move files saved by the earlier version of the app into the new library."""
        results = []
        with self._connect() as db:
            legacy = db.execute("SELECT id, name FROM legacy_documents ORDER BY id").fetchall()
        for legacy_id, name in legacy:
            with self._connect() as db:
                original = db.execute("SELECT original FROM legacy_documents WHERE id = ?", (legacy_id,)).fetchone()[0]
            try:
                self.import_file(name, BytesIO(original))
                results.append((name, None))
            except Exception as exc:
                if not isinstance(exc, DocumentError):
                    LOGGER.exception("Could not move %s from the previous version", name)
                reason = str(exc) if isinstance(exc, DocumentError) else "It could not be read."
                kept = self._keep_unmoved(name, original)
                results.append((name, f"{reason} The original file was kept here: {kept}"))
            with self._connect() as db:
                db.execute("DELETE FROM legacy_documents WHERE id = ?", (legacy_id,))
        with self._connect() as db:
            db.execute("DROP TABLE IF EXISTS legacy_documents")
        return results

    def _keep_unmoved(self, name: str, data: bytes) -> Path:
        folder = self.files.parent / "Files that could not be moved"
        folder.mkdir(exist_ok=True)
        safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", Path(name).name).strip(" .") or "file"
        target = folder / safe
        number = 1
        while target.exists():
            number += 1
            target = folder / f"{Path(safe).stem} ({number}){Path(safe).suffix}"
        target.write_bytes(data)
        return target
