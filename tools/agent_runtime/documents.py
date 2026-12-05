"""Durable exact-source storage for the agent host (not a semantic owner).

The existing ``knowledge_records.Record``/``Ref`` contract is reused for
export. This module fills its persistence and occurrence-retrieval gap; it
does not replace NABT evidence-lifecycle checkers or confer a NABT license.
Offsets are Unicode code points in the original, unnormalised text. Search
normalisation is a lossy retrieval aid with an explicit original-span map.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import threading
import unicodedata
from urllib.parse import quote as urlquote
from uuid import uuid4

from tools.lexical_training.knowledge_records import Record, canonical


NORMALIZATION = "nabt.agent.search.arabic-fold.v1"
SCOPE = "SOURCE_BYTES_ONLY"
MAX_DOCUMENT_BYTES = 1_048_576
MAX_STORE_BYTES = 33_554_432
MAX_DOCUMENTS = 1000
SUPPORTED_SUFFIXES = frozenset({".txt", ".md", ".json", ".csv"})
_ALEF = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي"})


class DocumentError(ValueError):
    """An explicit input, integrity, or host storage limit failure."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utf8(text: str) -> bytes:
    if type(text) is not str:
        raise DocumentError("TEXT_MUST_BE_STRING")
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DocumentError("INVALID_UNICODE") from exc


def _identifier(value: str, name: str) -> str:
    if (type(value) is not str or not value or value != value.strip()
            or len(value) > 256 or any(unicodedata.category(c).startswith("C") for c in value)):
        raise DocumentError("INVALID_" + name)
    _utf8(value)
    return value


def normalize_with_offsets(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Return the retrieval projection and each character's original interval.

    Arabic vowel/Quranic combining marks and tatweel are removed; alef forms
    and alef maqsura are folded; case is folded and whitespace runs collapsed.
    The projection is never a source identity or evidence quote.
    """
    _utf8(text)
    chars: list[str] = []
    offsets: list[tuple[int, int]] = []
    for index, char in enumerate(text):
        arabic_mark = (unicodedata.category(char) == "Mn"
                       and ("\u0610" <= char <= "\u061a" or "\u064b" <= char <= "\u065f"
                            or char == "\u0670" or "\u06d6" <= char <= "\u06ed"))
        if arabic_mark or char == "\u0640":
            if offsets:
                offsets[-1] = (offsets[-1][0], index + 1)
            continue
        if char.isspace():
            if chars and chars[-1] == " ":
                offsets[-1] = (offsets[-1][0], index + 1)
            else:
                chars.append(" ")
                offsets.append((index, index + 1))
            continue
        for folded in char.translate(_ALEF).casefold():
            chars.append(folded)
            offsets.append((index, index + 1))
    return "".join(chars), offsets


class DocumentStore:
    """Thread-safe host-local storage sharing a SQLite file with task tables.

    Document versions and spans are immutable. Withdrawal changes availability
    while preserving originals; adding a new version cannot reactivate an old
    version or its evidence. A positive span check establishes byte identity
    through UTF-8 text, not that the quoted proposition is true.
    """

    def __init__(self, db_path: str | Path, *, max_document_bytes=MAX_DOCUMENT_BYTES,
                 max_store_bytes=MAX_STORE_BYTES, max_documents=MAX_DOCUMENTS):
        for value in (max_document_bytes, max_store_bytes, max_documents):
            if type(value) is not int or value < 1:
                raise DocumentError("INVALID_STORAGE_LIMIT")
        self.max_document_bytes = max_document_bytes
        self.max_store_bytes = max_store_bytes
        self.max_documents = max_documents
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.db_path, timeout=15, isolation_level=None,
                                   check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.execute("PRAGMA busy_timeout=15000")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS agent_documents (
                reference TEXT PRIMARY KEY, source_id TEXT NOT NULL,
                version INTEGER NOT NULL CHECK(version > 0),
                sha256 TEXT NOT NULL, text TEXT NOT NULL,
                raw_bytes INTEGER NOT NULL, title TEXT NOT NULL,
                metadata_json TEXT NOT NULL, normalized_text TEXT NOT NULL,
                offsets_json TEXT NOT NULL, normalization TEXT NOT NULL,
                active INTEGER NOT NULL CHECK(active IN (0,1)),
                created_at TEXT NOT NULL, withdrawn_at TEXT,
                UNIQUE(source_id, version)
            );
            CREATE TABLE IF NOT EXISTS agent_document_evidence (
                evidence_id TEXT PRIMARY KEY,
                document_reference TEXT NOT NULL REFERENCES agent_documents(reference),
                start_offset INTEGER NOT NULL, end_offset INTEGER NOT NULL,
                quote TEXT NOT NULL, source_sha256 TEXT NOT NULL,
                active INTEGER NOT NULL CHECK(active IN (0,1)), created_at TEXT NOT NULL
            );
            CREATE TRIGGER IF NOT EXISTS agent_document_immutable
                BEFORE UPDATE OF reference, source_id, version, sha256, text,
                    raw_bytes, title, metadata_json, normalized_text, offsets_json,
                    normalization, created_at ON agent_documents
                BEGIN SELECT RAISE(ABORT, 'Immutable document version'); END;
            CREATE TRIGGER IF NOT EXISTS agent_document_evidence_immutable
                BEFORE UPDATE OF evidence_id, document_reference, start_offset,
                    end_offset, quote, source_sha256, created_at ON agent_document_evidence
                BEGIN SELECT RAISE(ABORT, 'Immutable source evidence'); END;
        """)

    def close(self):
        with self._lock:
            self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @contextmanager
    def _transaction(self):
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    @staticmethod
    def _public(row, *, include_text=True):
        if sha256(_utf8(row["text"])).hexdigest() != row["sha256"]:
            raise DocumentError("SOURCE_INTEGRITY_MISMATCH")
        result = {key: row[key] for key in ("reference", "source_id", "version", "sha256",
                                           "raw_bytes", "title", "created_at", "withdrawn_at")}
        result.update(metadata=json.loads(row["metadata_json"]), active=bool(row["active"]),
                      scope=SCOPE, authority="STORAGE_ONLY", normalization=row["normalization"])
        if include_text:
            result["text"] = row["text"]
        return result

    def add(self, text: str, source_id: str | None = None, title: str = "", metadata=None):
        raw = _utf8(text)
        if len(raw) > self.max_document_bytes:
            raise DocumentError("DOCUMENT_BYTE_LIMIT")
        source_id = _identifier(source_id if source_id is not None else "source-" + uuid4().hex,
                                "SOURCE_ID")
        if type(title) is not str or len(title) > 512:
            raise DocumentError("INVALID_TITLE")
        _utf8(title)
        metadata = {} if metadata is None else metadata
        if type(metadata) is not dict:
            raise DocumentError("METADATA_MUST_BE_OBJECT")
        try:
            metadata_json = canonical(metadata)
        except (ValueError, RecursionError) as exc:
            raise DocumentError("INVALID_METADATA") from exc
        if len(_utf8(metadata_json)) > 65536:
            raise DocumentError("METADATA_BYTE_LIMIT")
        digest = sha256(raw).hexdigest()
        projection, offsets = normalize_with_offsets(text)
        with self._transaction() as db:
            previous = db.execute("SELECT * FROM agent_documents WHERE source_id=? ORDER BY version DESC LIMIT 1",
                                  (source_id,)).fetchone()
            if (previous is not None and previous["active"] and previous["text"] == text
                    and previous["title"] == title and previous["metadata_json"] == metadata_json):
                return self._public(previous)
            count, used = db.execute("SELECT count(*), coalesce(sum(raw_bytes),0) FROM agent_documents").fetchone()
            if count >= self.max_documents or used + len(raw) > self.max_store_bytes:
                raise DocumentError("STORE_CAPACITY_LIMIT")
            version = 1 if previous is None else previous["version"] + 1
            reference = "document:" + urlquote(source_id, safe="-_.~") + "@v" + str(version)
            db.execute("INSERT INTO agent_documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (reference, source_id, version, digest, text, len(raw), title, metadata_json,
                        projection, canonical(offsets_as_lists(offsets)), NORMALIZATION, 1, _now(), None))
            return self._public(db.execute("SELECT * FROM agent_documents WHERE reference=?", (reference,)).fetchone())

    def add_file(self, path: str | Path, source_id: str | None = None, title: str | None = None):
        """Read a host-selected local UTF-8 text file without executing its content."""
        path = Path(path)
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise DocumentError("UNSUPPORTED_FILE_TYPE")
        with path.open("rb") as source:
            raw = source.read(self.max_document_bytes + 1)
        if len(raw) > self.max_document_bytes:
            raise DocumentError("DOCUMENT_BYTE_LIMIT")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DocumentError("FILE_NOT_UTF8") from exc
        return self.add(text, source_id=source_id, title=path.name if title is None else title,
                        metadata={"filename": path.name, "format": path.suffix.lower(),
                                  "acquisition": "HOST_SELECTED_LOCAL_FILE"})

    def get(self, reference: str):
        if type(reference) is not str:
            raise KeyError(reference)
        with self._lock:
            row = self._db.execute("SELECT * FROM agent_documents WHERE reference=?", (reference,)).fetchone()
            if row is None:
                raise KeyError(reference)
            return self._public(row)

    def references(self, active_only=True):
        if type(active_only) is not bool:
            raise DocumentError("INVALID_ACTIVE_FILTER")
        with self._lock:
            return [r[0] for r in self._db.execute(
                "SELECT reference FROM agent_documents" + (" WHERE active=1" if active_only else "")
                + " ORDER BY source_id, version")]

    def search(self, query: str, limit: int = 10, references=None):
        if type(limit) is not int or not 1 <= limit <= 100:
            raise DocumentError("INVALID_SEARCH_LIMIT")
        if len(_utf8(query)) > 4096:
            raise DocumentError("QUERY_BYTE_LIMIT")
        needle, _ = normalize_with_offsets(query)
        needle = needle.strip()
        if not needle:
            raise DocumentError("EMPTY_NORMALIZED_QUERY")
        if references is not None and (type(references) not in (tuple, list, set, frozenset)
                                       or any(type(r) is not str for r in references)):
            raise DocumentError("INVALID_SEARCH_REFERENCES")
        selected = None if references is None else set(references)
        found = []
        with self._lock:
            rows = self._db.execute("SELECT * FROM agent_documents WHERE active=1 ORDER BY source_id, version")
            for row in rows:
                if selected is not None and row["reference"] not in selected:
                    continue
                public = self._public(row, include_text=False)
                # Recompute rather than trusting a writable persisted search index.
                projected, offsets = normalize_with_offsets(row["text"])
                start_at = 0
                while len(found) < limit:
                    at = projected.find(needle, start_at)
                    if at == -1:
                        break
                    start, end = offsets[at][0], offsets[at + len(needle) - 1][1]
                    found.append({"reference": row["reference"], "source_id": row["source_id"],
                                  "version": row["version"], "sha256": public["sha256"],
                                  "start": start, "end": end, "quote": row["text"][start:end],
                                  "context": row["text"][max(0, start - 80):end + 80],
                                  "normalization": NORMALIZATION, "scope": SCOPE,
                                  "rank": "RETRIEVAL_MATCH_ONLY", "complete": False})
                    start_at = at + 1
                if len(found) >= limit:
                    break
        return found

    def verify_span(self, reference: str, start: int, end: int, quote: str):
        result = {"valid": False, "scope": SCOPE, "semantic_support": "NOT_ASSESSED"}
        if type(start) is not int or type(end) is not int or type(quote) is not str:
            return dict(result, reason="INVALID_SPAN_TYPES")
        try:
            document = self.get(reference)
        except KeyError:
            return dict(result, reason="SOURCE_MISSING")
        except DocumentError as exc:
            return dict(result, reason=exc.code)
        if not document["active"]:
            return dict(result, reason="SOURCE_WITHDRAWN")
        if not 0 <= start < end <= len(document["text"]):
            return dict(result, reason="SPAN_OUT_OF_BOUNDS")
        if document["text"][start:end] != quote:
            return dict(result, reason="QUOTE_MISMATCH")
        return dict(result, valid=True, reason="EXACT_SOURCE_SPAN", sha256=document["sha256"],
                    reference=reference, start=start, end=end)

    def register_evidence(self, reference: str, start: int, end: int, quote: str, evidence_id=None):
        evidence_id = _identifier(evidence_id if evidence_id is not None else "span-" + uuid4().hex,
                                  "EVIDENCE_ID")
        with self._transaction() as db:
            checked = self.verify_span(reference, start, end, quote)
            if not checked["valid"]:
                raise DocumentError(checked["reason"])
            old = db.execute("SELECT * FROM agent_document_evidence WHERE evidence_id=?", (evidence_id,)).fetchone()
            identity = (reference, start, end, quote, checked["sha256"])
            if old is not None:
                if tuple(old[k] for k in ("document_reference", "start_offset", "end_offset", "quote", "source_sha256")) != identity:
                    raise DocumentError("EVIDENCE_ID_CONFLICT")
            else:
                db.execute("INSERT INTO agent_document_evidence VALUES (?,?,?,?,?,?,?,?)",
                           (evidence_id, *identity, 1, _now()))
            return self.get_evidence(evidence_id)

    def get_evidence(self, evidence_id: str):
        if type(evidence_id) is not str:
            raise KeyError(evidence_id)
        with self._lock:
            row = self._db.execute("SELECT * FROM agent_document_evidence WHERE evidence_id=?", (evidence_id,)).fetchone()
            if row is None:
                raise KeyError(evidence_id)
            checked = self.verify_span(row["document_reference"], row["start_offset"], row["end_offset"], row["quote"])
            return {"evidence_id": evidence_id, "reference": row["document_reference"],
                    "start": row["start_offset"], "end": row["end_offset"], "quote": row["quote"],
                    "sha256": row["source_sha256"], "active": bool(row["active"] and checked["valid"]),
                    "verification": checked, "scope": SCOPE, "authority": "STORAGE_ONLY"}

    def evidence_references(self, reference=None, active_only=True):
        """List span IDs, optionally restricted to a single exact document."""
        if type(active_only) is not bool or (reference is not None and type(reference) is not str):
            raise DocumentError("INVALID_EVIDENCE_FILTER")
        with self._lock:
            rows = self._db.execute(
                "SELECT evidence_id FROM agent_document_evidence"
                + (" WHERE document_reference=?" if reference is not None else "")
                + " ORDER BY evidence_id", () if reference is None else (reference,)).fetchall()
            return [row[0] for row in rows
                    if not active_only or self.get_evidence(row[0])["active"]]

    def evidence_for(self, reference: str, active_only=True):
        return [self.get_evidence(evidence_id)
                for evidence_id in self.evidence_references(reference, active_only=active_only)]

    def withdraw(self, reference: str):
        with self._transaction() as db:
            row = db.execute("SELECT * FROM agent_documents WHERE reference=?", (reference,)).fetchone()
            if row is None:
                raise KeyError(reference)
            invalidated = [r[0] for r in db.execute("SELECT evidence_id FROM agent_document_evidence WHERE document_reference=? AND active=1",
                                                  (reference,))]
            if row["active"]:
                db.execute("UPDATE agent_documents SET active=0, withdrawn_at=? WHERE reference=?", (_now(), reference))
            db.execute("UPDATE agent_document_evidence SET active=0 WHERE document_reference=?", (reference,))
            return {"reference": reference, "status": "WITHDRAWN", "active": False,
                    "invalidated_evidence": invalidated, "scope": SCOPE,
                    "residuals": ["Dependent task results require host revalidation; withdrawal does not establish negation."]}

    def as_record(self, reference: str):
        """Export through the installed Record contract, with no truth promotion."""
        document = self.get(reference)
        if not document["active"]:
            raise DocumentError("SOURCE_WITHDRAWN")
        return Record.make(document["source_id"], document["version"], "information", "agent.document.v1",
                           {key: document[key] for key in ("reference", "text", "sha256", "title", "metadata")},
                           "HOST_SUPPLIED_SOURCE_BYTES", residuals=("External truth and semantic support are not assessed.",))


def offsets_as_lists(offsets):
    """Convert typed intervals to the existing canonical JSON record vocabulary."""
    return [[start, end] for start, end in offsets]
