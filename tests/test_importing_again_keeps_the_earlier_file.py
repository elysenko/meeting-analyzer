"""Bringing a file in again from Google Drive or Canvas never replaces the file people already have.

Run as a file: python3 tests/test_importing_again_keeps_the_earlier_file.py. The app's own SQL runs in an
in-memory SQLite database with the same rule that no two documents share a stored file. The other stand-ins
come from test_storage_off_is_said_plainly.py.
"""
import asyncio
import importlib
import re
import sqlite3
import sys
import types
import unittest
from contextlib import asynccontextmanager
from datetime import datetime

import test_storage_off_is_said_plainly as stand_ins

SCHEMA = """
CREATE TABLE documents (
    id INTEGER PRIMARY KEY, workspace_id INTEGER, user_id TEXT, folder_path TEXT DEFAULT '',
    filename TEXT NOT NULL, object_key TEXT NOT NULL UNIQUE, file_size BIGINT NOT NULL, mime_type TEXT NOT NULL,
    extracted_text TEXT, executive_summary TEXT, key_takeaways TEXT NOT NULL DEFAULT '[]', analyzed_at TIMESTAMPTZ,
    analysis_provider TEXT, analysis_model TEXT, tables_json TEXT NOT NULL DEFAULT '[]', preview_pdf_key TEXT,
    uploaded_at TIMESTAMPTZ NOT NULL DEFAULT '2026-11-02T09:00:00', canvas_file_id TEXT, canvas_modified_at TIMESTAMPTZ,
    is_earlier_version BOOLEAN NOT NULL DEFAULT FALSE, UNIQUE (workspace_id, canvas_file_id));
CREATE TABLE document_chunks (document_id INTEGER, content TEXT);
CREATE TABLE user_tokens (user_id INTEGER, canvas_access_token TEXT, canvas_instance_url TEXT);
CREATE TABLE workspaces (id INTEGER, canvas_course_id TEXT, canvas_instance_url TEXT, canvas_course_name TEXT,
                         canvas_last_synced_at TIMESTAMPTZ);
INSERT INTO user_tokens VALUES (5, 'token', NULL);
INSERT INTO workspaces VALUES (7, '42', NULL, 'Biology', NULL);
"""
FIRST, SECOND, THIRD = "2026-12-01T09:00:00", "2026-12-02T09:00:00", "2026-12-03T09:00:00"
sqlite3.register_converter("TIMESTAMPTZ", lambda stored: datetime.fromisoformat(stored.decode()))


class Database:
    """The app's database calls, answered by SQLite."""

    def __init__(self):
        self.sql = sqlite3.connect(":memory:", detect_types=sqlite3.PARSE_DECLTYPES, isolation_level=None)
        self.sql.row_factory = sqlite3.Row
        self.sql.create_function("NOW", 0, lambda: "2026-12-28T09:00:00")
        self.sql.executescript(SCHEMA)

    def run(self, query, args):
        args = [value.isoformat() if isinstance(value, datetime) else value for value in args]
        return self.sql.execute(re.sub(r"\$(\d+)", r"?\1", query), args).fetchall()

    @asynccontextmanager
    async def acquire(self):
        yield self

    @asynccontextmanager
    async def transaction(self):
        self.sql.execute("BEGIN")
        try:
            yield
        except BaseException:
            self.sql.execute("ROLLBACK")
            raise
        self.sql.execute("COMMIT")

    async def execute(self, query, *args):
        self.run(query, args)

    async def fetchrow(self, query, *args):
        return next(iter(self.run(query, args)), None)

    async def fetchval(self, query, *args):
        return next(iter(self.run(query, args)), [None])[0]


class Storage:
    """Keeps files, and refuses new ones whose name contains the refused word."""

    def __init__(self):
        self.files, self.refused = {}, None

    def create_client(self, *args, **kwargs):
        return self.open()

    @asynccontextmanager
    async def open(self):
        yield self

    async def put_object(self, Bucket, Key, Body, **kwargs):
        if self.refused and self.refused in Key:
            raise stand_ins.ClientError("InvalidAccessKeyId")
        self.files[Key] = Body

    async def get_object(self, Bucket, Key):
        if Key not in self.files:
            raise stand_ins.ClientError("NoSuchKey")

        async def read():
            return self.files[Key]
        return {"Body": types.SimpleNamespace(read=read)}


class Course:
    """A Canvas course whose files the test changes between two syncs."""

    def __init__(self):
        self.files, self.syllabus = {}, ""

    def __call__(self, *args):
        return self

    async def get_assignments(self, course_id):
        return []

    async def get_files(self, course_id):
        return [{"id": name, "display_name": name, "size": 1, "content-type": "application/pdf",
                 "modified_at": changed, "url": name} for name, (_, changed) in self.files.items()]

    async def download_file(self, url):
        return self.files[url][0]

    async def get_course(self, course_id):
        return {"syllabus_body": self.syllabus}


class Page:
    """Reads a page's text the way BeautifulSoup would for these tests."""

    def __init__(self, markup, parser):
        self.markup = markup

    def get_text(self, **kwargs):
        return re.sub("<[^>]+>", "", self.markup)


class ImportingAgain(stand_ins.StorageOff):
    def setUp(self):
        super().setUp()
        self.database, self.storage, self.course = Database(), Storage(), Course()
        if (stand_ins.ROOT / "services/canvas_documents.py").exists():
            sys.modules.pop("services.canvas_documents", None)
            module = importlib.import_module("services.canvas_documents")
            self.errors = types.SimpleNamespace(**{**vars(self.errors), **vars(module)})
        self.space = self.app(None, "_sync_workspace_canvas", "_save_canvas_file", "drive_import_files")
        self.space["app"].state.minio_client = self.storage
        sys.modules["aiobotocore.session"].get_session = lambda: self.storage
        self.space.update(
            CanvasClient=self.course, DEFAULT_CANVAS_INSTANCE="canvas", BeautifulSoup=Page, datetime=datetime,
            date_parser=types.SimpleNamespace(parse=datetime.fromisoformat),
            _extract_text_sync=lambda data, *a: "text of " + data.decode(), _replace_document_chunks=self.add_to_search,
        )

    async def add_to_search(self, document_id, workspace_id, text):
        self.database.run("DELETE FROM document_chunks WHERE document_id = $1", [document_id])
        self.database.run("INSERT INTO document_chunks VALUES ($1, $2)", [document_id, text])

    def sync(self):
        return asyncio.run(self.space["_sync_workspace_canvas"](7, 5))

    def documents(self):
        """Every document as (name, stored file, text, search entries), oldest record first."""
        rows = self.database.run("SELECT * FROM documents ORDER BY id", [])
        found = self.database.run("SELECT * FROM document_chunks", [])
        return [(row["filename"], self.storage.files.get(row["object_key"]), row["extracted_text"],
                 [entry["content"] for entry in found if entry["document_id"] == row["id"]]) for row in rows]

    def check_no_errors(self, result):
        self.assertIsNone(result["errors"])

    def test_a_changed_canvas_file_keeps_every_earlier_version(self):
        for content, changed in ((b"one", FIRST), (b"two", SECOND), (b"three", THIRD)):
            self.course.files["plan.pdf"] = (content, changed)
            self.check_no_errors(self.sync())
        self.assertEqual(self.documents(), [
            ("plan.pdf", b"three", "text of three", ["text of three"]),
            ("plan (earlier version from 2026-11-02).pdf", b"one", "text of one", ["text of one"]),
            ("plan (earlier version from 2026-12-28).pdf", b"two", "text of two", ["text of two"]),
        ])

    def test_the_summary_and_viewing_copy_stay_with_the_version_they_belong_to(self):
        self.course.files["plan.pdf"] = (b"one", FIRST)
        self.sync()
        self.database.run("UPDATE documents SET executive_summary = 'about one', preview_pdf_key = 'view-of-one'", [])
        self.course.files["plan.pdf"] = (b"two", SECOND)
        self.sync()
        rows = self.database.run("SELECT executive_summary, preview_pdf_key FROM documents ORDER BY id", [])
        self.assertEqual([tuple(row) for row in rows], [(None, None), ("about one", "view-of-one")])

    def test_an_unchanged_canvas_file_adds_nothing(self):
        self.course.files["plan.pdf"], self.course.syllabus = (b"one", FIRST), "<p>" + "Read chapter one. " * 5 + "</p>"
        self.check_no_errors(self.sync())
        before, files = self.documents(), dict(self.storage.files)
        self.course.files["plan.pdf"] = (b"one", SECOND)
        self.check_no_errors(self.sync())
        self.assertEqual((self.documents(), self.storage.files), (before, files))

    def test_a_changed_syllabus_keeps_the_earlier_one(self):
        first, second = ("<p>" + word * 5 + "</p>" for word in ("Read chapter one. ", "Read chapter two. "))
        for self.course.syllabus in (first, second):
            result = self.sync()
            self.check_no_errors(result)
            self.assertTrue(result["synced"]["syllabus"])
        self.assertEqual([(name, stored, entries) for name, stored, _, entries in self.documents()], [
            ("Biology - Syllabus.html", second.encode(), ["Read chapter two. " * 5]),
            ("Biology - Syllabus (earlier version from 2026-11-02).html", first.encode(), ["Read chapter one. " * 5]),
        ])

    def test_when_the_new_version_cannot_be_stored_the_document_stays_as_it_was(self):
        self.course.files["plan.pdf"] = (b"one", FIRST)
        self.sync()
        before = self.documents()
        self.course.files.update({"plan.pdf": (b"two", SECOND), "notes.pdf": (b"notes", SECOND)})
        self.storage.refused = "plan"
        with self.assertLogs("meeting-analyzer", "WARNING"):
            result = self.sync()
        self.assertEqual(self.documents(), [*before, ("notes.pdf", b"notes", "text of notes", ["text of notes"])])
        self.assertEqual(result["errors"], ["plan.pdf: " + stand_ins.STORAGE_OFF])
        self.assertEqual(result["synced"]["files"], 1)

    def test_a_file_missing_from_storage_does_not_stop_the_new_version(self):
        self.course.files["plan.pdf"] = (b"one", FIRST)
        self.sync()
        self.storage.files.clear()
        self.course.files["plan.pdf"] = (b"two", SECOND)
        with self.assertLogs("meeting-analyzer", "WARNING"):
            self.check_no_errors(self.sync())
        self.assertEqual([stored for _, stored, _, _ in self.documents()], [b"two", None])

    def test_importing_a_drive_file_again_adds_a_second_document(self):
        contents = iter([b"one", b"two"])

        class Drive:
            def __init__(self, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def get(self, url, params, **kwargs):
                details = {"name": "plan.pdf", "mimeType": "application/pdf"}
                return types.SimpleNamespace(is_success=True, status_code=200, json=lambda: details,
                                             content=next(contents) if params == {"alt": "media"} else b"")

        async def token(request):
            return "token"

        self.space.update(httpx=types.SimpleNamespace(AsyncClient=Drive), _get_google_token=token)
        for _ in range(2):
            result = asyncio.run(self.space["drive_import_files"](self.REQUEST, 7, {"file_ids": ["abc"]}))
            self.assertEqual(result["errors"], [])
        self.assertEqual(self.documents(), [("plan.pdf", b"one", "text of one", ["text of one"]),
                                            ("plan.pdf", b"two", "text of two", ["text of two"])])


def load_tests(loader, tests, pattern):
    """Only this file's own tests; the shared ones run from their own file."""
    names = [name for name in vars(ImportingAgain) if name.startswith("test_")]
    return unittest.TestSuite(ImportingAgain(name) for name in names)


if __name__ == "__main__":
    unittest.main()
