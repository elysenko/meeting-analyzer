"""Reading a document's text must never change the file the user stored.

Standard library only: the functions run on their own against an in-memory
database and file store, so this needs neither the app's packages nor a network.
"""
import ast
import asyncio
import json
import logging
import os
import sys
import types
import unittest
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
BUCKET = "test-bucket"
ORIGINAL_KEY = "workspaces/7/documents/original.pdf"
ORIGINAL = b"%PDF the bytes the user uploaded"
REBUILT = b"%PDF rebuilt for fast viewing"


class FakeDatabase:
    """One stored PDF with no text on record."""

    def __init__(self, preview_key=None):
        self.document = {
            "id": 1, "workspace_id": 7, "object_key": ORIGINAL_KEY, "mime_type": "application/pdf",
            "filename": "report.pdf", "extracted_text": None, "preview_pdf_key": preview_key,
        }

    @asynccontextmanager
    async def acquire(self):
        yield self

    async def fetch(self, query, *args):
        wants_unread = "extracted_text IS NULL" in query and "object_key IS NOT NULL" in query
        return [dict(self.document)] if wants_unread else []

    async def fetchrow(self, query, *args):
        return dict(self.document)

    async def fetchval(self, query, *args):
        return self.document["preview_pdf_key"] if "SELECT preview_pdf_key" in query else 0

    async def execute(self, query, *args):
        if "preview_pdf_key" in query:
            self.document["preview_pdf_key"] = next(a for a in args if isinstance(a, str))
        return "UPDATE 1"


class FakeStorage:
    def __init__(self):
        self.files = {ORIGINAL_KEY: ORIGINAL}

    @asynccontextmanager
    async def open(self, *args):
        yield self

    async def get_object(self, Bucket, Key):
        body = types.SimpleNamespace(read=mock.AsyncMock(return_value=self.files[Key]))
        return {"Body": body}

    async def put_object(self, Bucket, Key, Body, **kwargs):
        self.files[Key] = Body

    async def delete_object(self, Bucket, Key):
        self.files.pop(Key, None)


async def nothing(*args, **kwargs):
    return None


def load(filename, names, **values):
    """Run only the named functions of a file, with these stand-ins around them."""
    try:
        from services.pdf_fast_view import store_fast_view_copy
        values["store_fast_view_copy"] = store_fast_view_copy
    except ImportError:
        pass
    tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    for node in tree.body:
        node.decorator_list = []
    space = {
        "asyncio": asyncio, "json": json, "os": os, "uuid": uuid, "MINIO_BUCKET": BUCKET,
        "logger": logging.getLogger("test"), "_OFFICE_EXTS": set(), "_OFFICE_MIMES": set(), **values,
    }
    exec(compile(tree, filename, "exec"), space)
    return space


class OriginalFiles(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(ROOT))
        self.addCleanup(sys.path.remove, str(ROOT))
        self.database, self.storage = FakeDatabase(), FakeStorage()

    def app(self):
        state = types.SimpleNamespace(db_pool=self.database, minio_client=object())
        return load(
            "main_live.py", {"_backfill_document_processing", "_finish_documents_with_text", "_read_stored_documents",
                             "_extract_and_store", "delete_document"},
            app=types.SimpleNamespace(state=state), _get_minio_client=self.storage.open,
            _linearize_pdf_sync=lambda data: REBUILT, _extract_text_sync=lambda *a: None,
            _extract_tables_sync=lambda *a: [], _replace_document_chunks=nothing,
            _analyze_document_and_store=nothing, _ensure_user_workspace=nothing, Request=object,
            one_process_at_a_time=self.storage.open,  # there is only one process here
        )

    def start_up(self):
        asyncio.run(self.app()["_backfill_document_processing"](nothing()))

    def check_copy_is_separate(self):
        self.assertEqual(self.storage.files[ORIGINAL_KEY], ORIGINAL)
        copy_key = self.database.document["preview_pdf_key"]
        self.assertTrue(copy_key, "the viewer should be pointed at the rebuilt copy")
        self.assertNotEqual(copy_key, ORIGINAL_KEY)
        self.assertEqual(self.storage.files[copy_key], REBUILT)

    def test_start_up_leaves_the_original_byte_for_byte_the_same(self):
        self.start_up()
        self.check_copy_is_separate()

    def test_a_second_start_up_adds_no_more_files(self):
        self.start_up()
        after_first = dict(self.storage.files)
        self.start_up()
        self.assertEqual(self.storage.files, after_first)
        self.assertEqual(self.storage.files[ORIGINAL_KEY], ORIGINAL)

    def test_an_existing_preview_is_left_alone(self):
        self.database = FakeDatabase(preview_key="previews/old.pdf")
        self.storage.files["previews/old.pdf"] = b"old preview"
        self.start_up()
        self.assertEqual(self.storage.files, {ORIGINAL_KEY: ORIGINAL, "previews/old.pdf": b"old preview"})

    def test_a_new_upload_keeps_its_original(self):
        run = self.app()["_extract_and_store"]
        asyncio.run(run(1, 7, ORIGINAL, "application/pdf", "report.pdf"))
        self.check_copy_is_separate()

    def test_deleting_the_document_removes_both_files(self):
        self.start_up()
        self.check_copy_is_separate()
        asyncio.run(self.app()["delete_document"](None, 7, 1))
        self.assertEqual(self.storage.files, {})

    def test_the_shared_service_keeps_the_original(self):
        reader = types.ModuleType("document_processing")
        reader._extract_text_sync = reader._extract_text_pptx_hybrid_sync = lambda *a: None
        reader._extract_tables_sync = lambda *a: []
        storage = types.ModuleType("services.storage")
        storage.get_minio_client = self.storage.open
        with mock.patch.dict(sys.modules, {"document_processing": reader, "services.storage": storage}):
            space = load(
                "services/documents_svc.py", {"extract_and_store"}, linearize_pdf_sync=lambda data: REBUILT,
                replace_document_chunks=nothing, analyze_document_and_store=nothing,
            )
            asyncio.run(space["extract_and_store"](
                self.database, object(), 1, 7, ORIGINAL, "application/pdf", "report.pdf"))
        self.check_copy_is_separate()


if __name__ == "__main__":
    unittest.main()
