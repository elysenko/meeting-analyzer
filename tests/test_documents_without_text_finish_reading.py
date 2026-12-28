"""A document that turns out to have no text is finished, not "processing" for ever.

Run as a file: python3 tests/test_documents_without_text_finish_reading.py. Standard library only: the database,
the file store and Google Drive are the made-up ones of the two test files imported below.
"""
import asyncio
import sys
import types
import unittest
from unittest import mock

import test_linked_drive_folders_are_imported as linked
import test_original_files_stay_unchanged as stand_ins

NOTHING_READ = (None, "", "\x00")


class ReadingDatabase(stand_ins.FakeDatabase):
    """Also keeps the text."""

    async def fetch(self, query, *args):
        return await super().fetch(query, *args) if self.document["extracted_text"] is None else []

    async def execute(self, query, *args):
        if "SET extracted_text = $1" in query:
            self.document["extracted_text"] = args[0]
        return await super().execute(query, *args)


class DocumentsWithoutText(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(stand_ins.ROOT))
        self.addCleanup(sys.path.remove, str(stand_ins.ROOT))
        self.database, self.storage = ReadingDatabase(), stand_ins.FakeStorage()
        self.reads = 0

    def reader(self, text):
        def read(*args):
            self.reads += 1
            return text
        return read

    def app(self, text):
        state = types.SimpleNamespace(db_pool=self.database, minio_client=object())
        return stand_ins.load(
            "main_live.py", {"_extract_and_store", "_read_stored_documents", "_serialize_document_row"},
            app=types.SimpleNamespace(state=state), _get_minio_client=self.storage.open,
            _linearize_pdf_sync=lambda data: data, _extract_text_sync=self.reader(text), DamagedPdf=ValueError,
            _extract_tables_sync=lambda *a: [], _replace_document_chunks=stand_ins.nothing,
            _analyze_document_and_store=stand_ins.nothing, _supports_document_text_extraction=lambda *a: True,
            asyncpg=types.SimpleNamespace(Record=dict), datetime=linked.datetime, Any=object,
        )

    def is_pending(self):
        return self.app("")["_serialize_document_row"](self.database.document)["pending"]

    def test_the_list_shows_it_as_finished_and_the_next_start_leaves_it_alone(self):
        self.assertTrue(self.is_pending(), "a document that nobody read yet is still waiting")
        for text in NOTHING_READ:
            with self.subTest(text=text):
                self.setUp()
                app = self.app(text)
                asyncio.run(app["_read_stored_documents"]())
                self.assertEqual((self.reads, self.database.document["extracted_text"]), (1, ""))
                self.assertFalse(self.is_pending())
                asyncio.run(app["_read_stored_documents"]())
                self.assertEqual(self.reads, 1, "it was read again")

    def test_text_is_still_kept(self):
        asyncio.run(self.app("some\x00 text")["_read_stored_documents"]())
        self.assertEqual(self.database.document["extracted_text"], "some text")

    def test_the_shared_service_does_the_same(self):
        reader, storage = types.ModuleType("document_processing"), types.ModuleType("services.storage")
        reader._extract_text_sync = reader._extract_text_pptx_hybrid_sync = self.reader(None)
        reader._extract_tables_sync, storage.get_minio_client = lambda *a: [], self.storage.open
        with mock.patch.dict(sys.modules, {"document_processing": reader, "services.storage": storage}):
            space = stand_ins.load(
                "services/documents_svc.py", {"extract_and_store"}, linearize_pdf_sync=lambda data: data,
                DamagedPdf=ValueError, replace_document_chunks=stand_ins.nothing, analyze_document_and_store=stand_ins.nothing,
            )
            asyncio.run(space["extract_and_store"](
                self.database, object(), 1, 7, stand_ins.ORIGINAL, "application/pdf", "report.pdf"))
        self.assertEqual(self.database.document["extracted_text"], "")

    def test_a_file_from_drive_is_finished_too_and_gets_no_summary(self):
        for text in NOTHING_READ:
            with self.subTest(text=text):
                drive = linked.DriveFolders()
                self.addCleanup(drive.doCleanups)
                drive.setUp()
                summarize = mock.AsyncMock()
                drive.space.update(_extract_text_sync=self.reader(text), _analyze_document_and_store=summarize)
                asyncio.run(drive.link("first"))
                self.assertEqual(drive.sync()["added"], 4)
                kept = [row[0] for row in drive.database.db.execute("SELECT extracted_text FROM documents")]
                self.assertEqual(kept, [""] * 4)
                summarize.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
