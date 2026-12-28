"""Recordings and documents left unfinished by a restart are picked up when storage answers, not marked failed.

Run as a file: python3 tests/test_background_jobs_wait_for_storage.py. The app's real start-up code runs here.
The database, storage and other stand-ins come from the two test files imported below.
"""
import asyncio
import importlib
import os
import tempfile
import types
import unittest
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import test_importing_again_keeps_the_earlier_file as imports
import test_storage_off_is_said_plainly as stand_ins

TABLES = """
ALTER TABLE documents ADD COLUMN drive_file_id TEXT;
CREATE TABLE upload_jobs (id INTEGER PRIMARY KEY, workspace_id INTEGER, user_id TEXT, filename TEXT, minio_key TEXT,
                          status TEXT, error TEXT, meeting_id INTEGER, created_at TEXT DEFAULT '', updated_at TEXT);
"""
RECORDING = ("INSERT INTO upload_jobs (workspace_id, filename, minio_key, status, updated_at) "
             "VALUES (7, 'talk.mp3', 'recording', $1, '2026-12-28T08:00:00')")
CATCH_UP = ("_backfill_document_processing", "_finish_documents_with_text", "_read_stored_documents")


def upload_jobs(sleep):
    """The app's own services/upload_jobs.py, sleeping the way the test wants."""
    if not (stand_ins.ROOT / "services/upload_jobs.py").exists():
        return {}
    stand_ins.sys.modules.pop("services.upload_jobs", None)
    module = importlib.import_module("services.upload_jobs")
    module.asyncio = types.SimpleNamespace(**{**vars(asyncio), "sleep": sleep})
    return {name: getattr(module, name) for name in ("holding", "one_process_at_a_time", "pick_up_abandoned")}


class Database(imports.Database):
    """Also holds the recordings waiting to be processed."""

    def __init__(self):
        super().__init__()
        self.sql.executescript(TABLES)
        self.sql.create_function("THREE_MINUTES_AGO", 0, lambda: "2026-12-28T08:57:00")
        self.places = {}

    def run(self, query, args):
        query = query.replace("NOW() - INTERVAL '3 minutes'", "THREE_MINUTES_AGO()")
        return super().run(query.replace("FOR UPDATE SKIP LOCKED", ""), args)

    async def execute(self, query, *args):
        if "advisory" in query:
            place = self.places.setdefault(args, asyncio.Lock())
            return place.release() if "unlock" in query else await place.acquire()
        self.run(query, args)
        return "UPDATE 0"

    async def fetch(self, query, *args):
        return self.run(query, args)


class Storage(imports.Storage):
    """Storage that can stop answering and come back."""

    def __init__(self):
        super().__init__()
        self.answers, self.refused_downloads = True, 0

    async def head_bucket(self, Bucket):
        self.check()

    async def get_object(self, Bucket, Key):
        self.refused_downloads += not self.answers
        self.check()
        return await super().get_object(Bucket, Key)

    def check(self):
        if not self.answers:
            raise stand_ins.BotoCoreError("Connect timeout")


async def no_wait(seconds):
    await asyncio.sleep(0)


class WaitingForStorage(stand_ins.StorageOff):
    def setUp(self):
        super().setUp()
        self.database, self.storage, self.read_documents, self.saved = Database(), Storage(), [], []
        self.storage.files.update(recording=b"sound", notes=b"words")
        self.space = self.process(no_wait)

    def process(self, sleep):
        """The app's code as one process of the site runs it, sleeping the way the test wants."""
        space = self.app(None, "lifespan", "_init_minio", "_connect_storage", "_upload_job_worker", "analyze_async",
                         *CATCH_UP)
        session = stand_ins.sys.modules["aiobotocore.session"]
        session.get_session = lambda: self.storage
        stand_ins.sys.modules["aiobotocore"].session = session
        calendar = types.ModuleType("routers.calendar_sync")
        calendar.background_ical_sync = stand_ins.nothing
        stand_ins.sys.modules.update({"routers": types.ModuleType("routers"), "routers.calendar_sync": calendar})
        space.update(
            asyncio=types.SimpleNamespace(**{**vars(asyncio), "sleep": sleep}), os=os, tempfile=tempfile,
            asynccontextmanager=asynccontextmanager, datetime=datetime, timezone=timezone,
            missing_message=lambda **k: "", init_db=stand_ins.nothing, create_llm_runner_service=lambda url: None,
            _check_service_dns=stand_ins.nothing, _backfill_meeting_chunks=stand_ins.nothing,
            LLM_RUNNER_URL="", KEYCLOAK_URL="", KEYCLOAK_REALM="", PIPER_MODEL_PATH="/none",
            extract_audio=stand_ins.nothing, transcribe=self.transcribe, analyze_with_llm=self.analyze,
            save_meeting=self.save_meeting, _extract_and_store=self.read_document, **upload_jobs(sleep),
        )
        space["lifespan"] = asynccontextmanager(space["lifespan"])
        return space

    async def transcribe(self, path):
        return "Hello"

    async def analyze(self, transcript, workspace_id):
        return {}, None

    async def save_meeting(self, filename, *args, **kwargs):
        self.saved.append(filename)
        return 11

    async def read_document(self, *args):
        self.read_documents.append(args)

    def jobs(self):
        return [tuple(row) for row in self.database.run("SELECT status, error, meeting_id FROM upload_jobs", [])]

    async def until(self, done, what):
        """Let the background work run until this is true."""
        for _ in range(2000):
            if done():
                return
            await asyncio.sleep(0.001)
        self.fail(f"{what}; recordings: {self.jobs()}, documents: {self.read_documents}")

    def run_app(self, use_app):
        """Start the app, use it, then stop everything it left running."""
        async def run():
            self.database.close = stand_ins.nothing
            async with self.space["lifespan"](self.space["app"]):
                await use_app()
                for task in asyncio.all_tasks() - {asyncio.current_task()}:
                    task.cancel()
        with self.assertLogs("meeting-analyzer", "INFO"):
            asyncio.run(run())

    def test_an_interrupted_recording_finishes_once_storage_is_back(self):
        self.database.run(RECORDING, ["transcribing"])
        self.storage.answers = False

        async def use_app():
            await asyncio.sleep(0.05)
            self.space["_get_minio_client"]()  # someone opens a document while storage is silent
            await asyncio.sleep(0.05)
            self.assertEqual(self.jobs(), [("queued", None, None)])
            self.assertEqual(self.storage.refused_downloads, 0, "the recording was started before storage answered")
            self.storage.answers = True
            await self.until(lambda: self.jobs() == [("done", None, 11)], "the recording never finished")
        self.run_app(use_app)
        self.assertEqual(self.saved, ["talk.mp3"])

    def test_a_recording_waits_when_storage_stops_answering_later(self):
        async def use_app():
            await asyncio.sleep(0.05)
            self.storage.answers = False
            self.database.run(RECORDING, ["queued"])
            await asyncio.sleep(0.05)
            self.assertNotIn("failed", str(self.jobs()))
            self.storage.answers = True
            await self.until(lambda: self.jobs() == [("done", None, 11)], "the recording never finished")
        self.run_app(use_app)
        self.assertEqual(self.saved, ["talk.mp3"])

    def test_a_recording_missing_from_storage_is_marked_failed(self):
        self.storage.files.clear()
        self.database.run(RECORDING, ["queued"])

        async def use_app():
            failed = ("failed", "Download failed: " + stand_ins.FILE_MISSING, None)
            await self.until(lambda: self.jobs() == [failed], "the missing recording was not marked failed")
        self.run_app(use_app)

    def test_a_document_not_read_yet_is_read_once_storage_is_back(self):
        self.database.run("INSERT INTO documents (id, workspace_id, filename, object_key, file_size, mime_type) "
                          "VALUES (3, 7, 'notes.txt', 'notes', 5, 'text/plain')", [])
        self.storage.answers = False

        async def use_app():
            await asyncio.sleep(0.05)
            self.assertEqual(self.storage.refused_downloads, 0, "the document was tried before storage answered")
            self.storage.answers = True
            await self.until(lambda: self.read_documents, "the document was never read")
        self.run_app(use_app)
        self.assertEqual(self.read_documents, [(3, 7, b"words", "text/plain", "notes.txt")])


def load_tests(loader, tests, pattern):
    """Only this file's own tests; the shared ones run from their own files."""
    names = [name for name in vars(WaitingForStorage) if name.startswith("test_")]
    return unittest.TestSuite(WaitingForStorage(name) for name in names)


if __name__ == "__main__":
    unittest.main()
