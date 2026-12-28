"""When storage refuses the app, people get a plain sentence and nothing is lost silently.

Standard library only: storage, web framework and database are small stand-ins.
"""
import ast
import asyncio
import importlib
import logging
import mimetypes
import sys
import types
import unittest
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
STORAGE_OFF = "Document storage is off for now."
FILE_MISSING = "This file is missing from storage."


class HTTPException(Exception):
    def __init__(self, status_code, detail=None, headers=None):
        super().__init__(f"{status_code}: {detail}")
        self.status_code, self.detail = status_code, detail


class BotoCoreError(Exception):
    pass


class ClientError(Exception):
    def __init__(self, code):
        super().__init__(f"An error occurred ({code}) when calling storage")
        self.response = {"Error": {"Code": code}}


class Response:
    def __init__(self, content=None, status_code=200, headers=None, media_type=None, **kwargs):
        self.content, self.status_code, self.media_type = content, status_code, media_type


class JSONResponse(Response):
    pass


class PlainTextResponse(Response):
    pass


class Config:
    """Keeps the connection limits the app asks for."""

    def __init__(self, **limits):
        self.limits = limits


def stand_ins():
    def module(name, **values):
        made = types.ModuleType(name)
        vars(made).update(values)
        return made
    exceptions = module("botocore.exceptions", BotoCoreError=BotoCoreError, ClientError=ClientError)
    responses = module("starlette.responses", JSONResponse=JSONResponse, PlainTextResponse=PlainTextResponse,
                       Response=Response)
    config = module("botocore.config", Config=Config)
    return {
        "botocore": module("botocore", exceptions=exceptions, config=config),
        "botocore.exceptions": exceptions, "botocore.config": config,
        "starlette": module("starlette", responses=responses), "starlette.responses": responses,
        "fastapi": module("fastapi", HTTPException=HTTPException, Request=object),
        "fastapi.responses": responses,
    }


class Database:
    def __init__(self):
        self.writes = []

    @asynccontextmanager
    async def acquire(self):
        yield self

    async def fetchrow(self, query, *args):
        if "INSERT" in query:
            self.writes.append(query)
        return {"id": 1, "filename": "a.pdf", "object_key": "a", "mime_type": "application/pdf",
                "preview_pdf_key": "p", "drive_file_id": None}

    async def execute(self, query, *args):
        self.writes.append(query)


class RefusingStorage:
    """Opens normally, then fails on every request, as a server that rejects the login does."""

    def __init__(self, error):
        self.error = error

    def create_client(self, *args, **kwargs):
        return self.open()

    @asynccontextmanager
    async def open(self):
        yield self

    async def refuse(self, **kwargs):
        raise self.error

    head_object = get_object = put_object = refuse


class Upload:
    filename, content_type = "a.pdf", "application/pdf"

    async def read(self):
        return b"%PDF"


async def nothing(*args, **kwargs):
    return None


class StorageOff(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(ROOT))
        self.addCleanup(sys.path.remove, str(ROOT))
        patch = mock.patch.dict(sys.modules, stand_ins())
        patch.start()
        self.addCleanup(patch.stop)
        sys.modules.pop("core.storage_errors", None)
        try:
            self.errors = importlib.import_module("core.storage_errors")
        except ModuleNotFoundError:
            self.fail("core/storage_errors.py does not exist yet")
        self.database = Database()

    def app(self, error, *names):
        """Run the named functions of main_live.py against storage that fails with this error."""
        storage = RefusingStorage(error)
        tree = ast.parse((ROOT / "main_live.py").read_text(encoding="utf-8"))
        wanted = {"_get_minio_client", *names}
        tree.body = [node for node in tree.body if getattr(node, "name", None) in wanted]
        for node in tree.body:
            node.decorator_list = []
        session = types.ModuleType("aiobotocore.session")
        session.get_session = lambda: storage
        sys.modules.update({"aiobotocore": types.ModuleType("aiobotocore"), "aiobotocore.session": session})
        state = types.SimpleNamespace(db_pool=self.database, minio_client=storage)
        space = {
            **{k: v for k, v in vars(self.errors).items() if not k.startswith("__")},
            "app": types.SimpleNamespace(state=state), "asyncio": asyncio, "uuid": uuid, "mimetypes": mimetypes,
            "logger": logging.getLogger("meeting-analyzer"), "HTTPException": HTTPException, "Request": object,
            "UploadFile": object, "BackgroundTasks": object, "File": lambda *a: None, "StreamingResponse": Response,
            "Query": lambda **k: None,
            "require_settings": lambda *a, **k: None, "_ensure_user_workspace": nothing,
            "_detect_mime": lambda name: "application/pdf", "_content_disposition": lambda *a: "",
            "_extract_text_sync": lambda *a: None, "_extract_and_store": nothing,
            "_serialize_document_row": dict,
            "MINIO_ENDPOINT": "unused", "MINIO_BUCKET": "unused", "MINIO_ACCESS_KEY": "name", "MINIO_SECRET_KEY": "test",
        }
        exec(compile(tree, "main_live.py", "exec"), space)
        return space

    def refused(self, call):
        with self.assertLogs("meeting-analyzer", "WARNING") as logs, self.assertRaises(HTTPException) as caught:
            asyncio.run(call)
        return caught.exception, "\n".join(logs.output)

    REQUEST = types.SimpleNamespace(state=types.SimpleNamespace(user_id=5), headers={})

    def calls(self, error):
        space = self.app(error, "upload_document", "library_upload_document", "download_document",
                         "document_raw", "document_preview_pdf")
        tasks = types.SimpleNamespace(add_task=lambda *a: None)
        yield "upload", lambda: space["upload_document"](self.REQUEST, 7, tasks, Upload())
        yield "library upload", lambda: space["library_upload_document"](self.REQUEST, Upload())
        yield "download", lambda: space["download_document"](self.REQUEST, 7, 1)
        yield "open", lambda: space["document_raw"](1, self.REQUEST)
        yield "preview", lambda: space["document_preview_pdf"](1, self.REQUEST)

    def test_every_document_action_says_storage_is_off(self):
        for error in (ClientError("InvalidAccessKeyId"), ClientError("AccessDenied"), BotoCoreError("cannot connect")):
            for name, call in self.calls(error):
                with self.subTest(action=name, error=str(error)):
                    problem, log = self.refused(call())
                    self.assertEqual((problem.status_code, problem.detail), (503, STORAGE_OFF))
                    self.assertEqual(str(problem), STORAGE_OFF)
                    self.assertIn(str(error), log)

    def test_a_refused_upload_leaves_no_record_behind(self):
        for name, call in self.calls(ClientError("InvalidAccessKeyId")):
            if "upload" in name:
                with self.subTest(action=name):
                    self.refused(call())
                    self.assertEqual(self.database.writes, [])

    def test_one_missing_file_is_not_reported_as_storage_off(self):
        for code in ("NoSuchKey", "404"):
            for name, call in self.calls(ClientError(code)):
                if "upload" not in name:
                    with self.subTest(action=name, code=code):
                        problem, _ = self.refused(call())
                        self.assertEqual((problem.status_code, problem.detail), (404, FILE_MISSING))

    def test_other_errors_are_not_hidden(self):
        async def run():
            async with self.errors.plain_storage_errors(RefusingStorage(None).open()):
                raise ValueError("a mistake in our own code")
        with self.assertRaises(ValueError):
            asyncio.run(run())

    def test_a_browser_window_gets_the_sentence_and_the_page_gets_json(self):
        problem = self.errors.StorageProblem(status_code=503, detail=STORAGE_OFF)
        def answer(accept):
            request = types.SimpleNamespace(headers={"accept": accept})
            return asyncio.run(self.errors.show_storage_problem(request, problem))
        window, page = answer("text/html,application/xhtml+xml"), answer("*/*")
        self.assertIsInstance(window, PlainTextResponse)
        self.assertEqual((window.status_code, window.content), (503, STORAGE_OFF))
        self.assertIsInstance(page, JSONResponse)
        self.assertEqual((page.status_code, page.content), (503, {"detail": STORAGE_OFF}))
        self.assertIn("app.add_exception_handler(StorageProblem, show_storage_problem)",
                      (ROOT / "main_live.py").read_text(encoding="utf-8"))

    def test_the_library_page_shows_a_refused_upload(self):
        page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        start = page.index("getElementById('libraryFileInput').addEventListener('change'")
        handler = page[start:page.index("async function loadLibrary", start)]
        self.assertRegex(handler, r"!\w+\.ok")
        self.assertIn(".detail", handler)
        self.assertIn("libraryUploadNotice", handler)
        self.assertIn(".textContent", handler)
        self.assertNotIn("innerHTML", handler)
        self.assertIn('id="libraryUploadNotice"', page)


if __name__ == "__main__":
    unittest.main()
