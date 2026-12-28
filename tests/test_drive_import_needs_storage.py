"""A Google Drive file that could not be saved is reported as failed, never listed as imported.

Run as a file: python3 tests/test_drive_import_needs_storage.py. The small stand-ins for storage,
web framework and database come from test_storage_off_is_said_plainly.py.
"""
import asyncio
import types
import unittest
from contextlib import asynccontextmanager

import test_storage_off_is_said_plainly as stand_ins

ROOT, STORAGE_OFF = stand_ins.ROOT, stand_ins.STORAGE_OFF


class Reply:
    is_success, status_code, content = True, 200, b"%PDF"

    def __init__(self, name):
        self.name = name

    def json(self):
        return {"name": self.name, "mimeType": "application/pdf"}


class Drive:
    """Google Drive with one PDF per file id, named after the id."""

    def __init__(self, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url, **kwargs):
        return Reply(url.rsplit("/", 1)[-1] + ".pdf")


class Storage:
    """Keeps files, but refuses any whose address contains the refused word."""

    def __init__(self, error, refused):
        self.error, self.refused, self.files = error, refused, {}

    def create_client(self, *args, **kwargs):
        return self.open()

    @asynccontextmanager
    async def open(self):
        yield self

    async def put_object(self, Bucket, Key, Body, **kwargs):
        if self.refused in Key:
            raise self.error
        self.files[Key] = Body


class DriveImport(stand_ins.StorageOff):
    def run_import(self, *file_ids, refused, error=None, **changes):
        error = error or stand_ins.ClientError("InvalidAccessKeyId")
        space = self.app(error, "drive_import_files")
        storage = Storage(error, refused)
        space["app"].state.minio_client = storage
        stand_ins.sys.modules["aiobotocore.session"].get_session = lambda: storage

        async def token(request):
            return "token"

        space.update(httpx=types.SimpleNamespace(AsyncClient=Drive), _get_google_token=token,
                     _replace_document_chunks=stand_ins.nothing, **changes)
        result = asyncio.run(space["drive_import_files"](self.REQUEST, 7, {"file_ids": list(file_ids)}))
        return result, storage

    def test_a_file_that_was_not_saved_is_a_failure_and_leaves_no_record(self):
        for error in (stand_ins.ClientError("InvalidAccessKeyId"), stand_ins.BotoCoreError("cannot connect")):
            with self.subTest(error=str(error)):
                with self.assertLogs("meeting-analyzer", "WARNING") as logs:
                    result, _ = self.run_import("plan", refused="plan", error=error)
                self.assertEqual(self.database.writes, [])
                self.assertEqual(result["imported"], [])
                self.assertEqual([(e["file_id"], e["name"], e["error"]) for e in result["errors"]],
                                 [("plan", "plan.pdf", STORAGE_OFF)])
                self.assertIn(str(error), "\n".join(logs.output))

    def test_missing_storage_settings_give_the_same_sentence(self):
        def not_set(message, **settings):
            raise stand_ins.HTTPException(503, message)
        result, _ = self.run_import("plan", refused="none", require_settings=not_set)
        self.assertEqual(self.database.writes, [])
        self.assertEqual([(e["name"], e["error"]) for e in result["errors"]], [("plan.pdf", STORAGE_OFF)])

    def test_the_other_files_are_still_imported(self):
        result, storage = self.run_import("first", "plan", "last", refused="plan")
        self.assertEqual([d["filename"] for d in result["imported"]], ["first.pdf", "last.pdf"])
        self.assertEqual([e["name"] for e in result["errors"]], ["plan.pdf"])
        self.assertEqual(len(self.database.writes), 2)
        self.assertEqual([key.split("/")[:3] + key.split("/")[4:] for key in storage.files],
                         [["drive-imports", "7", "first", "first.pdf"], ["drive-imports", "7", "last", "last.pdf"]])
        self.assertEqual(set(storage.files.values()), {b"%PDF"})

    def test_both_import_screens_give_the_reason(self):
        page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        self.assertEqual(page.count("/drive/import'"), 2)
        self.assertEqual(page.count("alert(driveImportMessage(result))"), 2)
        start = page.index("function driveImportMessage(result)")
        helper = page[start:page.index("\n}", start)]
        self.assertIn("' was not saved. '", helper)
        self.assertIn(".error", helper)
        self.assertIn("result.detail", helper)


def load_tests(loader, tests, pattern):
    """Only this file's own tests; the shared ones run from their own file."""
    names = [name for name in vars(DriveImport) if name.startswith("test_")]
    return unittest.TestSuite(DriveImport(name) for name in names)


if __name__ == "__main__":
    unittest.main()
