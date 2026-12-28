"""Files in every linked Drive folder reach the workspace, and a failed listing never costs a document.

Run as a file: python3 tests/test_linked_drive_folders_are_imported.py. Standard library only: the Drive
code of main_live.py runs against sqlite (columns taken from db_schema.py) and a small stand-in for Google.
"""
import ast
import asyncio
import json
import logging
import re
import sqlite3
import types
import unittest
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
FOLDER = "application/vnd.google-apps.folder"
OLD, NEW = "2026-01-01T00:00:00Z", "2026-02-01T00:00:00Z"
REQUEST = types.SimpleNamespace(state=types.SimpleNamespace(user_id="ann"))
WORKSPACE = 1


class HTTPException(Exception):
    def __init__(self, status_code, detail=None):
        super().__init__(f"{status_code}: {detail}")
        self.status_code, self.detail = status_code, detail


class Database:
    """sqlite behind the few asyncpg calls used here. Like asyncpg, it gives jsonb columns back as text."""

    def __init__(self):
        self.db = sqlite3.connect(":memory:", isolation_level=None)
        self.db.row_factory = sqlite3.Row
        schema = (ROOT / "db_schema.py").read_text(encoding="utf-8")
        self.db.execute("CREATE TABLE workspaces (id INTEGER PRIMARY KEY)")
        for statement in re.findall(r'"(ALTER TABLE workspaces ADD COLUMN IF NOT EXISTS drive_[^"]*)"', schema):
            self.db.execute(statement.replace("IF NOT EXISTS ", "").replace("::jsonb", ""))
        documents = ("CREATE TABLE documents (id INTEGER PRIMARY KEY, object_key NOT NULL, workspace_id, filename, file_size, "
                     "mime_type, drive_file_id, drive_modified_time TIMESTAMP, user_id, folder_path, uploaded_at, "
                     "extracted_text, executive_summary)")
        if "documents ALTER COLUMN object_key DROP NOT NULL" in schema:
            documents = documents.replace(" NOT NULL", "")
        self.db.execute(documents)
        self.db.execute("CREATE UNIQUE INDEX one ON documents (workspace_id, drive_file_id) WHERE drive_file_id IS NOT NULL")
        self.db.execute("INSERT INTO workspaces (id) VALUES (?)", (WORKSPACE,))

    @asynccontextmanager
    async def acquire(self):
        yield self

    @asynccontextmanager
    async def transaction(self):
        yield self

    def run(self, query, args):
        query = re.sub(r"\$(\d+)", r"?\1", query).replace("::jsonb", "").replace(" FOR UPDATE", "")
        args = [a.isoformat() if isinstance(a, datetime) else a for a in args]
        return self.db.execute(query.replace("NOW()", "'2026-03-01T00:00:00'"), args)

    async def fetch(self, query, *args):
        return [self.typed(row) for row in self.run(query, args).fetchall()]

    async def fetchrow(self, query, *args):
        row = self.run(query, args).fetchone()
        return self.typed(row) if row else None

    async def execute(self, query, *args):
        self.run(query, args)

    @staticmethod
    def typed(row):
        return {name: datetime.fromisoformat(row[name]) if row[name] and name in
                ("drive_modified_time", "drive_last_synced_at") else row[name] for name in row.keys()}

    def files(self):
        return {row[0] for row in self.db.execute("SELECT drive_file_id FROM documents")}

    def linked(self):
        return [f["id"] for f in json.loads(self.db.execute("SELECT drive_folders FROM workspaces").fetchone()[0])]


class Reply:
    def __init__(self, data, ok=True):
        self.data, self.is_success, self.status_code = data, ok, 200 if ok else 500
        self.text, self.content = "refused", b"text"

    def json(self):
        return self.data


class Google:
    """Drive folders as {folder: {file: kind}}, two files to a page, and the list of changes since the start."""

    def __init__(self):
        self.folders, self.changes, self.listed, self.broken, self.during = {}, [], [], set(), None

    def client(self, **kwargs):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def change(self, folder, name, removed=False):
        self.folders.setdefault(folder, {}).pop(name, None)
        if not removed:
            self.folders[folder][name] = "text/plain"
        self.changes.append({"fileId": name, "removed": removed,
                             "file": {} if removed else {**self.entry(name, "text/plain"), "parents": [folder]}})

    @staticmethod
    def entry(name, kind):
        return {"id": name, "name": name, "mimeType": kind, "modifiedTime": OLD}

    async def get(self, url, headers=None, params=None):
        params = params or {}
        if url.endswith("/changes/startPageToken"):
            return Reply({"startPageToken": f"c{len(self.changes)}"})
        if url.endswith("/changes"):
            return Reply({"changes": self.changes[int(params["pageToken"][1:]):],
                          "newStartPageToken": f"c{len(self.changes)}"})
        if url.endswith("/files"):
            return await self.list(re.match(r"'(\w+)'", params["q"]).group(1), int(params.get("pageToken") or 0))
        return Reply({})

    async def list(self, folder, start):
        self.listed.append(folder)
        entries = [self.entry(*item) for item in self.folders.get(folder, {}).items()]
        if self.during:
            during, self.during = self.during, None
            await during()
        if (folder, start) in self.broken:
            return Reply({}, ok=False)
        more = {"nextPageToken": str(start + 2)} if len(entries) > start + 2 else {}
        return Reply({"files": entries[start:start + 2], **more})


async def nothing(*args, **kwargs):
    return None


class DriveFolders(unittest.TestCase):
    def setUp(self):
        logging.getLogger("meeting-analyzer").setLevel(logging.CRITICAL)
        self.database, self.google = Database(), Google()
        self.google.folders = {"first": {"a": "text/plain", "b": "text/plain", "c": "text/plain", "inner": FOLDER},
                               "inner": {"deep": "text/plain"}, "second": {"d": "text/plain"}}
        tree = ast.parse((ROOT / "main_live.py").read_text(encoding="utf-8"))
        tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and ("drive" in n.name or n.name == "_json_list")]
        for node in tree.body:
            node.decorator_list = []

        async def token(request):
            return "token"
        self.space = {
            "app": types.SimpleNamespace(state=types.SimpleNamespace(db_pool=self.database)), "Any": Any,
            "Request": object, "HTTPException": HTTPException, "json": json, "asyncio": asyncio, "datetime": datetime,
            "logger": logging.getLogger("meeting-analyzer"), "httpx": types.SimpleNamespace(AsyncClient=self.google.client),
            "_extract_text_sync": lambda *a: "text", "_replace_document_chunks": nothing,
            "_analyze_document_and_store": nothing, "_ensure_user_workspace": nothing}
        exec(compile(tree, "main_live.py", "exec"), self.space)
        self.space["_get_google_token"] = token

    async def link(self, folder):
        return await self.space["workspace_drive_link"](REQUEST, WORKSPACE, {"folder_id": folder, "folder_name": folder})

    def call(self, name, *args):
        return asyncio.run(self.space[name](REQUEST, WORKSPACE, *args))

    def sync(self):
        return self.call("workspace_drive_sync")

    def test_a_linked_folder_is_shown_and_all_its_files_are_imported(self):
        asyncio.run(self.link("first"))
        status = self.call("workspace_drive_status")
        self.assertEqual((status["linked"], status["folder_name"]), (True, "first"))
        self.assertEqual(self.sync()["added"], 4)
        self.assertEqual(self.database.files(), {"a", "b", "c", "deep"})
        self.assertIsNotNone(self.call("workspace_drive_status")["last_synced_at"])

    def test_files_already_in_a_second_folder_are_imported_once(self):
        asyncio.run(self.link("first"))
        self.sync()
        asyncio.run(self.link("second"))
        self.assertEqual(self.sync()["added"], 1)
        self.assertEqual(self.database.files(), {"a", "b", "c", "deep", "d"})
        self.google.listed.clear()
        self.assertEqual(self.sync()["added"], 0)
        self.assertEqual(self.google.listed, [], "a folder already imported is not listed again")

    def test_a_failed_listing_removes_nothing_and_the_next_sync_catches_up(self):
        asyncio.run(self.link("first"))
        self.sync()
        for state in ("first sync", "later sync"):
            with self.subTest(state):
                if state == "first sync":
                    self.database.db.execute("UPDATE workspaces SET drive_changes_token = NULL")
                self.google.broken = {("first", 2), ("second", 0)}
                asyncio.run(self.link("second"))
                with self.assertRaises(HTTPException) as caught:
                    self.sync()
                self.assertEqual(caught.exception.status_code, 502)
                self.assertIn("Google Drive", caught.exception.detail)
                self.assertEqual(self.database.files(), {"a", "b", "c", "deep"})
                self.database.db.execute("UPDATE workspaces SET drive_changes_token = 'c0'")
        self.google.broken = set()
        self.sync()
        self.assertEqual(self.database.files(), {"a", "b", "c", "deep", "d"})

    def test_documents_of_an_unlinked_folder_are_kept(self):
        for body in ({"folder_id": "first"}, None):
            with self.subTest(body):
                asyncio.run(self.link("first"))
                self.sync()
                self.call("workspace_drive_unlink", body)
                self.assertEqual(self.database.linked(), [])
                self.database.db.execute("UPDATE workspaces SET drive_changes_token = NULL")
                asyncio.run(self.link("second"))
                self.sync()
                self.assertEqual(self.database.files(), {"a", "b", "c", "deep", "d"})
                self.call("workspace_drive_unlink", None)

    def test_a_folder_linked_in_the_old_way_stays_linked(self):
        self.database.db.execute("UPDATE workspaces SET drive_folder_id = 'first', drive_folder_name = 'first'")
        asyncio.run(self.link("second"))
        self.assertEqual(self.database.linked(), ["first", "second"])
        self.sync()
        self.assertEqual(self.database.files(), {"a", "b", "c", "deep", "d"})

    def test_later_changes_in_drive_are_followed(self):
        asyncio.run(self.link("second"))

        async def someone_adds_a_file():
            self.google.change("second", "meanwhile")
        self.google.during = someone_adds_a_file
        self.sync()
        self.assertEqual(self.database.files(), {"d"}, "added just after Google listed the folder")
        self.google.change("second", "d", removed=True)
        self.assertEqual(self.sync()["removed"], 1)
        self.assertEqual(self.database.files(), {"meanwhile"})

    def test_a_folder_linked_during_a_sync_is_imported_by_the_next(self):
        asyncio.run(self.link("first"))

        async def someone_links_another():
            await self.link("second")
        self.google.during = someone_links_another
        self.sync()
        self.assertEqual(self.database.linked(), ["first", "second"])
        self.sync()
        self.assertIn("d", self.database.files())

    def test_the_page_says_why_a_sync_did_not_finish(self):
        page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        start = page.index("async function triggerDriveSync(")
        helper = page[start:page.index("\n}", start)]
        self.assertIn("result.reason || result.detail", helper)


if __name__ == "__main__":
    unittest.main()
