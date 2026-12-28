"""Sharing finds a person only by their full email address, and never makes up a person.

Run as a file: python3 tests/test_sharing_finds_people_by_full_address.py. Standard library only: the sharing routes of
main_live.py run on a small SQLite database. Any call out to the sign-in service fails the test.
"""
import ast
import asyncio
import contextlib
import importlib
import re
import sqlite3
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROUTES = ("search_users", "add_workspace_share", "library_share", "_get_keycloak_admin_token")
# Ann owns workspace 1 and document 1. An older row also claims Bob's address. Kim signed in without an address.
# Nobody ever signed in as typed-1 or typed-2: sharing used to add such rows, with one time in both columns.
DATA = """
CREATE TABLE users (id TEXT PRIMARY KEY, email TEXT, name TEXT, last_login_at TEXT, created_at TEXT);
CREATE TABLE workspaces (id INTEGER, user_id TEXT);
CREATE TABLE workspace_shares (workspace_id INTEGER, user_id TEXT, UNIQUE (workspace_id, user_id));
CREATE TABLE documents (id INTEGER, user_id TEXT);
CREATE TABLE content_shares (content_type TEXT, content_id INTEGER, owner_user_id TEXT, shared_with_user_id TEXT,
    permission TEXT, shared_at TEXT, UNIQUE (content_type, content_id, shared_with_user_id));
INSERT INTO users VALUES ('ann', 'ann@example.com', 'Ann Lee', '2026-12-20', '2026-01-01'),
    ('older', 'bob@example.com', 'Not Bob', '2026-01-02', '2026-01-01'),
    ('bob', 'Bob@Example.com', 'Bob Ray', '2026-12-21', '2026-01-01'),
    ('kim', '', 'Kim', '2026-12-22', '2026-01-01'),
    ('typed-1', 'bob@example.com', 'Typed Bob', '2026-12-27', '2026-12-27'),
    ('typed-2', 'eve@example.com', 'Typed Eve', '2026-12-27', '2026-12-27');
INSERT INTO workspaces VALUES (1, 'ann');
INSERT INTO documents VALUES (1, 'ann');
"""


class HTTPException(Exception):
    def __init__(self, status_code, detail=""):
        super().__init__(detail)
        self.status_code = status_code


class Pool:
    """The database, with asyncpg's way of asking."""

    def __init__(self):
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.db.create_function("NOW", 0, lambda: "2026-12-28")
        self.db.executescript(DATA)

    @contextlib.asynccontextmanager
    async def acquire(self):
        yield self

    def ask(self, sql, values):
        return self.db.execute(re.sub(r"\$(\d+)", r"?\1", sql), values)

    async def fetch(self, sql, *values):
        return self.ask(sql, values).fetchall()

    async def fetchrow(self, sql, *values):
        return self.ask(sql, values).fetchone()

    async def fetchval(self, sql, *values):
        row = self.ask(sql, values).fetchone()
        return row and row[0]

    async def execute(self, sql, *values):
        self.ask(sql, values)


class CallsOut:
    """Stands in for httpx: remembers that somebody tried to call another service."""

    def __init__(self):
        self.calls = []

    def AsyncClient(self, **options):
        self.calls.append(options)
        raise OSError("no calls out from here")


async def allowed(*args):
    return None


class Sharing(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(ROOT))
        self.addCleanup(sys.path.remove, str(ROOT))
        tree = ast.parse((ROOT / "main_live.py").read_text(encoding="utf-8"))
        tree.body = [node for node in tree.body if getattr(node, "name", None) in ROUTES]
        for node in tree.body:
            node.decorator_list = []
        self.pool, self.httpx = Pool(), CallsOut()
        self.app = {
            "app": types.SimpleNamespace(state=types.SimpleNamespace(db_pool=self.pool)), "httpx": self.httpx,
            "HTTPException": HTTPException, "Request": object, "WorkspaceShareRequest": object,
            "Query": lambda default: default, "_ensure_workspace_owner": allowed, "KEYCLOAK_CLIENT_SECRET": "made-up",
            "KEYCLOAK_CLIENT_ID": "made-up", "KEYCLOAK_URL": "http://sign-in", "KEYCLOAK_REALM": "made-up",
        }
        with contextlib.suppress(ImportError):
            self.app["find_person_by_email"] = importlib.import_module("services.people").find_person_by_email
        exec(compile(tree, "main_live.py", "exec"), self.app)

    def ask(self, route, *values, **options):
        """Call a route as Ann. Gives its answer, or the number of the error it raised."""
        request = types.SimpleNamespace(state=types.SimpleNamespace(user_id="ann"))
        try:
            return asyncio.run(self.app[route](request, *values, **options))
        except HTTPException as problem:
            return problem.status_code

    def share(self, **who):
        body = types.SimpleNamespace(**{"user_id": None, "email": None, "name": None, **who})
        return self.ask("add_workspace_share", 1, body)

    def test_a_part_of_a_name_or_address_finds_nobody(self):
        for part in ("bo", "bob", "ray", "example.com", "@example.com", "bob@", "bob@example", "%", "%@%", "___@example.com", "", " "):
            self.assertEqual(self.ask("search_users", q=part), [], part)

    def test_the_full_address_finds_that_one_person(self):
        found = [{"user_id": "bob", "email": "Bob@Example.com", "name": "Bob Ray"}]
        for address in ("bob@example.com", " BOB@example.com "):
            self.assertEqual(self.ask("search_users", q=address), found)

    def test_nobody_finds_themselves(self):
        self.assertEqual(self.ask("search_users", q="ann@example.com"), [])

    def test_the_search_asks_no_other_service(self):
        for text in ("bob@example.com", "nobody@example.com", "bob"):
            self.ask("search_users", q=text)
        self.assertEqual(self.httpx.calls, [])

    def test_sharing_with_an_unknown_person_is_refused_and_adds_nobody(self):
        before = self.pool.db.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        self.assertEqual(self.share(user_id="made-up", email="bob@example.com", name="Bob Ray"), 404)
        self.assertEqual(self.share(email="nobody@example.com"), 404)
        self.assertEqual(self.share(email=" "), 404)
        self.assertEqual(self.share(), 404)
        self.assertEqual(self.pool.db.execute("SELECT COUNT(*) FROM users").fetchone()[0], before)
        self.assertEqual(self.pool.db.execute("SELECT COUNT(*) FROM workspace_shares").fetchone()[0], 0)

    def test_sharing_with_a_person_who_signed_in_works(self):
        self.assertEqual(self.share(user_id="bob"), {"ok": True, "user_id": "bob"})
        self.pool.db.execute("DELETE FROM workspace_shares")
        self.assertEqual(self.share(email="Bob@example.com"), {"ok": True, "user_id": "bob"})

    def test_one_item_goes_to_the_same_person(self):
        body = {"content_type": "document", "content_id": 1, "share_with_email": "bob@example.com"}
        self.assertEqual(self.ask("library_share", body)["shared_with"]["id"], "bob")
        self.assertEqual(self.ask("library_share", {**body, "share_with_email": "bob"}), 404)

    def test_a_row_nobody_signed_in_with_is_not_found(self):
        self.assertEqual(self.ask("search_users", q="eve@example.com"), [])
        self.assertEqual(self.share(email="eve@example.com"), 404)
        body = {"content_type": "document", "content_id": 1, "share_with_email": "eve@example.com"}
        self.assertEqual(self.ask("library_share", body), 404)
        self.assertEqual(self.pool.db.execute("SELECT COUNT(*) FROM workspace_shares").fetchone()[0], 0)
        self.assertEqual(self.pool.db.execute("SELECT COUNT(*) FROM content_shares").fetchone()[0], 0)

    def test_the_page_asks_for_the_full_address(self):
        page = (ROOT / "static/index.html").read_text(encoding="utf-8")
        field = re.search(r'<input[^>]*id="shareSearchInput"[^>]*>', page)[0]
        self.assertIn("full email address", field)
        self.assertNotIn("Search by name", field)


if __name__ == "__main__":
    unittest.main()
