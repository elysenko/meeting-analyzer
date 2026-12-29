"""A signed-in person reaches only their own items and what is shared with them.

Run as a file: python3 tests/test_other_peoples_items_stay_closed.py. Standard library only: the rules in access.py run
as real SQL on a small SQLite database, and main_live.py is read to see that every route is behind them.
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
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
MAIN = ast.parse((ROOT / "main_live.py").read_text(encoding="utf-8"))

# Numbers the routes check themselves, always together with the workspace or the person asking.
CHECKED_BY_THE_ROUTE = {
    "task_id", "run_id", "event_id", "session_id", "attachment_id", "attachment_ids", "share_id", "sub_id",
    "active_run_id", "content_id", "target_user_id", "user_id",
}
# Ann owns everything numbered 1 to 9. Cam shares her workspace; Dan was given meeting 2, document 1 and research 1.
# Meeting 3 has no owner. Bob has workspace 10 and meeting 10. Meeting 5 was deleted.
# To-do 1 was typed, 2 and 3 come from meetings 1 and 10, 4 lost its link. Meetings 1 and 10 list one to-do each.
DATA = """
CREATE TABLE workspaces (id INTEGER, user_id TEXT);
CREATE TABLE workspace_shares (workspace_id INTEGER, user_id TEXT);
CREATE TABLE workspace_folders (id INTEGER, user_id TEXT);
CREATE TABLE content_shares (content_type TEXT, content_id INTEGER, shared_with_user_id TEXT);
CREATE TABLE meetings (id INTEGER, workspace_id INTEGER, user_id TEXT, date TEXT, action_items TEXT, todos TEXT);
CREATE TABLE workspace_todos (id INTEGER, source_type TEXT, source_meeting_id INTEGER);
CREATE TABLE documents (id INTEGER, workspace_id INTEGER, user_id TEXT);
CREATE TABLE upload_jobs (id INTEGER, workspace_id INTEGER, user_id TEXT);
CREATE TABLE research_sessions (id INTEGER, workspace_id INTEGER);
CREATE TABLE workspace_chat_sessions (id INTEGER, workspace_id INTEGER);
CREATE TABLE live_qa_sessions (id INTEGER, workspace_id INTEGER);
INSERT INTO workspaces VALUES (1, 'ann'), (2, NULL), (10, 'bob');
INSERT INTO workspace_shares VALUES (1, 'cam');
INSERT INTO workspace_folders VALUES (1, 'ann'), (10, 'bob');
INSERT INTO content_shares VALUES ('meeting', 2, 'dan'), ('document', 1, 'dan'), ('research', 1, 'dan');
INSERT INTO meetings (id, workspace_id, user_id) VALUES (1, 1, 'ann'), (2, NULL, 'ann'), (3, NULL, NULL), (10, 10, 'bob');
UPDATE meetings SET todos = '[{"task": "Call the bank"}]' WHERE id IN (1, 10);
INSERT INTO workspace_todos VALUES (1, 'manual', NULL), (2, 'meeting', 1), (3, 'manual', 10), (4, 'meeting', NULL);
INSERT INTO documents VALUES (1, 1, NULL), (10, 10, NULL);
INSERT INTO upload_jobs VALUES (1, NULL, 'ann'), (2, 1, 'ann'), (10, 10, 'bob');
INSERT INTO research_sessions VALUES (1, 1), (10, 10);
INSERT INTO workspace_chat_sessions VALUES (1, 1), (10, 10);
INSERT INTO live_qa_sessions VALUES (1, 1), (10, 10);
"""
TABLES = re.findall(r"CREATE TABLE (\w+) \(id ", DATA)


class HTTPException(Exception):
    def __init__(self, status_code, detail=""):
        self.status_code = status_code


class NotANumber(Exception):
    """Stands in for pydantic's ValidationError."""


class WholeNumber:
    """Reads a number as pydantic does: 7, "7" and 7.0 are all 7."""

    def __init__(self, kind):
        pass

    def validate_python(self, value):
        try:
            return int(value)
        except (TypeError, ValueError):
            raise NotANumber from None


class Pool:
    """The database, with asyncpg's way of asking."""

    def __init__(self):
        self.db = sqlite3.connect(":memory:")
        self.db.executescript(DATA + "".join(
            f"CREATE TABLE {table}_id_seq (last_value INTEGER); INSERT INTO {table}_id_seq VALUES (10);" for table in TABLES))

    @contextlib.asynccontextmanager
    async def acquire(self):
        yield self

    async def fetchval(self, sql, *values):
        row = self.db.execute(sql, {str(place): value for place, value in enumerate(values, 1)}).fetchone()
        return row and row[0]

    async def fetch(self, sql, *values):
        """The last value is the list of numbers to look up."""
        places = ", ".join(str(int(number)) for number in values[-1])
        found = self.db.execute(re.sub(r"= ANY\(\$\d::\w+\[\]\)", f"IN ({places})", sql),
                                {str(place): value for place, value in enumerate(values[:-1], 1)})
        names = [column[0] for column in found.description]
        return [dict(zip(names, row)) for row in found.fetchall()]


class Connection:
    """A live connection, or with a method a request."""

    def __init__(self, pool, who, path=None, query=(), sent=None, kind="application/json"):
        self.app = types.SimpleNamespace(state=types.SimpleNamespace(db_pool=pool))
        self.state = types.SimpleNamespace(user_id=who)
        self.scope = {}
        self.path_params, self.sent, self.headers = path or {}, sent, {"content-type": kind}
        self.query_params = types.SimpleNamespace(multi_items=lambda: list(query))


class Request(Connection):
    def __init__(self, method, *args, **options):
        super().__init__(*args, **options)
        self.scope = {"method": method}

    async def json(self):
        if self.sent is None:
            raise ValueError("nothing sent")
        return self.sent


def routes(tree):
    """Every route: its addresses, its function, and the text of its decorators."""
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in node.decorator_list:
                if re.match(r"(app|router)\.(get|post|put|patch|delete|api_route|websocket)\(", ast.unparse(decorator)):
                    yield decorator.args[0].value, node, ast.unparse(decorator)


class OtherPeoplesItems(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT / "access.py").is_file(), "there is no shared check")
        fakes = {
            "config": types.SimpleNamespace(
                ADMIN_USER_IDS={"boss"}, TODO_STATUS_ALIASES={}, TODO_STATUS_LABELS={}, TODO_STATUS_OPTIONS=()),
            "fastapi": types.SimpleNamespace(HTTPException=HTTPException, Request=Request),
            "fastapi.requests": types.SimpleNamespace(HTTPConnection=Connection),
            "pydantic": types.SimpleNamespace(TypeAdapter=WholeNumber, ValidationError=NotANumber),
        }
        with mock.patch.dict(sys.modules, fakes), mock.patch.object(sys, "path", [str(ROOT), *sys.path]):
            sys.modules.pop("access", None)
            self.access = importlib.import_module("access")
        self.pool = Pool()

    def status(self, work):
        try:
            asyncio.run(work)
        except HTTPException as refused:
            return refused.status_code
        return 200

    def ask(self, who, method="GET", **request):
        return self.status(self.access.check_items(Request(method, self.pool, who, **request)))

    def expect(self, status, who, method="GET", **request):
        with self.subTest(who=who, method=method, **request):
            self.assertEqual(self.ask(who, method, **request), status)

    def test_a_meeting_opens_for_its_owner_and_those_it_is_shared_with(self):
        for who, number, status in (("ann", 1, 200), ("ann", 2, 200), ("cam", 1, 200), ("cam", 2, 404), ("dan", 2, 200),
                                    ("dan", 1, 404), ("bob", 1, 404), ("bob", 2, 404), ("bob", 10, 200)):
            self.expect(status, who, path={"meeting_id": str(number)})

    def test_only_the_owner_and_members_of_the_workspace_change_a_meeting(self):
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            for who, number, status in (("ann", 1, 200), ("ann", 2, 200), ("cam", 1, 200), ("dan", 2, 404), ("bob", 1, 404)):
                self.expect(status, who, method, path={"meeting_id": str(number)})

    def test_an_item_without_an_owner_opens_for_nobody(self):
        for who in ("ann", "bob", None):
            self.expect(404, who, path={"meeting_id": "3"})
            self.expect(404, who, path={"workspace_id": "2"})
        self.expect(404, "bob", "POST", sent={"meeting_ids": [10, 3], "workspace_id": 10})  # merge

    def test_somebody_elses_number_is_refused_wherever_it_is_sent(self):
        for name in ("workspace_id", "folder_id", "parent_folder_id", "meeting_id", "meeting_ids", "include_transcripts",
                     "document_id", "doc_id", "selected_document_ids", "include_research_ids", "job_id", "chat_session_id"):
            for number in (1, "1", 1.0):
                self.expect(404, "bob", "POST", sent={name: number})
                self.expect(404, "bob", "POST", sent={name: [10, number]})
            self.expect(404, "bob", path={name: "1"})
            self.expect(404, "bob", query=[(name, "10"), (name, "1")])
            self.expect(200, "bob", "POST", sent={name: [10]}, path={name: "10"}, query=[(name, "10")])
        self.expect(404, "bob", "POST", sent={"session_id": 1})  # a live session
        self.expect(404, "bob", "POST", sent={"meeting_ids": [1]}, kind="text/plain")

    def test_a_to_do_out_of_somebody_elses_meeting_is_refused_like_the_meeting(self):
        for todo in ("meeting:1:0", "1:1", "meeting:1:7", "manual:2"):
            self.expect(404, "bob", "PATCH", path={"todo_id": todo})
            for name in ("todo_id", "include_todo_ids", "selected_todo_ids"):
                self.expect(404, "bob", "POST", sent={name: ["manual:1", todo]})
                self.expect(200, "cam", "POST", sent={name: todo})
        for todo in ("manual:1", "manual:3", "manual:4", "manual:99", "meeting:10:0", "meeting:5:0", "nonsense", 7, None):
            self.expect(200, "bob", "POST", sent={"selected_todo_ids": [todo]})

    def test_only_a_to_do_that_is_there_and_was_typed_comes_from_no_meeting(self):
        known = {
            "manual:1": set(), "manual:2": {1}, "manual:3": {10}, "manual:4": {0}, "manual:99": {0},
            "meeting:1:0": {1}, "1:1": {1}, "meeting:1:1": {1, 0}, "meeting:1:-1": {1, 0}, "meeting:5:0": {5, 0},
            "manual:0": {0}, f"manual:{2 ** 31}": {0}, f"meeting:{2 ** 70}:0": {0}, "manual:x": {0}, "meeting:1": {0},
            "nonsense": {0}, "": {0},
        }
        self.assertEqual(asyncio.run(self.access.meetings_of_todos(self.pool, known)), known)
        self.assertEqual(asyncio.run(self.access.meetings_of_todos(self.pool, [])), {})

    def test_linking_needs_an_item_you_can_read(self):
        for who, status in (("ann", 200), ("dan", 200), ("bob", 404)):
            for kind in ("document", "research"):
                self.expect(status, who, "POST", sent={"content_type": kind, "content_id": 1})

    def test_a_job_opens_for_its_owner_and_the_workspace(self):
        for who, number, status in (("ann", 1, 200), ("cam", 1, 404), ("cam", 2, 200), ("bob", 1, 404), ("bob", 2, 404)):
            self.expect(status, who, path={"job_id": str(number)})

    def test_a_deleted_item_does_no_harm_but_a_future_number_is_refused(self):
        self.expect(200, "bob", "PATCH", sent={"selected_meeting_ids": [5, 10]})
        for number in (11, 0, -1, 2 ** 70):
            self.expect(404, "bob", "PATCH", sent={"selected_meeting_ids": [number]})

    def test_a_request_without_numbers_passes(self):
        for sent in (None, [], [1], "text", {}, {"meeting_ids": None}, {"meeting_ids": []}, {"workspace_id": "x"}, {"title": 1}):
            self.expect(200, "bob", "POST", sent=sent)

    def test_a_live_connection_is_checked_too(self):
        live = Connection(self.pool, "bob")
        self.assertEqual(self.status(self.access.check_items(live)), 200)
        self.assertEqual(self.status(self.access.check_sent(live, {"workspace_id": 10, "meeting_ids": [1]})), 404)
        self.assertEqual(self.status(self.access.check_sent(live, {"workspace_id": 10, "meeting_ids": [10]})), 200)
        handler = next(node for path, node, _ in routes(MAIN) if path == "/ws/tts-stream")
        self.assertRegex(ast.unparse(handler), r"_ensure_ws_user_workspace\(ws, workspace_id\)\s+await check_sent\(ws, request\)")

    def test_saved_numbers_are_read_by_the_same_rules_for_whoever_asked_last(self):
        async def look(who):
            await self.access.check_items(Request("GET", self.pool, who))
            # Work a route starts must still know who asked.
            return await asyncio.create_task(self.access.readable(self.pool, "meeting", [0, 1, 2, 3, 5, 10]))

        for who, numbers in (("ann", {1, 2}), ("cam", {1}), ("dan", {2}), ("bob", {10}), (None, set())):
            with self.subTest(who=who):
                self.assertEqual(asyncio.run(look(who)), numbers)
        self.assertEqual(asyncio.run(self.access.readable(self.pool, "meeting", [1, 10])), set())

    def test_every_route_is_behind_the_check(self):
        app = next(node.value for node in MAIN.body if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "app")
        self.assertIn("dependencies=[Depends(check_items)]", ast.unparse(app))
        self.assertFalse([node for node in ast.walk(MAIN) if isinstance(node, ast.Call)
                          and ast.unparse(node.func) in ("app.mount", "app.add_route", "app.add_websocket_route")])

    def test_every_number_a_route_takes_is_known(self):
        """A new field such as other_thing_id must be named so the check knows it, or be added to the list above."""
        names = set()
        for source in (ROOT / "main_live.py", ROOT / "models.py", *sorted((ROOT / "routers").glob("*.py"))):
            tree = ast.parse(source.read_text(encoding="utf-8"))
            for path, function, _ in routes(tree):
                names |= set(re.findall(r"{(\w+)", path)) | {argument.arg for argument in function.args.args}
                self.assertNotRegex(ast.unparse(function.args), r"\bForm\(", "form fields are not checked")
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and any(ast.unparse(base) == "BaseModel" for base in node.bases):
                    names |= {field.target.id for field in node.body if isinstance(field, ast.AnnAssign)}
        numbers = {name for name in names if re.search(r"(^|_)ids?$", name)}
        self.assertGreater(len(numbers), 15)
        self.assertEqual({name for name in numbers if not self.access.kind_of(name)} - CHECKED_BY_THE_ROUTE, set())

    def test_what_the_whole_app_shares_is_for_administrators(self):
        for who, status in (("boss", 200), ("ann", 403), (None, 403)):
            try:
                self.access.administrator_only(Request("GET", self.pool, who))
                got = 200
            except HTTPException as refused:
                got = refused.status_code
            self.assertEqual(got, status, who)
        for path, function, decorator in routes(MAIN):
            shared = path.startswith(("/llm/tokens", "/livekit/", "/admin/")) or (path == "/settings/llm-defaults" and ".put(" in decorator)
            if shared:
                self.assertIn("Depends(administrator_only)", decorator, path)
            if path == "/settings/llm-defaults/apply":
                self.assertIn("administrator_only(request)", ast.unparse(function))

    def test_only_the_very_first_person_takes_over_items_without_an_owner(self):
        callback = next(node for path, node, _ in routes(MAIN) if path == "/auth/callback")
        question = next(node.value for node in ast.walk(callback) if isinstance(node, ast.Constant)
                        and "FROM workspaces WHERE user_id IS NULL" in str(node.value))
        for people, found in ((1, 1), (2, 0)):
            db = sqlite3.connect(":memory:")
            db.executescript("CREATE TABLE users (id TEXT); CREATE TABLE workspaces (user_id TEXT); INSERT INTO workspaces VALUES (NULL);")
            db.executemany("INSERT INTO users VALUES (?)", [(str(number),) for number in range(people)])
            self.assertEqual(db.execute(question).fetchone()[0], found, f"{people} people")


if __name__ == "__main__":
    unittest.main()
