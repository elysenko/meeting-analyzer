"""The app starts when the database still holds a generate task with no run or a chat message with no session.

Run as a file: python3 tests/test_old_rows_do_not_stop_the_app.py. A stand-in answers the database calls, so this
checks that the upgrade code runs and what it saves, not the SQL itself.
"""
import asyncio
import json
import os
import sys
import types
import unittest
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["DATABASE_URL"] = "postgresql://not-used"
sys.modules["asyncpg"] = types.SimpleNamespace(Pool=object)

import db_schema  # noqa: E402

WRITTEN = datetime(2026, 4, 29, 9, tzinfo=timezone.utc)
TASK = {
    "id": 3, "active_run_id": None, "title": "Plan", "artifact_template": "proposal", "output_type": "pdf",
    "website_url": None, "branding": '{"color": "#fff"}', "selected_meeting_ids": "[1, 2]",
    "answers": '{"scope": "Two rooms", "risks": " "}', "linked_research_id": None, "prompt": None,
    "current_step": "setup", "latest_document_id": None, "status": "draft", "created_at": WRITTEN, "updated_at": None,
}
MESSAGES = {"workspace_id": 7, "first_message_at": WRITTEN, "last_message_at": None}


class Database:
    """Holds one old row of each kind, and records every statement with its values."""

    def __init__(self):
        self.calls = []

    @asynccontextmanager
    async def acquire(self):
        yield self

    async def execute(self, query, *args):
        self.calls.append((" ".join(query.split()), args))

    async def fetch(self, query, *args):
        if "FROM generate_task_sessions" in query:
            return [TASK]
        return [MESSAGES] if "chat_session_id IS NULL" in query else []

    async def fetchval(self, query, *args):
        await self.execute(query, *args)
        return 11 if "INSERT INTO generate_task_runs" in query else None

    async def fetchrow(self, query, *args):
        await self.execute(query, *args)
        return {"id": 12}

    def values(self, start):
        return [args for query, args in self.calls if query.startswith(start)]


class OldRows(unittest.TestCase):
    def setUp(self):
        self.database = Database()

        async def create_pool(*args, **kwargs):
            return self.database

        db_schema.asyncpg.create_pool = create_pool
        asyncio.run(db_schema.init_db("postgresql://not-used"))

    def test_a_task_with_no_run_gets_one_with_its_answers(self):
        (run,) = self.database.values("INSERT INTO generate_task_runs")
        self.assertEqual(run[:4], (3, "Plan", "proposal", "pdf"))
        self.assertEqual([json.loads(run[place]) for place in (5, 6, 7)], [{"color": "#fff"}, [1, 2], []])
        self.assertEqual(json.loads(run[16]), {"scope": "Two rooms", "risks": " "})
        self.assertEqual(json.loads(run[19]), {"scope": {"source": "manual", "updated_at": WRITTEN.isoformat()}})
        self.assertEqual(self.database.values("UPDATE generate_task_sessions SET active_run_id"), [(11, 3)])

    def test_messages_with_no_session_get_one(self):
        self.assertEqual(self.database.values("INSERT INTO workspace_chat_sessions"),
                         [(7, "Previous Chat", WRITTEN, WRITTEN)])
        self.assertEqual(self.database.values("UPDATE workspace_chat_messages SET chat_session_id"), [(12, 7)])

    def test_one_process_at_a_time_upgrades_the_database(self):
        self.assertTrue(self.database.calls[0][0].startswith("SELECT pg_advisory_lock("))


if __name__ == "__main__":
    unittest.main()
