"""Deleting a to-do somebody typed works, and the task made for it stays stored with its notes and its research.

The same app, database and stand-in AI service as in saved_tasks_use_only_what_you_may_read.py. Run as a file from
anywhere: python3 acceptance/a_deleted_todo_keeps_its_task.py. It ends with 0 when every line is right.
"""
import asyncio
import json
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import saved_tasks_use_only_what_you_may_read as kit
from saved_tasks_use_only_what_you_may_read import say

STORED = {
    "task": "SELECT string_agg(to_jsonb(t)::text, ' ' ORDER BY id) FROM generate_task_sessions t WHERE workspace_id = $1",
    "notes": "SELECT string_agg(to_jsonb(r)::text, ' ' ORDER BY r.id) FROM generate_task_runs r"
             " JOIN generate_task_sessions t ON t.id = r.task_id WHERE t.workspace_id = $1",
    "research": "SELECT string_agg(to_jsonb(s)::text, ' ' ORDER BY id) FROM research_sessions s WHERE workspace_id = $1",
}


async def deleted_todos(app):
    for with_task in (True, False):
        label = "a to-do with a task" if with_task else "a to-do without a task"
        place, word = await app.workspace("ann", "bob"), f"private-todo-{uuid.uuid4().hex[:8]}"

        async def ask(method, path, body=None):
            status, text, _ = await app.ask("ann", method, f"/workspaces/{place}{path}", body)
            if status != 200:
                raise SystemExit(f"FAILED: {method} {path} gave {status}: {text[-500:]}")
            return json.loads(text.strip().splitlines()[-1])

        todo = (await ask("POST", "/todos", {"task": f"Write about {word}"}))["todo"]["id"]
        other = (await ask("POST", "/todos", {"task": "Another one"}))["todo"]["id"]
        if with_task:
            task = (await ask("POST", "/generate/tasks", {"todo_id": todo}))["id"]
            await ask("POST", "/generate/tasks", {"todo_id": other})
            for step, body in (("research", {}), ("questions", None)):
                await ask("POST", f"/generate/tasks/{task}/{step}", body)
        before = {name: await app.sql(query, place) or "" for name, query in STORED.items()}
        for name, text in before.items():
            say(f"{label}, before: its {name} {'is' if with_task else 'is not'} there", (word in text) == with_task)

        try:
            status, text, _ = await app.ask("ann", "DELETE", f"/workspaces/{place}/todos/{todo}")
        except Exception as why:  # what a browser would get as an error 500
            status, text = 500, json.dumps(str(why))
        say(f"{label}: deleting it succeeds, {status} {text[:120]}", status == 200 and json.loads(text) == {"ok": True})
        left = [item["id"] for item in await ask("GET", "/todos")]
        say(f"{label}: it is gone from the list, and only it", todo not in left and other in left)
        for name, query in STORED.items():
            say(f"{label}: its {name} is stored as it was", (await app.sql(query, place) or "") == before[name])
        status, _, _ = await app.ask("ann", "DELETE", f"/workspaces/{place}/todos/{todo}")
        say(f"{label}: deleting it again says it is not there, {status}", status == 404)


def main():
    import pgserver
    folder = Path(tempfile.mkdtemp())
    database = pgserver.get_server(folder / "pg")
    kit.every_step, sys.argv = deleted_todos, [sys.argv[0], deleted_todos.__name__]  # run() then runs only this part
    try:
        asyncio.run(kit.run(folder, database.get_uri()))
    finally:
        database.cleanup()
        shutil.rmtree(folder, ignore_errors=True)
    print(f"FAILED: {kit.wrong} wrong" if kit.wrong else "PASSED: a deleted to-do keeps its task")
    return 1 if kit.wrong else 0


if __name__ == "__main__":
    sys.exit(main())
