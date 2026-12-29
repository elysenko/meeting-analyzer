"""Notes of an older task can come from a report that another version of the same task made. Then that version's sources count.

Older means saved before the app noted down what notes were made from: it works that out when it starts. The same app,
database and stand-in AI service as in saved_tasks_use_only_what_you_may_read.py. Run as a file from anywhere:
python3 acceptance/older_versions_of_a_task_stay_private.py. It ends with 0 when every line is right.
"""
import asyncio
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import saved_tasks_use_only_what_you_may_read as kit
from saved_tasks_use_only_what_you_may_read import CASES, Task, say


class Versions(Task):
    """Ann's task in a workspace Bob is in. Version 1 is made from her private meeting, version 2 from an open one."""

    def __init__(self, app):
        super().__init__(app, CASES[0], ("meeting",))

    async def notes(self):
        for step, body in (("research", {}), ("questions", None)):
            await self.must("ann", "POST", f"{self.path}/{step}", body)

    async def second(self, reports_of_first=(), start_empty=True):
        """Copy version 1 and take the private meeting out; reports_of_first are the picks that hold its report."""
        first = await self.must("ann", "GET", self.path)
        await self.must("ann", "POST", f"{self.path}/runs/{first['active_run_id']}/fork")
        if start_empty:
            await self.must("ann", "POST", f"{self.path}/reset-step", {"step": "setup"})
            copy = await self.must("ann", "GET", self.path)
            await self.app.sql("UPDATE research_sessions SET summary = '', content = '', sources = '[]' WHERE id = $1",
                               copy["linked_research_id"])
        await self.must("ann", "PATCH", self.path, {
            "selected_meeting_ids": [self.open["meeting"][0]], "related_research_ids": [],
            **{field: [first["linked_research_id"]] for field in reports_of_first}})
        if start_empty:
            await self.notes()
        else:
            await self.must("ann", "POST", f"{self.path}/reset-step", {"step": "review"})
        self.first, self.now = first["active_run_id"], (await self.must("ann", "GET", self.path))["active_run_id"]

    async def look(self, person, run):
        view = await self.must(person, "GET", f"{self.path}?run_id={run}")
        return view, bool(view["grounding_pack"].get("research_brief") or view["question_plan"])


async def all_from_before(app):
    """Take away what the app of that time did not save, and start the app."""
    stale = await app.sql("SELECT count(*) FROM generate_task_runs WHERE is_stale")
    say(f"no version is marked out of date, which would hide it anyway: {stale}", stale == 0)
    for table in ("generate_task_runs", "research_sessions"):
        await app.sql(f"ALTER TABLE {table} DROP COLUMN built_from, DROP COLUMN IF EXISTS made_by")
    await app.pool.close()
    await app.main.init_db()
    app.pool = app.main.app.state.db_pool


async def versions(app):
    leaks = {"picked as related": ("related_research_ids",), "picked by hand": ("selected_research_ids",)}
    tasks = {}
    for name, fields in leaks.items():
        tasks[name] = await Versions(app).make()
        await tasks[name].second(fields)
    tasks["a copy that kept the report"] = await Versions(app).make()
    await tasks["a copy that kept the report"].second(start_empty=False)
    fine = await Versions(app).make()
    await fine.must("ann", "PATCH", fine.path, {"selected_meeting_ids": [fine.open["meeting"][0]]})
    await fine.must("ann", "POST", f"{fine.path}/reset-step", {"step": "setup"})
    await fine.notes()
    await fine.second(("related_research_ids",))
    await all_from_before(app)

    for name, task in tasks.items():
        for person in ("ann", "bob"):
            view, has_notes = await task.look(person, task.now)
            words = task.told(json.dumps(view))
            if person == "ann":
                say(f"version 1's report, {name}: Ann still has the notes of version 2", has_notes)
            else:
                say(f"version 1's report, {name}: private for Bob in version 2: {words or 'none'}", not words)
                say(f"version 1's report, {name}: Bob is told that notes are hidden", view["left_out"].get("notes") is True)
        seen = task.told(await task.bob_sees())
        say(f"version 1's report, {name}: private for Bob anywhere in the task: {seen or 'none'}", not seen)
    for run in (fine.first, fine.now):
        view, has_notes = await fine.look("bob", run)
        say("two versions made from open things only: Bob still has the notes",
            has_notes and not view["left_out"].get("notes"))


def main():
    import pgserver
    folder = Path(tempfile.mkdtemp())
    database = pgserver.get_server(folder / "pg")
    kit.every_step, sys.argv = versions, [sys.argv[0], versions.__name__]  # run() then runs only this part
    try:
        asyncio.run(kit.run(folder, database.get_uri()))
    finally:
        database.cleanup()
        shutil.rmtree(folder, ignore_errors=True)
    print(f"FAILED: {kit.wrong} wrong" if kit.wrong else "PASSED: older versions of a task stay private")
    return 1 if kit.wrong else 0


if __name__ == "__main__":
    sys.exit(main())
