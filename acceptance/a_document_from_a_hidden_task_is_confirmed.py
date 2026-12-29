"""A document is open to the whole workspace. Made from a task only its maker still sees, it needs the maker's yes.

It is refused when the maker can't open one of the sources any more. The same app, database and stand-in AI service as
in saved_tasks_use_only_what_you_may_read.py. Run as a file from anywhere:
python3 acceptance/a_document_from_a_hidden_task_is_confirmed.py. It ends with 0 when every line is right.
"""
import asyncio
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import saved_tasks_use_only_what_you_may_read as kit
from saved_tasks_use_only_what_you_may_read import KINDS, Made, say, went_well

YES = {"everyone_may_read": True}
WARNING = "Everyone in this workspace will be able to read the document"
REFUSED = (403, 404)


class Ready(Made):
    """A task of Ann's that a document can be made from, with something of Bob's in it that he shared with her."""

    def __init__(self, app, linked=False, kind=None):
        super().__init__(app, linked)
        self.kind = kind

    async def make(self, send=None):
        if self.kind:
            home = await self.app.workspace("bob")
            self.number, self.shared = (await self.app.items(home, "bob", "private"))[self.kind]
            await self.share()
            send = self.picks([self.number])
        await super().make(send)
        await self.must("ann", "POST", f"{self.path}/answers/autofill", {"overwrite": True})
        made = await self.must("ann", "GET", self.path)
        if made["review_blockers"]:
            raise SystemExit(f"FAILED: no document can be made of this task: {made['review_blockers']}")
        noted = json.loads(await self.sql("SELECT built_from FROM generate_task_runs WHERE id = $1", made["active_run_id"]))
        # The app takes no words from research of another workspace, but notes down that the task had it.
        if self.kind and (self.number not in noted[self.kind] if self.kind == "research"
                          else self.shared not in json.dumps(made["grounding_pack"])):
            raise SystemExit(f"FAILED: the check itself is hollow, the notes hold nothing of the {self.kind}")
        return self

    def picks(self, numbers):
        picks = {f"selected_{self.kind}_ids": numbers}
        return {**picks, "related_research_ids": numbers} if self.kind == "research" else picks

    async def share(self):
        await self.sql("INSERT INTO content_shares (content_type, content_id, owner_user_id, shared_with_user_id)"
                       " VALUES ($1, $2, 'bob', 'ann')", self.kind, self.number)

    async def take_back(self):
        await self.sql("DELETE FROM content_shares WHERE content_type = $1 AND content_id = $2", self.kind, self.number)

    async def documents(self):
        return await self.sql("SELECT count(*) FROM documents WHERE workspace_id = $1", self.place)

    async def ask(self, person, body):
        """Ask for the document: the status, the answer, what the AI service was sent and how many documents it gave."""
        before = await self.documents()
        status, text, sent = await self.app.ask(person, "POST", f"/workspaces/{self.place}{self.path}/deliverable", body)
        return status, text, sent, await self.documents() - before

    async def refused(self, what, person="ann"):
        status, text, sent, made = await self.ask(person, YES)
        say(f"{what}: {person} said yes, and is refused, {status}, {made} made", status in REFUSED and made == 0)
        say(f"{what}: {person} gets no word of it, and neither does the AI service",
            not sent and self.word not in text and (not self.kind or self.shared not in text))

    async def made(self, what, body):
        status, text, _, made = await self.ask("ann", body)
        say(f"{what}: it is made, {status}, {made} made", went_well(status, text) and made == 1)


async def only_after_a_yes(app):
    for linked in (True, False):
        name = "a to-do from a meeting deleted" if linked else "a typed to-do deleted"
        task = await Ready(app, linked).make()
        await task.made(f"{name}, before that, without a question", {})
        await task.delete_todo()
        for body in ({}, {"output_type": "docx"}, {"everyone_may_read": False}):
            status, text, sent, made = await task.ask("ann", body)
            say(f"{name}, asked with {body}: it says who will read it first, {status}, {made} made",
                status == 409 and WARNING in text and made == 0 and not sent)
        await task.refused(name, "bob")
        page = json.dumps(await task.must("ann", "GET", task.path))
        say(f"{name}: the page is not sent what the server keeps", "only_maker_sees" not in page
            and "closed_source" not in page and "made_by" not in page)
        for kind in ("pdf", "docx", "pptx", "document"):
            await task.made(f"{name}, after a yes, as {kind}", {**YES, "output_type": kind})
        if linked:
            await task.delete_meeting()
            await task.refused(f"{name}, and the meeting too")
    task = await Ready(app, True).make()
    await task.delete_meeting()
    _, _, sent, _ = await task.ask("ann", YES)
    say("the meeting deleted, the to-do still there: nothing of it is sent", task.word not in sent)


async def every_source_still_open(app):
    for kind in KINDS:
        task = await Ready(app, kind=kind).make()
        await task.delete_todo()
        await task.made(f"a shared {kind}, still shared", YES)
        await task.take_back()
        await task.refused(f"a shared {kind}, the share taken back")
        await task.share()
        await task.made(f"a shared {kind}, shared again", YES)
        await task.must("ann", "PATCH", task.path, {**task.picks([]), "is_stale": False})  # the saved notes still have it
        await task.made(f"a shared {kind}, taken out of the picks", YES)
        await task.take_back()
        await task.refused(f"a shared {kind}, taken out of the picks, then the share taken back")

        task = await Ready(app, kind=kind).make()
        await task.delete_todo()
        await task.sql(f"DELETE FROM {KINDS[kind]} WHERE id = $1", task.number)
        await task.refused(f"a shared {kind}, deleted")


async def a_report_of_somebody_else(app):
    """Bob's report is hidden from Ann once its own to-do is gone, also when her task used it before."""
    for taken_out in (False, True):
        name = f"Bob's report{', taken out of the picks' if taken_out else ''}"
        task = await Ready(app).make()
        todo = (await task.must("bob", "POST", "/todos", {"task": "Bob's own"}))["todo"]["id"]
        word = task.word.replace("private-todo", "private-report")
        report = await task.sql(
            "INSERT INTO research_sessions (workspace_id, title, topic, mode, research_type, status, summary, content,"
            " made_by) VALUES ($1, $2, $2, 'quick', 'general', 'completed', $2, $2, 'bob') RETURNING id", task.place, word)
        await task.sql("UPDATE research_sessions SET built_from = $1::jsonb WHERE id = $2",
                       json.dumps({"research": [report], "todo": [todo]}), report)
        await task.must("ann", "PATCH", task.path, {"selected_research_ids": [report]})
        for step, body in (("research", {}), ("questions", None), ("answers/autofill", {"overwrite": True})):
            await task.must("ann", "POST", f"{task.path}/{step}", body)
        if word not in json.dumps((await task.must("ann", "GET", task.path))["grounding_pack"]):
            raise SystemExit("FAILED: the check itself is hollow, the notes hold nothing of Bob's report")
        if taken_out:
            await task.must("ann", "PATCH", task.path, {"selected_research_ids": [], "is_stale": False})
        await task.delete_todo()
        await task.made(f"{name}, still open", YES)
        await task.sql("DELETE FROM workspace_todos WHERE id = $1", int(todo.split(":")[1]))
        _, text, _ = await app.ask("ann", "GET", f"/workspaces/{task.place}/research/{report}")
        say(f"{name}: Ann can't open it any more", word not in text)
        status, text, sent, made = await task.ask("ann", YES)
        say(f"{name}: no document with its words, {status}, {made} made",
            status in REFUSED and made == 0 and not sent and word not in text)


async def lost_while_it_is_made(app):
    for kind in ("pdf", "docx", "pptx", "document"):
        task = await Ready(app, kind="document").make()
        await task.delete_todo()
        app.recorder.during.append(task.take_back)
        _, text, _, made = await task.ask("ann", {**YES, "output_type": kind})
        say(f"the share taken back while the {kind} is made: {made} made", made == 0 and not app.recorder.during
            and '"result"' not in text)
        app.recorder.during.clear()


async def spreadsheets(app):
    """A task can't make one today, only the workspace chat can. Both use the same last step, so that is asked itself."""
    task = await Ready(app, kind="document").make()
    await task.delete_todo()
    status, text, sent, made = await task.ask("ann", {**YES, "output_type": "xlsx"})
    say(f"a spreadsheet from a hidden task, after a yes: none, {status}, {made} made",
        made == 0 and not sent and '"result"' not in text)
    await task.take_back()
    status, _, sent, made = await task.ask("ann", {**YES, "output_type": "xlsx"})
    say(f"a spreadsheet, a source hidden before it: refused, {status}, {made} made",
        status in REFUSED and made == 0 and not sent)

    async def rows(*_, **__):
        return {"title": "Numbers", "sheets": [{"name": "One", "headers": ["A"], "rows": [["1"]]}]}, {}

    async def taken_back():
        raise RuntimeError("may not be saved")

    async def still_shared():
        return None

    ask_ai, app.main._call_llm_runner_json = app.main._call_llm_runner_json, rows
    try:
        for name, before_saving, wanted in (("still shared", still_shared, 1), ("the share taken back", taken_back, 0)):
            before, why = await task.documents(), "nothing raised"
            try:
                await app.main._generate_structured_document(
                    task.place, output_type="xlsx", safe_title="Numbers", generation_prompt="Numbers",
                    before_saving=before_saving)
            except (RuntimeError, TypeError) as error:  # TypeError: the app does not know before_saving
                why = str(error)
            made = await task.documents() - before
            say(f"a spreadsheet, {name} while it is made: {made} made, {why}",
                made == wanted and why == ("nothing raised" if wanted else "may not be saved"))
    finally:
        app.main._call_llm_runner_json = ask_ai


async def not_noted_down(app):
    for column in ("made_by", "built_from"):
        task = await Ready(app).make()
        await task.delete_todo()
        await task.sql(f"UPDATE generate_task_runs SET {column} = NULL WHERE task_id = $1", task.task)
        await task.refused(f"a task without {column}")


async def ordinary_documents(app):
    task = await Ready(app, kind="document").make()
    await task.made("the to-do still there", {})
    await task.take_back()
    status, _, sent, made = await task.ask("ann", {})
    say(f"the to-do still there, a share taken back: as before, {status}, {made} made",
        status == 200 and task.shared not in sent)


async def documents(app):
    for part in (only_after_a_yes, every_source_still_open, a_report_of_somebody_else, lost_while_it_is_made,
                 spreadsheets, not_noted_down, ordinary_documents):
        await part(app)


def main():
    import pgserver
    folder = Path(tempfile.mkdtemp())
    database = pgserver.get_server(folder / "pg")
    kit.every_step, sys.argv = documents, [sys.argv[0], documents.__name__]  # run() then runs only this part
    try:
        asyncio.run(kit.run(folder, database.get_uri()))
    finally:
        database.cleanup()
        shutil.rmtree(folder, ignore_errors=True)
    print(f"FAILED: {kit.wrong} wrong" if kit.wrong else "PASSED: a document from a hidden task needs a yes")
    return 1 if kit.wrong else 0


if __name__ == "__main__":
    sys.exit(main())
