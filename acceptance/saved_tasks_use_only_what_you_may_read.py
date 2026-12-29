"""A saved Generate task never uses, shows or sends what the person asking may not read.

The app's own routes run here in one process, on an empty PostgreSQL started for the check (pip install pgserver) and
with a stand-in AI service that writes down all it is sent. Ann owns a private meeting, document and research, each
with its own code word. A task picks them and gets AI-made notes. Then the person asking may not read them:
because Ann picked them in a workspace she shares with Bob, because Ann took a share back, or because she removed Bob
from the workspace. Every step of the task is tried by Bob in each case, each time on a new task.

Run as a file from anywhere: python3 acceptance/saved_tasks_use_only_what_you_may_read.py. No real item, no real AI
service and no web page takes part. It ends with 0 when every line is right.
"""
import asyncio
import contextlib
import contextvars
import json
import logging
import os
import re
import shutil
import ssl
import sys
import tempfile
import threading
import types
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORD = re.compile(r"(?:private|open)-[a-z]+-[0-9a-f]{8}")
KEYS = ("goal", "risk", "scope")
TYPED = "typed-by-hand"
SAID = re.compile(r"said-\w+")
KINDS = {"meeting": "meetings", "document": "documents", "research": "research_sessions"}
wrong = 0


def say(what, right):
    global wrong
    wrong += not right
    print("ok    " if right else "WRONG ", what, flush=True)


class Recorder(BaseHTTPRequestHandler):
    """The stand-in AI service: keeps each request and puts the code words it was sent in every part of its answer."""

    def do_POST(self):
        text = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
        self.server.sent.append(text)
        if self.server.during:
            asyncio.run_coroutine_threadsafe(self.server.during.pop()(), self.server.loop).result(30)
        words = " ".join(sorted(set(WORD.findall(text)))) or "nothing"
        repeated = " ".join(f"repeating-{said}" for said in sorted(set(SAID.findall(text))))
        questions = [{"key": key, "id": key, "label": f"{key} {words}", "question": key, "group": "Main", "help": words,
                      "input_type": "textarea", "required": key == "goal"} for key in KEYS]
        sections = [{"key": "main", "heading": "Main", "body": words, "summary": words, "required": True,
                     "field_keys": list(KEYS), "fields": [{"question_key": key, "label": key, "value": "", "help": words}
                                                          for key in KEYS]}]
        answer = {"complexity": "SIMPLE", "queries": ["anything"], "prior_coverage": words, "focus_points": [words],
                  "title": f"Title {words}", "key_finding": words, "details": [{"claim": words, "source_ids": ["S1"]}],
                  "context": words, "confidence": "HIGH", "questions": questions, "sections": sections,
                  "answers": {key: f"{key}: {words}" for key in KEYS}, "organization_context": words,
                  "organization_context_summary": words, "task_understanding": words, "known_facts": [words],
                  "deliverable_requirements": [words], "template_draft": {"sections": sections},
                  "assistant_message": f"Changed. {words} {repeated}", "tools": ["documents", "research", "reason"],
                  "answer": f"New answer: {words}", "message": f"Done. {words} {repeated}"}
        data = json.dumps({"content": json.dumps(answer), "provider": "stand-in", "model": "stand-in"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


def without_vectors(asyncpg):
    """Not every PostgreSQL has the vector extension, and the app also searches without it: leave it out here."""
    class Connection(asyncpg.Connection):
        async def execute(self, query, *args, **options):
            if "CREATE EXTENSION" in query:
                return ""
            return await super().execute(query.replace("vector(384)", "text"), *args, **options)
    create = asyncpg.create_pool
    asyncpg.create_pool = lambda *args, **options: create(*args, connection_class=Connection, **options)


def stand_ins(main, generate):
    """No web search, no web page, no storage."""
    async def sources(*_, **__):
        return [{"id": "S1", "title": "A page", "url": "https://example.com", "domain": "example.com",
                 "content": "Nothing of anybody's.", "snippet": "Nothing of anybody's."}]

    async def nothing(*_, **__):
        return None

    async def branding(url, *_, **__):
        return {"website_url": url, "brand_name": "Example"}

    @contextlib.asynccontextmanager
    async def storage():
        yield types.SimpleNamespace(put_object=nothing, delete_object=nothing)

    main._collect_research_sources = sources
    main._fetch_logo_bytes = nothing
    main._get_minio_client = storage
    generate._extract_branding_from_website = branding


class App:
    """The running app, the database behind it and the stand-in AI service."""

    def __init__(self, main, client, sign, recorder):
        self.main, self.client, self.sign, self.recorder = main, client, sign, recorder
        self.pool = main.app.state.db_pool

    async def ask(self, person, method, path, body=None):
        """Give the status, the answer as text and everything sent to the AI service meanwhile."""
        start = len(self.recorder.sent)
        answer = await self.client.request(method, path, json=body, timeout=120, headers={
            "X-User-Id": person, "X-User-Sig": self.sign(person)})
        return answer.status_code, answer.text, "\n".join(self.recorder.sent[start:])

    async def sql(self, query, *args):
        async with self.pool.acquire() as conn:
            return await conn.fetchval(query, *args)

    async def workspace(self, owner, member=None):
        number = await self.sql("INSERT INTO workspaces (name, user_id) VALUES ('W', $1) RETURNING id", owner)
        if member:
            await self.sql("INSERT INTO workspace_shares (workspace_id, user_id) VALUES ($1, $2)", number, member)
        return number

    async def items(self, workspace, owner, kind_of_word):
        """One meeting, one document and one research, each with its own word: kind -> (number, word)."""
        made = {}
        for kind in KINDS:
            word = f"{kind_of_word}-{kind}-{uuid.uuid4().hex[:8]}"
            if kind == "meeting":
                number = await self.sql(
                    "INSERT INTO meetings (title, summary, transcript, workspace_id, user_id)"
                    " VALUES ($1, $1, $1, $2, $3) RETURNING id", word, workspace, owner)
            elif kind == "document":
                number = await self.sql(
                    "INSERT INTO documents (filename, object_key, file_size, extracted_text, executive_summary, analyzed_at,"
                    " workspace_id, user_id) VALUES ($1, $1, 1, $1, $1, NOW(), $2, $3) RETURNING id",
                    word, workspace, owner)
            else:
                number = await self.sql(
                    "INSERT INTO research_sessions (workspace_id, title, topic, mode, research_type, status, summary,"
                    " content) VALUES ($1, $2, $2, 'quick', 'general', 'completed', $2, $2) RETURNING id",
                    workspace, word)
                await self.sql("UPDATE research_sessions SET built_from = jsonb_build_object('research',"
                               " jsonb_build_array(id)) WHERE id = $1", number)
            made[kind] = (number, word)
        return made


class Task:
    """A task with private picks and AI-made notes. `maker` made it; Bob asks, and after lose() he may not read them."""

    def __init__(self, app, case, kinds=tuple(KINDS)):
        self.app, self.case, self.kinds = app, case, kinds
        self.maker = "ann" if case == "picked by Ann" else "bob"

    async def make(self):
        app, case = self.app, self.case
        self.private_place = await app.workspace("ann", "bob" if case == "removed from the workspace" else None)
        self.private = await app.items(self.private_place, "ann", "private")
        self.place = await app.workspace(self.maker, "bob" if self.maker == "ann" else None)
        self.open = await app.items(self.place, self.maker, "open")
        if case == "share taken back":
            await self.regain()
        todo = await app.sql("INSERT INTO workspace_todos (workspace_id, task) VALUES ($1, 'Write it') RETURNING id",
                             self.place)
        items = await app.main._list_workspace_todo_items(self.place)
        name = next(item["id"] for item in items if str(todo) in str(item["id"]))
        task = await self.must(self.maker, "POST", "", {"todo_id": name})
        self.path = f"/{task['id']}"
        self.number = task["id"]
        picks = {f"selected_{kind}_ids": [self.open[kind][0], self.private[kind][0]] if kind in self.kinds else []
                 for kind in KINDS}
        related = [self.private["research"][0]] if "research" in self.kinds else []
        await self.must(self.maker, "PATCH", self.path, {**picks, "related_research_ids": related})
        # Researching one question adds a pick, and the app then wants the notes made again before a document.
        for step, body in (("research", {}), ("questions", None), ("question-research", {"question_key": "risk"}),
                           ("research", {}), ("questions", None),
                           ("template/refine", {"message": f"Shorter, {TYPED} request"}),
                           ("question-chat", {"question_key": "risk", "message": f"Say more, {TYPED} question"})):
            await self.must(self.maker, "POST", f"{self.path}/{step}", body)
        await self.must(self.maker, "PATCH", self.path, {"answers": {"scope": f"{TYPED} answer"}})
        self.made = await self.must(self.maker, "GET", self.path)
        for part in ("grounding_pack", "template_draft", "question_plan", "answers", "question_research",
                     "template_chat_history", "linked_research"):
            if not self.told(json.dumps(self.made[part])):
                raise SystemExit(f"FAILED: the check itself is hollow, {part} holds nothing private: {self.made[part]}")
        if self.made["review_blockers"]:
            raise SystemExit(f"FAILED: no document can be made of this task: {self.made['review_blockers']}")
        return self

    async def must(self, person, method, path, body=None):
        status, text, _ = await self.app.ask(person, method, f"/workspaces/{self.place}/generate/tasks{path}", body)
        last = text.strip().splitlines()[-1] if text.strip() else "{}"
        if status != 200 or '"error"' in last[:200] and '"result"' not in last[:200]:
            raise SystemExit(f"FAILED: {person} {method} {path or '/'} gave {status}: {text[-1500:]}")
        return json.loads(last)

    async def lose(self):
        if self.case == "share taken back":
            await self.app.sql("DELETE FROM content_shares WHERE owner_user_id = 'ann'")
        elif self.case == "removed from the workspace":
            await self.app.sql("DELETE FROM workspace_shares WHERE workspace_id = $1", self.private_place)

    async def regain(self):
        if self.case == "share taken back":
            for kind, (number, _) in self.private.items():
                await self.app.sql("INSERT INTO content_shares (content_type, content_id, owner_user_id,"
                                   " shared_with_user_id) VALUES ($1, $2, 'ann', 'bob')", kind, number)
        elif self.case == "removed from the workspace":
            await self.app.sql("INSERT INTO workspace_shares (workspace_id, user_id) VALUES ($1, 'bob')",
                               self.private_place)

    def told(self, text):
        """The private words in a text."""
        return sorted(word for _, word in self.private.values() if word in text)

    async def bob_sees(self):
        """All the ways Bob can look at the task."""
        base = f"/workspaces/{self.place}/generate/tasks"
        _, one, sent_one = await self.app.ask("bob", "GET", base + self.path)
        _, every, sent_every = await self.app.ask("bob", "GET", base)
        texts = [one, sent_one, every, sent_every]
        for run in json.loads(one).get("runs", []):
            texts += (await self.app.ask("bob", "GET", f"{base}{self.path}?run_id={run['id']}"))[1:]
        return "\n".join(texts)


CASES = ("picked by Ann", "share taken back", "removed from the workspace")
# (step, method, end of the address, what the page sends, whether something of Bob's own must be sent on)
STEPS = (
    ("open", "GET", "", None, False),
    ("questions about the research", "POST", "/research/refine", {}, True),
    ("research", "POST", "/research", {}, True),
    ("questions", "POST", "/questions", None, True),
    ("change the outline", "POST", "/template/refine", {"message": "Add a part"}, False),
    ("add a section", "POST", "/sections", {"heading": "Extra", "content": "About the extra"}, True),
    ("fill in answers", "POST", "/answers/autofill", {"overwrite": True}, False),
    ("research one question", "POST", "/question-research", {"question_key": "risk"}, False),
    ("chat about one question", "POST", "/question-chat", {"question_key": "risk", "message": "Say more"}, False),
    ("make the document", "POST", "/deliverable", {}, False),
    ("test intake", "POST", "/test-intake", None, True),
    ("brand", "POST", "/brand/refresh", {"website_url": "https://example.com"}, False),
    ("start the review again", "POST", "/reset-step", {"step": "review"}, False),
    ("start the questions again", "POST", "/reset-step", {"step": "intake"}, False),
    ("rename", "PATCH", "", {"title": "A new name"}, False),
)


async def every_step(app):
    for case in CASES:
        for step, method, end, body, own in STEPS:
            task = await Task(app, case).make()
            await task.lose()
            status, text, sent = await app.ask(
                "bob", method, f"/workspaces/{task.place}/generate/tasks{task.path}{end}", body)
            say(f"{case}, {step}: sent {len(sent)} characters, private in them: {task.told(sent) or 'none'}",
                not task.told(sent) and status < 500)
            say(f"{case}, {step}: private in the answer: {task.told(text) or 'none'}", not task.told(text))
            if own:
                say(f"{case}, {step}: what Bob may read is still sent", task.open["meeting"][1] in sent)
            seen = await task.bob_sees()
            say(f"{case}, {step}: private in the task afterwards: {task.told(seen) or 'none'}", not task.told(seen))


async def an_earlier_try(app):
    for case in CASES:
        task = await Task(app, case).make()
        await task.lose()
        run = task.made["view_run_id"]
        await task.must("bob", "POST", f"{task.path}/runs/{run}/fork")
        await task.must("bob", "PATCH", task.path, {"active_run_id": run})
        seen = await task.bob_sees()
        say(f"{case}, copy a try and go back: private: {task.told(seen) or 'none'}", not task.told(seen))
        await task.regain()
        again = await task.must(task.maker, "GET", task.path)
        copied = max(found["id"] for found in again["runs"])
        status, text, _ = await app.ask(
            task.maker, "GET", f"/workspaces/{task.place}/generate/tasks{task.path}?run_id={copied}")
        say(f"{case}, copy a try: the copy keeps its notes for who may read them", bool(task.told(text)))


async def what_stays(app):
    for case in CASES:
        task = await Task(app, case).make()
        await task.must(task.maker, "POST", f"{task.path}/answers/autofill", {"overwrite": True})
        await task.must(task.maker, "POST", f"{task.path}/deliverable", {})
        made = await task.must(task.maker, "GET", task.path)
        say(f"{case}: nothing is said to be left out before", not made.get("left_out"))
        await task.lose()
        view = await task.must("bob", "GET", task.path)
        listed = next(item for item in await task.must("bob", "GET", "") if item["id"] == task.number)
        for name, shown in (("task", view), ("list", listed)):
            left = shown.get("left_out") or {}
            say(f"{case}, {name}: says what was left out: {left}",
                left.get("meeting") == 1 and left.get("document") == 1 and left.get("research", 0) >= 1
                and left.get("notes") is True)
            say(f"{case}, {name}: the private picks are not in it", not any(
                task.private[kind][0] in shown[f"selected_{kind}_ids"] for kind in KINDS)
                and task.private["research"][0] not in shown["related_research_ids"])
            say(f"{case}, {name}: the other picks are", all(
                task.open[kind][0] in shown[f"selected_{kind}_ids"] for kind in KINDS))
        say(f"{case}: typed answers and messages stay", view["answers"].get("scope") == f"{TYPED} answer"
            and f"{TYPED} request" in json.dumps(view["template_chat_history"])
            and f"{TYPED} question" in json.dumps(view["question_research"]))
        say(f"{case}: the finished document stays", bool(made["latest_document_id"])
            and view["latest_document_id"] == made["latest_document_id"])

        # Bob's page still shows what it loaded earlier and sends all of it back, with one new answer.
        status, _, _ = await app.ask("bob", "PATCH", f"/workspaces/{task.place}/generate/tasks{task.path}", {
            "answers": {**made["answers"], "goal": f"{TYPED} goal"},
            "selected_meeting_ids": [task.open["meeting"][0]],
            "selected_document_ids": view["selected_document_ids"],
            "selected_research_ids": view["selected_research_ids"],
            "related_research_ids": view["related_research_ids"]})
        say(f"{case}, an old page saves: {status}", status == 200)
        seen = await task.bob_sees()
        say(f"{case}, an old page saves: private: {task.told(seen) or 'none'}", not task.told(seen))
        say(f"{case}, an old page saves: the new answer is kept", f"{TYPED} goal" in seen)
        await task.regain()
        back = await task.must(task.maker, "GET", task.path)
        say(f"{case}: the picks are back for who may read them", all(
            task.private[kind][0] in back[f"selected_{kind}_ids"] for kind in KINDS)
            and task.private["research"][0] in back["related_research_ids"])
        say(f"{case}: so are the notes", len(task.told(json.dumps(back["grounding_pack"]))) > 0
            and back["answers"].get("goal") == f"{TYPED} goal" and not back.get("left_out"))


async def made_again(app):
    """Bob makes the notes and the document again: without the private items, and all the way to the end."""
    for case in CASES:
        task = await Task(app, case).make()
        await task.lose()
        for step in ("research", "questions", "answers/autofill", "deliverable"):
            status, text, sent = await app.ask(
                "bob", "POST", f"/workspaces/{task.place}/generate/tasks{task.path}/{step}",
                {"overwrite": True} if step == "answers/autofill" else {})
            say(f"{case}, made again, {step}: private: {task.told(sent + text) or 'none'}, {status}",
                status == 200 and not task.told(sent + text))
            say(f"{case}, made again, {step}: what Bob may read is sent", task.open["document"][1] in sent)
        view = await task.must("bob", "GET", task.path)
        say(f"{case}, made again: new notes and a document", bool(view["grounding_pack"].get("known_facts"))
            and bool(view["template_draft"].get("sections")) and bool(view["latest_document_id"]))
        say(f"{case}, made again: the hand-typed answer is still there",
            view["answers"].get("scope") == f"{TYPED} answer")
        await task.regain()
        back = await task.must(task.maker, "GET", task.path)
        say(f"{case}, made again: the picks are still saved", all(
            task.private[kind][0] in back[f"selected_{kind}_ids"] for kind in KINDS))


async def lost_during_a_step(app):
    for case in CASES[1:]:
        for step in ("research", "questions", "template/refine", "question-chat"):
            task = await Task(app, case).make()
            app.recorder.during.append(task.lose)
            await app.ask("bob", "POST", f"/workspaces/{task.place}/generate/tasks{task.path}/{step}",
                          {"message": "Say more", "question_key": "risk"})
            seen = await task.bob_sees()
            say(f"{case} while {step} runs: private afterwards: {task.told(seen) or 'none'}",
                not app.recorder.during and not task.told(seen))
            app.recorder.during.clear()


async def pick_taken_out(app):
    """Ann takes her private items out again, but the notes were made with them."""
    task = await Task(app, CASES[0]).make()
    await task.must("ann", "PATCH", task.path, {f"selected_{kind}_ids": [] for kind in KINDS})
    await task.must("ann", "PATCH", task.path, {"related_research_ids": []})
    seen = await task.bob_sees()
    say(f"Ann takes the picks out later: private for Bob: {task.told(seen) or 'none'}", not task.told(seen))


async def todo_from_a_meeting(app):
    """A to-do is a sentence out of a meeting: a task made from it, or with it picked, closes with that meeting."""
    for case in ("the to-do it was made for", "a to-do picked in it", "a to-do picked and taken out again"):
        for lost in ("moved away", "deleted"):
            await one_todo(app, case, lost)


async def todo_in_a_task_from_before(app):
    """Tasks saved before sources were noted down: the to-dos in them still say which meeting they came from."""
    for case in ("the to-do it was made for", "a to-do picked in it"):
        for lost in ("moved away", "deleted"):
            await one_todo(app, case, lost, from_before=True)


async def todo_gone_or_moved(app):
    """When nobody can tell where a to-do is from, it is hidden. That it was typed by hand has to be certain.

    Only who started the task still sees the task and its reports, and only where the record names every meeting.
    """
    for case in ("the to-do it was made for", "a to-do picked in it"):
        for lost in UNCLEAR:
            for from_before in (False, True):
                await one_todo(app, case, lost, from_before)


UNCLEAR = ("to-do typed by hand and deleted", "to-do gone from its meeting's list", "to-do without its link to a meeting",
           "to-do moved to a private meeting")
GONE = "its to-do is no longer available"


def went_well(status, text):
    """A step that fails halfway says so in the last line of its answer."""
    return status == 200 and not text.strip().splitlines()[-1].startswith('{"error"')


async def one_todo(app, case, lost, from_before=False):
    label = f"{'task from before, ' if from_before else ''}{case}, {'' if lost in UNCLEAR else 'meeting '}{lost}"
    in_a_list = lost not in UNCLEAR or lost == "to-do gone from its meeting's list"
    home, place = await app.workspace("ann"), await app.workspace("ann", "bob")
    word = f"private-todo-{uuid.uuid4().hex[:8]}"
    meeting = await app.sql(
        "INSERT INTO meetings (title, summary, transcript, todos, workspace_id, user_id)"
        " VALUES ('A talk', 'A talk', 'A talk', $1::jsonb, $2, 'ann') RETURNING id",
        json.dumps([{"task": f"Write about {word}"}] if in_a_list else []), place)
    base = f"/workspaces/{place}/generate/tasks"

    async def must(person, method, path, body=None):
        status, text, _ = await app.ask(person, method, path, body)
        if status != 200:
            raise SystemExit(f"FAILED: {person} {method} {path} gave {status}: {text[-500:]}")
        return json.loads(text.strip().splitlines()[-1])

    if not in_a_list:
        typed = (await must("ann", "POST", f"/workspaces/{place}/todos", {"task": f"Write about {word}"}))["todo"]["id"]
        if "typed by hand" not in lost:
            await app.sql("UPDATE workspace_todos SET source_type = 'meeting', source_meeting_id = $1 WHERE id = $2",
                          meeting, int(typed.split(":")[1]))
    from_meeting = next(item["id"] for item in await must("ann", "GET", f"/workspaces/{place}/todos")
                        if word in item["task"])
    todo = from_meeting
    if case != "the to-do it was made for":
        todo = (await must("ann", "POST", f"/workspaces/{place}/todos", {"task": "Write the plan"}))["todo"]["id"]
    task = (await must("ann", "POST", base, {"todo_id": todo}))["id"]
    say(f"{label}: the to-do's meeting is picked by itself, or not at all", (await must(
        "ann", "GET", f"{base}/{task}"))["selected_meeting_ids"] == ([meeting] if todo == from_meeting and "typed by hand" not in lost else []))
    # Without the meeting itself only the to-do still says where the words are from.
    picked = [] if todo == from_meeting else [from_meeting]
    await must("ann", "PATCH", f"{base}/{task}", {"selected_meeting_ids": [], "selected_todo_ids": picked})
    for step, body in (("research", {}), ("questions", None), ("question-research", {"question_key": "risk"}),
                       ("question-chat", {"question_key": "risk", "message": "Say more"}), ("answers/autofill", {})):
        await must("ann", "POST", f"{base}/{task}/{step}", body)
    if case == "a to-do picked and taken out again":
        await must("ann", "PATCH", f"{base}/{task}", {"selected_todo_ids": []})
    if from_before:
        # Notes marked out of date are hidden from everybody anyway, and would say nothing about the to-do.
        await app.sql("UPDATE generate_task_runs SET is_stale = FALSE, stale_flags = '[]'")
        for table in ("generate_task_runs", "research_sessions"):
            await app.sql(f"ALTER TABLE {table} DROP COLUMN built_from, DROP COLUMN IF EXISTS made_by")
        await app.pool.close()
        await app.main.init_db()  # what the app does when it starts
        app.pool = app.main.app.state.db_pool
    shown = json.dumps(await must("bob", "GET", f"{base}/{task}"))
    say(f"{label}, before: Bob sees it", word in shown)
    listed = [item["id"] for item in await must("bob", "GET", f"/workspaces/{place}/research")]
    say(f"{label}, before: it has research of its own", len(listed) >= 2)
    chat = (await must("bob", "POST", f"/workspaces/{place}/chat/sessions", {}))["id"]

    if lost == "moved away":
        await app.sql("UPDATE meetings SET workspace_id = $1 WHERE id = $2", home, meeting)
    elif lost == "deleted":
        await app.sql("DELETE FROM meetings WHERE id = $1", meeting)
    elif lost == "to-do gone from its meeting's list":
        await app.sql("UPDATE meetings SET todos = '[]', action_items = '[]' WHERE id = $1", meeting)
    else:
        number = int(from_meeting.split(":")[1])
        if lost == "to-do typed by hand and deleted":
            await app.sql("DELETE FROM workspace_todos WHERE id = $1", number)
        else:
            private = None if "without" in lost else await app.sql(
                "INSERT INTO meetings (title, summary, transcript, workspace_id, user_id)"
                " VALUES ('Another', 'Another', 'Another', $1, 'ann') RETURNING id", home)
            await app.sql("UPDATE workspace_todos SET source_meeting_id = $1 WHERE id = $2", private, number)
    ann_may = lost in ("moved away", "to-do moved to a private meeting")
    only_as_maker = lost in UNCLEAR and not ann_may and not from_before
    paths = {"task list": base, "task": f"{base}/{task}", "research list": f"/workspaces/{place}/research",
             "to-dos": f"/workspaces/{place}/todos", "all chats": f"/workspaces/{place}/chat/sessions",
             "library": "/library"}
    paths.update({f"research {number}": f"/workspaces/{place}/research/{number}" for number in listed})
    if only_as_maker:
        for name in ("task list", "task", "research list", *(f"research {number}" for number in listed)):
            status, text, _ = await app.ask("ann", "GET", paths[name])
            # A task with another to-do as its title says nothing private in the list.
            if name != "task list" or case == "the to-do it was made for":
                say(f"{label}, {name}: Ann made it and still sees it, {status}", status == 200 and word in text)
            say(f"{label}, {name}: it does not say who made it", "made_by" not in text)
        for name in ("to-dos", "all chats"):
            _, text, _ = await app.ask("ann", "GET", paths[name])
            say(f"{label}, {name}, ann: {'private' if word in text else 'none'}", word not in text)
    for person in ("bob",) if ann_may else ("bob", "ann"):
        closed = person == "bob" or not only_as_maker
        for name, path in paths.items() if closed else ():
            status, text, sent = await app.ask(person, "GET", path)
            say(f"{label}, {name}, {person}: {'private' if word in text + sent else 'none'}, {status}",
                word not in text + sent and status < 500)
        kept = next((item for item in await must(person, "GET", base) if item["id"] == task), None)
        say(f"{label}, task list, {person}: the task is still listed", kept is not None)
        if case == "the to-do it was made for" and closed:
            say(f"{label}, task list, {person}: it says why its title is hidden", GONE in kept["title"])
            status, text, _ = await app.ask(person, "GET", f"{base}/{task}")
            say(f"{label}, opening it, {person}: it says why it can't, {status}", status == 404 and GONE in text)
        for step, body in (("research", {}), ("questions", None), ("answers/autofill", {"overwrite": True}),
                           ("question-chat", {"question_key": "risk", "message": "Say more"}), ("deliverable", {})):
            if step == "deliverable" and not closed:
                continue  # a finished document is open to the whole workspace, and the chat below would read it
            status, text, sent = await app.ask(person, "POST", f"{base}/{task}/{step}", body)
            if closed:
                say(f"{label}, {step}, {person}: {'private' if word in text + sent else 'none'}, {status}",
                    word not in text + sent and status < 500)
            else:
                say(f"{label}, {step}: Ann made it and can go on with it, {status}",
                    went_well(status, text))
        for name, path, body in (
            ("chat", "/v1/chat/turn", {"messages": [{"role": "user", "content": "Say more"}], "workspace_id": place,
                                       "chat_session_id": chat, "include_research_ids": listed}),
            ("live questions", f"/workspaces/{place}/live-qa", {"question": "Say more", "research_ids": listed}),
            ("research questions", f"/workspaces/{place}/research/refine", {"topic": "Write about it"}),
        ):
            _, text, sent = await app.ask(person, "POST", path, body)
            say(f"{label}, {name}, {person}: {'private' if word in text + sent else 'none'}",
                bool(sent) and word not in text + sent)
    if only_as_maker:
        now = [item["id"] for item in await must("bob", "GET", f"/workspaces/{place}/research")]
        for path in (base, f"{base}/{task}", *(f"/workspaces/{place}/research/{number}" for number in now)):
            status, text, _ = await app.ask("bob", "GET", path)
            say(f"{label}, after Ann went on with it, Bob: {'private' if word in text else 'none'}, {status}",
                word not in text and status < 500)
    if case == "a to-do picked in it":
        await must("bob", "PATCH", f"{base}/{task}", {"selected_todo_ids": [], "selected_todo_people": []})
        held = await app.sql("SELECT selected_todo_ids::text FROM generate_task_sessions WHERE id = $1", task)
        say(f"{label}: Bob saves the page, and the pick he was not shown stays saved", from_meeting in held)
    if ann_may:
        _, text, _ = await app.ask("ann", "GET", f"/workspaces/{place}/research")
        say(f"{label}: Ann, who may read the meeting, still sees it", word in text)


class Made:
    """A task Ann made for a to-do with a private word in it, in a workspace she shares with Bob."""

    def __init__(self, app, linked):
        self.app, self.linked, self.word = app, linked, f"private-todo-{uuid.uuid4().hex[:8]}"

    async def make(self, send=None):
        app = self.app
        self.place = await app.workspace("ann", "bob")
        self.meeting = await app.sql("INSERT INTO meetings (title, summary, transcript, workspace_id, user_id)"
                                     " VALUES ('A talk', 'A talk', 'A talk', $1, 'ann') RETURNING id", self.place)
        self.todo = (await self.must("ann", "POST", "/todos", {"task": f"Write about {self.word}"}))["todo"]["id"]
        if self.linked:
            await self.sql("UPDATE workspace_todos SET source_type = 'meeting', source_meeting_id = $2 WHERE id = $1",
                           int(self.todo.split(":")[1]), self.meeting)
        self.task = (await self.must("ann", "POST", "/generate/tasks", {"todo_id": self.todo, **(send or {})}))["id"]
        self.path = f"/generate/tasks/{self.task}"
        await self.must("ann", "PATCH", self.path, {"selected_meeting_ids": [], **(send or {})})
        for step in ("research", "questions"):
            await self.must("ann", "POST", f"{self.path}/{step}", {})
        return self

    async def must(self, person, method, path, body=None):
        status, text, _ = await self.app.ask(person, method, f"/workspaces/{self.place}{path}", body)
        if status != 200:
            raise SystemExit(f"FAILED: {person} {method} {path} gave {status}: {text[-500:]}")
        return json.loads(text.strip().splitlines()[-1])

    async def sql(self, query, *args):
        return await self.app.sql(query, *args)

    async def reports(self):
        return [item["id"] for item in await self.must("ann", "GET", "/research")]

    async def delete_todo(self):
        await self.sql("DELETE FROM workspace_todos WHERE id = $1", int(self.todo.split(":")[1]))

    async def delete_meeting(self):
        await self.sql("DELETE FROM meetings WHERE id = $1", self.meeting)

    async def sees(self, person):
        """Where this person still finds the word: the list, the task and each report."""
        found = []
        for path in ("/generate/tasks", self.path, *(f"/research/{number}" for number in await self.reports())):
            status, text, _ = await self.app.ask(person, "GET", f"/workspaces/{self.place}{path}")
            say(f"the maker, {path.split('/')[1]}, {person}: {status}, and not who made it",
                status < 500 and "made_by" not in text)
            found += [path] if self.word in text else []
        return found

    async def closed(self, what, people=("ann", "bob")):
        for person in people:
            found = await self.sees(person)
            say(f"the maker, {what}: {person} finds it in: {found or 'nothing'}", not found)

    async def open_to_ann(self, what):
        found = await self.sees("ann")
        say(f"the maker, {what}: ann finds it in: {found or 'nothing'}", "/generate/tasks" in found and self.path in found)


async def the_maker(app):
    """Who started a run may see it after its to-do is gone, but only with every meeting in it still open to them."""
    for linked in (True, False):
        name = "a to-do from a meeting" if linked else "a typed to-do"
        task = await Made(app, linked).make()
        await task.delete_todo()
        await task.open_to_ann(f"{name} deleted")
        await task.closed(f"{name} deleted", ("bob",))
        await task.must("ann", "POST", f"{task.path}/reset-step", {"step": "setup"})
        await task.open_to_ann(f"{name} deleted, setup started again")
        await task.closed(f"{name} deleted, setup started again", ("bob",))
        if linked:
            await task.delete_meeting()
            await task.closed(f"{name} deleted, setup started again, then the meeting deleted")

    task = await Made(app, True).make()
    await task.delete_meeting()
    await task.closed("the meeting deleted, the to-do still there")
    task = await Made(app, True).make()
    await task.must("ann", "POST", f"{task.path}/reset-step", {"step": "setup"})
    await task.delete_todo()
    await task.delete_meeting()
    await task.closed("setup started again, then the to-do and the meeting deleted")
    task = await Made(app, True).make()
    await task.delete_todo()
    await task.sql("INSERT INTO workspaces (name, user_id) VALUES ('Of Bob', 'bob')")
    await task.sql("UPDATE meetings SET user_id = 'bob', workspace_id = (SELECT max(id) FROM workspaces) WHERE id = $1",
                   task.meeting)
    await task.closed("the to-do deleted, and Ann lost the meeting")
    task = await Made(app, False).make()
    await task.delete_todo()
    for table in ("generate_task_runs", "research_sessions"):
        await task.sql(f"UPDATE {table} SET made_by = NULL")
    await task.closed("nobody noted who made it")


async def the_maker_is_not_sent(app):
    """Who made something is the person signed in when it started, whatever a page sends and whoever goes on with it."""
    async def makers(task, table):
        place = "workspace_id = $1" if table == "research_sessions" else (
            "task_id IN (SELECT id FROM generate_task_sessions WHERE workspace_id = $1)")
        return await app.sql(f"SELECT string_agg(DISTINCT COALESCE(made_by, 'nobody'), ' ') FROM {table} WHERE {place}",
                             task.place)

    task = await Made(app, False).make({"made_by": "bob"})
    say("who made it: a page can't say it is Bob", await makers(task, "generate_task_runs") == "ann"
        and await makers(task, "research_sessions") == "ann")
    await task.must("bob", "PATCH", task.path, {"title": "Bob's title", "made_by": "bob"})
    for step, body in (("question-research", {"question_key": "risk"}),
                       ("question-chat", {"question_key": "risk", "message": "Say more"}), ("research", {})):
        await task.must("bob", "POST", f"{task.path}/{step}", body)
    say("who made it: Bob goes on with the run, and it stays Ann's", await makers(task, "generate_task_runs") == "ann")
    say("who made it: so does what he researches for it", await makers(task, "research_sessions") == "ann")
    run = (await task.must("bob", "GET", task.path))["active_run_id"]
    await task.must("bob", "POST", f"{task.path}/runs/{run}/fork")
    say("who made it: a copy Bob makes stays Ann's", await makers(task, "generate_task_runs") == "ann"
        and await makers(task, "research_sessions") == "ann")
    await task.delete_todo()
    await task.closed("a copy made by Bob", ("bob",))

    task = await Made(app, False).make()
    ann_made = await task.reports()
    _, text, _ = await app.ask("bob", "POST", f"/workspaces/{task.place}/research", {
        "topic": "Bob's topic", "research_ids": ann_made, "made_by": "ann"})
    bob_made = max(await task.reports())
    say("who made it: a report Bob asks for is Bob's", bob_made not in ann_made and await app.sql(
        "SELECT made_by FROM research_sessions WHERE id = $1", bob_made) == "bob")
    record = json.dumps({"todo": [task.todo], "research": [*ann_made, bob_made]})
    await task.sql("UPDATE research_sessions SET summary = $1, built_from = $2::jsonb WHERE id = $3",
                   f"Made from {task.word}", record, bob_made)
    before = task.word in (await app.ask("bob", "GET", f"/workspaces/{task.place}/research/{bob_made}"))[1]
    say("who made it: it has the word of the to-do in it", before)
    await task.delete_todo()
    found = await task.sees("bob")
    say(f"the maker, Bob's report made from Ann's: bob finds it in: {found or 'nothing'}", found == [f"/research/{bob_made}"])
    found = await task.sees("ann")
    say(f"the maker, Bob's report made from Ann's: ann does not find it there: {found}",
        f"/research/{bob_made}" not in found and task.path in found)


async def a_task_without_its_todo(app):
    """Its maker can still copy it, start it again, finish it and delete it."""
    task = await Made(app, False).make()
    await task.delete_todo()
    run = (await task.must("ann", "GET", task.path))["active_run_id"]
    calls = [("copy it", "POST", f"/runs/{run}/fork", None), ("make the notes again", "POST", "/research", {}),
             ("make the questions again", "POST", "/questions", {}),
             ("fill in the answers", "POST", "/answers/autofill", {"overwrite": True}),
             ("make the document", "POST", "/deliverable", {"everyone_may_read": True}),
             ("delete a run", "DELETE", f"/runs/{run}", None),
             ("start it again", "POST", "/reset-step", {"step": "setup"}), ("delete it", "DELETE", "", None)]
    for name, method, end, body in calls:
        status, text, _ = await app.ask("ann", method, f"/workspaces/{task.place}{task.path}{end}", body)
        say(f"a task without its to-do, {name}: {status}", went_well(status, text))
    left = await app.sql("SELECT count(*) FROM generate_task_sessions WHERE id = $1", task.task)
    say("a task without its to-do: it is really deleted", left == 0)


async def tasks_from_before(app):
    """Tasks saved by the app as it was: they have no record of what their notes were made from.

    Research of that time does not name all its sources either. Nobody can be checked against it, so it is hidden from
    everybody, together with the notes made from it.
    """
    kept = await Task(app, CASES[0]).make()
    known = await Task(app, CASES[0], ("meeting", "document")).make()
    changed = await Task(app, CASES[0]).make()
    await changed.must("ann", "PATCH", changed.path, {f"selected_{kind}_ids": [] for kind in KINDS})
    await changed.must("ann", "PATCH", changed.path, {"related_research_ids": []})
    for table in ("generate_task_runs", "research_sessions"):
        await app.sql(f"ALTER TABLE {table} DROP COLUMN IF EXISTS built_from, DROP COLUMN IF EXISTS made_by")
    await app.sql("UPDATE research_sessions SET source_document_refs = '[{\"document_id\": 0, \"snippet\": \"x\"}]'"
                  " WHERE linked_todo_id IS NULL")  # a meeting was used, and nobody can tell which
    await app.pool.close()
    await app.main.init_db()  # what the app does when it starts
    app.pool = app.main.app.state.db_pool
    for name, task in (("as they were", kept), ("without research", known), ("with the picks taken out", changed)):
        seen = await task.bob_sees()
        say(f"tasks from before, {name}: private for Bob: {task.told(seen) or 'none'}", not task.told(seen))
    view = await known.must("ann", "GET", known.path)
    say("tasks from before, without research: Ann still has her notes", bool(known.told(json.dumps(view["grounding_pack"]))))
    _, seen, _ = await app.ask("ann", "GET", f"/workspaces/{kept.place}/generate/tasks{kept.path}")
    say("tasks from before, with older research: hidden from Ann too", not kept.told(seen))
    held = await app.sql("SELECT string_agg(grounding_pack::text, ' ') FROM generate_task_runs")
    say("tasks from before, with older research: the notes are still in the database", bool(kept.told(held)))


async def typed_lines(app):
    """What somebody typed in a chat of the task goes to the AI service only with what the same person asks next."""
    task = await Task(app, CASES[0]).make()
    await app.sql("INSERT INTO workspace_shares (workspace_id, user_id) VALUES ($1, 'bob')", task.private_place)
    path = f"/workspaces/{task.place}/generate/tasks{task.path}"
    chats = {"template/refine": (f"{TYPED} request", "Changed."), "question-chat": (f"{TYPED} question", "Done.")}
    typed_by_ann = [typed for typed, _ in chats.values()]

    async def asks(person, step, words):
        status, _, sent = await app.ask(
            person, "POST", f"{path}/{step}", {"question_key": "risk", "message": words})
        if status != 200 or words not in sent:
            raise SystemExit(f"FAILED: {person} {step} gave {status}, or the question asked now was not sent")
        return sent

    for step, (typed, answered) in chats.items():
        sent = await asks("bob", step, f"Bob one {step}")
        say(f"typed lines, {step}: Ann's line is not sent for Bob", typed not in sent)
        say(f"typed lines, {step}: nor is the reply to it", answered not in sent)
        sent = await asks("bob", step, f"Bob two {step}")
        say(f"typed lines, {step}: Bob's own earlier line is sent for him", f"Bob one {step}" in sent)
        say(f"typed lines, {step}: Ann's line still is not", typed not in sent)
        sent = await asks("ann", step, f"Ann two {step}")
        say(f"typed lines, {step}: Ann's own earlier line is sent for her", typed in sent)
        say(f"typed lines, {step}: Bob's lines are not", "Bob one" not in sent and "Bob two" not in sent)

    # The chat about a question can do research, and that research can be picked for the task.
    made = [row["id"] for row in (await task.must("bob", "GET", task.path))["available_research"]]
    await task.must("bob", "PATCH", task.path, {"selected_research_ids": made})
    for step, body in (("research", {}), ("questions", None), ("answers/autofill", {"overwrite": True}),
                       ("deliverable", {}), ("question-chat", {"question_key": "risk", "message": "Say more"}),
                       ("question-research", {"question_key": "risk"})):
        status, text, sent = await app.ask("bob", "POST", f"{path}/{step}", body)
        say(f"typed lines, {step} by Bob: its answer does not name who typed them", "asked_by" not in text)
        told = [words for words in (*typed_by_ann, "Ann two") if words in sent]
        say(f"typed lines, {step} by Bob: sent {len(sent)} characters, lines of Ann in them: {told or 'none'}",
            status == 200 and len(sent) > 0 and not told)

    for step in chats:  # researching a question starts its chat again
        await asks("ann", step, f"Ann old {step}")
    for person in ("ann", "bob"):
        _, page, _ = await app.ask(person, "GET", path)
        say(f"typed lines: {person} sees them all on the page", all(
            words in page for words in (typed_by_ann[0], "Bob one template/refine", *(f"Ann old {step}" for step in chats))))
        say(f"typed lines: the page of {person} does not get who typed them", "asked_by" not in page)

    for table, column in (("generate_task_sessions", "template_chat_history"),
                          ("generate_task_sessions", "question_research"), ("generate_task_runs", "question_research")):
        await app.sql(f"UPDATE {table} SET {column} = replace({column}::text, '\"asked_by\"', '\"earlier\"')::jsonb")
    for step in chats:
        sent = await asks("ann", step, f"Ann three {step}")
        say(f"typed lines from before, {step}: nobody knows who typed them, so they are not sent",
            not any(words in sent for words in (*typed_by_ann, "Bob one", "Bob two", "Ann two", "Ann old")))
    _, page, _ = await app.ask("ann", "GET", path)
    say("typed lines from before: still on the page", all(f"Ann old {step}" in page for step in chats))


async def replies(app):
    """A reply can repeat what somebody typed: it goes to the AI service only with what the same person asks next."""
    task = await Task(app, CASES[0]).make()
    await app.sql("INSERT INTO workspace_shares (workspace_id, user_id) VALUES ($1, 'bob')", task.private_place)
    path = f"/workspaces/{task.place}/generate/tasks{task.path}"
    chats = ("template/refine", "question-chat")

    async def asks(person, step, words):
        status, _, sent = await app.ask(
            person, "POST", f"{path}/{step}", {"question_key": "risk", "message": words})
        if status != 200 or words not in sent:
            raise SystemExit(f"FAILED: {person} {step} gave {status}, or the question asked now was not sent")
        return sent

    for step in chats:
        await asks("ann", step, "said-anns")
        say(f"replies, {step}: the reply repeats her line, or this part proves nothing",
            "repeating-said-anns" in (await app.ask("ann", "GET", path))[1])
        for person in ("ann", "bob"):
            page = (await app.ask(person, "GET", path))[1]
            say(f"replies, {step}: {person} reads it on the page", "repeating-said-anns" in page)
        sent = await asks("bob", step, "said-bobs")
        say(f"replies, {step}: for Bob the reply to Ann is not sent", "said-anns" not in sent)
        sent = await asks("bob", step, "said-more")
        say(f"replies, {step}: the reply to himself is", "repeating-said-bobs" in sent)
        say(f"replies, {step}: the one to Ann still is not", "said-anns" not in sent)
        sent = await asks("ann", step, "said-again")
        say(f"replies, {step}: for Ann the reply to herself is sent", "repeating-said-anns" in sent)
        say(f"replies, {step}: those to Bob are not", "said-bobs" not in sent and "said-more" not in sent)

    # Bob runs steps again that Ann began. Her lines and the replies to them stay hers.
    for step, body in (("research", {}), ("questions", None), ("answers/autofill", {"overwrite": True}),
                       ("deliverable", {})):
        status, _, sent = await app.ask("bob", "POST", f"{path}/{step}", body)
        say(f"replies, {step} again by Bob: sent {len(sent)} characters, nothing of Ann's chat in them",
            status == 200 and len(sent) > 0 and not any(words in sent for words in ("said-anns", "said-again")))
    for step in chats:
        sent = await asks("bob", step, "said-later")
        say(f"replies, {step} after that: nothing of Ann's is sent for Bob",
            "said-anns" not in sent and "said-again" not in sent)
        sent = await asks("ann", step, "said-last")
        say(f"replies, {step} after that: the replies to her are sent for Ann", "repeating-said-again" in sent)
    status, _, sent = await app.ask("bob", "POST", f"{path}/question-research", {"question_key": "risk"})
    say("replies, question-research again by Bob: nothing of Ann's chat is sent",
        status == 200 and len(sent) > 0 and not any(words in sent for words in ("said-anns", "said-again", "said-last")))

    for step in chats:
        await asks("ann", step, "said-before")
    for table, column in (("generate_task_sessions", "template_chat_history"),
                          ("generate_task_sessions", "question_research"), ("generate_task_runs", "question_research")):
        await app.sql(f"UPDATE {table} SET {column} = replace({column}::text, '\"asked_by\"', '\"earlier\"')::jsonb")
    for person in ("ann", "bob"):
        for step in chats:
            sent = await asks(person, step, "said-now")
            say(f"replies from before, {step}: nobody knows whom they answer, so not sent for {person}",
                "repeating-said-before" not in sent and "repeating-said-anns" not in sent)
        page = (await app.ask(person, "GET", path))[1]
        say(f"replies from before: {person} still reads them on the page", page.count("repeating-said-before") >= 2)
        say(f"replies: the page of {person} does not get whom they answer", "asked_by" not in page)

    # A page that says Ann's lines are Bob's is not believed.
    await asks("ann", "question-chat", "said-claimed")
    claimed = [{"role": role, "content": words, "asked_by": "bob"}
               for role, words in (("user", "said-claimed"), ("assistant", "repeating-said-claimed"))]
    status, _, _ = await app.ask("bob", "PATCH", path, {
        "question_research": {"risk": {"messages": claimed}}, "template_chat_history": claimed})
    for step in chats:
        sent = await asks("bob", step, "said-by-the-page")
        say(f"replies, {step}: a page can't say that a line of Ann is Bob's, gave {status}",
            status == 200 and "said-claimed" not in sent)
    page = (await app.ask("bob", "GET", path))[1]
    say("replies: the page still shows the line it sent, or this proves nothing", "repeating-said-claimed" in page)


async def looked_up_by_number(app):
    """The look-ups themselves: for nobody, for Bob and for Ann."""
    from services.chat_svc import retrieve_research_evidence

    task = await Task(app, CASES[0]).make()
    meeting, document, research = (task.private[kind][0] for kind in KINDS)

    async def look():
        found = {
            "context": lambda: app.main._build_generation_context(
                task.place, [meeting], [meeting], [document], [research]),
            "research, main": lambda: app.main._retrieve_research_evidence(task.private_place, [research], "x"),
            "research, chat": lambda: retrieve_research_evidence(app.pool, task.private_place, [research], "x"),
            "saved task": lambda: app.main._get_generate_task_session(task.place, task.number),
        }
        told = {}
        for name, call in found.items():
            try:
                told[name] = task.told(json.dumps(await call(), default=str))
            except Exception as why:  # refusing is fine; what counts is that nothing is given
                told[name] = task.told(str(why))
        return told

    app.main.app.add_api_route("/acceptance-look", look, methods=["GET"])
    # In a context of its own, or it would still hold whoever made the task above.
    nobody = await asyncio.create_task(look(), context=contextvars.Context())
    for who, told in (("nobody known", nobody),
                      ("Bob", json.loads((await app.ask("bob", "GET", "/acceptance-look"))[1]))):
        for name, words in told.items():
            say(f"looked up by number, {name}, {who}: private: {words or 'none'}", not words)
    for name, words in json.loads((await app.ask("ann", "GET", "/acceptance-look"))[1]).items():
        say(f"looked up by number, {name}, Ann: finds her own", bool(words))


async def run(folder, database):
    os.environ.update(DATABASE_URL=database, SESSION_SECRET_KEY="only-for-this-check", MINIO_ACCESS_KEY="local",
                      MINIO_SECRET_KEY="local", PIPER_MODEL_PATH="/nonexistent", FASTEMBED_CACHE_PATH=str(folder))
    for name in ("MINIO_ENDPOINT", "KEYCLOAK_URL", "WHISPER_URL", "PIPER_TTS_URL"):
        os.environ[name] = "127.0.0.1:9" if name == "MINIO_ENDPOINT" else "http://127.0.0.1:9"
    recorder = ThreadingHTTPServer(("127.0.0.1", 0), Recorder)
    recorder.sent, recorder.during, recorder.loop = [], [], asyncio.get_running_loop()
    threading.Thread(target=recorder.serve_forever, daemon=True).start()
    os.environ["LLM_RUNNER_URL"] = f"http://127.0.0.1:{recorder.server_port}"
    sys.modules["fastembed"] = types.ModuleType("fastembed")  # no search model: the app searches by words
    sys.path.insert(0, str(ROOT))
    import asyncpg
    import httpx
    without_vectors(asyncpg)
    ssl.SSLContext.load_verify_locations = lambda *_, **__: None  # slow, and no address here is https
    import main_live
    from middleware import _sign_user_id
    from routers import generate
    logging.disable(logging.CRITICAL)
    stand_ins(main_live, generate)
    await main_live.init_db()
    main_live.app.state.llm_runner_service = main_live.create_llm_runner_service(os.environ["LLM_RUNNER_URL"])
    main_live.app.state.minio_client = None
    client = httpx.AsyncClient(transport=httpx.ASGITransport(main_live.app), base_url="http://app")
    app = App(main_live, client, _sign_user_id, recorder)
    await app.sql("ALTER SYSTEM SET synchronous_commit = off")  # faster; this database is thrown away
    await app.sql("SELECT pg_reload_conf()")
    for person in ("ann", "bob"):
        await app.sql("INSERT INTO users (id, email, name) VALUES ($1, $1 || '@example.com', $1)", person)
    only = sys.argv[1:]
    for part in (every_step, an_earlier_try, what_stays, made_again, lost_during_a_step, pick_taken_out,
                 looked_up_by_number, typed_lines, replies, the_maker, the_maker_is_not_sent, a_task_without_its_todo,
                 todo_from_a_meeting, todo_in_a_task_from_before, todo_gone_or_moved,
                 tasks_from_before):
        if not only or part.__name__ in only:
            await part(app)
    recorder.shutdown()


def main():
    import pgserver
    folder = Path(tempfile.mkdtemp())
    database = pgserver.get_server(folder / "pg")
    try:
        asyncio.run(run(folder, database.get_uri()))
    finally:
        database.cleanup()
        shutil.rmtree(folder, ignore_errors=True)
    print(f"FAILED: {wrong} wrong" if wrong else "PASSED: a saved task uses only what the person asking may read")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
