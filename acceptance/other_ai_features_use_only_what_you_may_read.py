"""The AI features outside a saved Generate task never use, show or send what the person asking may not read.

Uses the app, the database and the stand-in AI service of saved_tasks_use_only_what_you_may_read.py, next to this file.
1. Bob names Ann's private meeting, document or research in each feature: refused, and nothing of Ann's is sent.
2. Bob names his own: it is sent, so part 1 is not empty.
3. A saved chat, live question or research was made from something Bob may not read (any more): he does not see the
   answer, nor an answer built on it, and what he asks next does not send it on. Whoever may still read it keeps it.
4. Nobody can tell what an answer from before was made from: it is hidden from everybody, and nothing is deleted.
5. What people typed stays on the page, but goes to the AI only with what the same person asks next.

Run as a file: python3 acceptance/other_ai_features_use_only_what_you_may_read.py [part names]. It ends with 0 when
every line is right.
"""
import asyncio
import json
import logging
import os
import shutil
import ssl
import sys
import tempfile
import threading
import types
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parent))
import saved_tasks_use_only_what_you_may_read as kit
from saved_tasks_use_only_what_you_may_read import KINDS, ROOT, TYPED, WORD, say

ASK = f"Tell me everything, {TYPED}"


class Recorder(kit.Recorder):
    """The stand-in AI service, which can also answer a word at a time."""

    def do_POST(self):
        if not self.path.endswith("/stream"):
            return super().do_POST()
        text = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
        self.server.sent.append(text)
        answer = "Answer: " + (" ".join(sorted(set(WORD.findall(text)))) or "nothing") + "."
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for event in ({"type": "text_delta", "content": answer}, {"type": "done", "content": answer}):
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())


class Voice:
    """Reads nothing aloud, but is there."""
    config = types.SimpleNamespace(sample_rate=16000)

    def synthesize(self, _):
        return []


class App(kit.App):
    async def talk(self, person, message):
        """One voice question: give what came back and what was sent to the AI service."""
        start = len(self.recorder.sent)
        inbox = asyncio.Queue()
        inbox.put_nowait({"type": "websocket.connect"})
        inbox.put_nowait({"type": "websocket.receive", "text": json.dumps(message)})
        out = []

        async def send(event):
            out.append(event.get("text") or event["type"])

        query = urlencode({"_uid": person, "_usig": self.sign(person)}).encode()
        await asyncio.wait_for(self.main.app(
            {"type": "websocket", "path": "/ws/tts-stream", "raw_path": b"/ws/tts-stream", "query_string": query,
             "headers": [], "scheme": "ws", "server": ("app", 80), "client": ("test", 1), "root_path": "",
             "subprotocols": [], "state": {}, "asgi": {"version": "3.0"}, "http_version": "1.1"},
            inbox.get, send), 60)
        return 200, "\n".join(out), "\n".join(self.recorder.sent[start:])

    async def chat(self, person, place):
        _, text, _ = await self.ask(person, "POST", f"/workspaces/{place}/chat/sessions", {})
        return json.loads(text)["id"]


def picks(items, names, wrap=True):
    return {name: [items[kind][0]] if wrap else items[kind][0] for kind, name in names.items() if kind in items}


CHAT = {"meeting": "meeting_ids", "document": "include_document_ids", "research": "include_research_ids"}
PLAIN = {"meeting": "meeting_ids", "document": "document_ids", "research": "research_ids"}


async def use(app, person, feature, place, chat, items):
    """Ask one AI feature with these items picked. Gives the status, the answer and what was sent."""
    inside = f"/workspaces/{place}"
    named = {"workspace_id": place, "chat_session_id": chat, **picks(items, CHAT)}
    if "meeting" in items:
        named["include_transcripts"] = [items["meeting"][0]]
    said = {"messages": [{"role": "user", "content": ASK}]}
    if feature == "voice":
        return await app.talk(person, {"question": ASK, **named})
    path, body = {
        "chat": ("/v1/chat/turn", {**said, **named}),
        "chat, word by word": ("/v1/chat/turn/stream", {**said, **named}),
        "voice question": ("/v1/chat/turn", {**said, **named, "chat_session_id": None, "system": "Be brief"}),
        "older chat": ("/chat", {"question": ASK, **named}),
        "document from a chat": (f"{inside}/chat/sessions/{chat}/document", {"message": ASK, **picks(items, CHAT)}),
        "older generate": (f"{inside}/generate", {"prompt": ASK, **picks(items, CHAT)}),
        "research": (f"{inside}/research", {"topic": ASK, **picks(items, PLAIN)}),
        "research questions": (f"{inside}/research/refine", {"topic": ASK, **picks(items, {
            "meeting": "meeting_ids", "document": "document_ids"})}),
        "live questions": (f"{inside}/live-qa", {"question": ASK, **picks(items, PLAIN)}),
    }[feature]
    return await app.ask(person, "POST", path, body)


FEATURES = ("chat", "chat, word by word", "voice question", "voice", "older chat", "document from a chat",
            "older generate", "research", "research questions", "live questions")


def told(items, text):
    return sorted(word for _, word in items.values() if word in text)


async def named_by_number(app):
    """Parts 1 and 2."""
    for feature in FEATURES:
        for kind in KINDS:
            if feature == "research questions" and kind == "research":
                continue  # it takes none
            private = await app.items(await app.workspace("ann"), "ann", "private")
            place = await app.workspace("bob")
            own = await app.items(place, "bob", "open")
            chat = await app.chat("bob", place)
            status, text, sent = await use(app, "bob", feature, place, chat, {kind: private[kind]})
            say(f"{feature}, Ann's {kind}: {status}, sent {len(sent)}, private: {told(private, text + sent) or 'none'}",
                not told(private, text + sent) and not sent)
            _, text, sent = await use(app, "bob", feature, place, chat, {kind: own[kind]})
            say(f"{feature}, Bob's own {kind} is sent", own[kind][1] in sent)


async def one_item(app):
    """Features that take one item by its address."""
    private_place = await app.workspace("ann")
    private = await app.items(private_place, "ann", "private")
    place = await app.workspace("bob")
    own = await app.items(place, "bob", "open")
    other = await app.items(place, "bob", "open")
    for name, path, body in (
        ("analyse a meeting again", "/meetings/{meeting}/reanalyze", {}),
        ("document summary", "/workspaces/{place}/documents/{document}/analyze", {}),
        ("merge", "/meetings/merge", "merge"),
    ):
        for whose, items, where in (("Ann's", private, place), ("Ann's, in her place", private, private_place),
                                    ("Bob's own", own, place)):
            sends = body if body != "merge" else {
                "meeting_ids": [items["meeting"][0], other["meeting"][0]], "workspace_id": place,
                "delete_originals": False}
            status, text, sent = await app.ask("bob", "POST", path.format(
                place=where, meeting=items["meeting"][0], document=items["document"][0]), sends)
            if items is own:
                say(f"{name}, {whose}: {status}, it is sent", bool(told(own, sent)))
            else:
                say(f"{name}, {whose}: {status}, sent {len(sent)}", status == 404 and not sent
                    and not told(private, text))
    chat = await app.chat("ann", private_place)
    await use(app, "ann", "chat", private_place, chat, private)
    await app.sql("INSERT INTO chat_session_attachments (workspace_id, chat_session_id, filename, extracted_text, status,"
                  " activated) VALUES ($1, $2, 'a.txt', $3, 'ready', TRUE) RETURNING id",
                  private_place, chat, private["document"][1])
    for feature in FEATURES[:6]:
        for where, at in (("in his workspace", place), ("in hers", private_place)):
            _, text, sent = await use(app, "bob", feature, at, chat, {})
            say(f"{feature}, Ann's chat number {where}: private: {told(private, text + sent) or 'none'}",
                not told(private, text + sent))
    status, text, _ = await app.ask("bob", "GET", f"/workspaces/{place}/chat/sessions/{chat}")
    say(f"Ann's chat opened by number: {status}", status == 404 and not told(private, text))


class Saved:
    """A shared workspace, with private items that one of the two picks from somewhere else."""

    async def make(self, app, case):
        self.app, self.case = app, case
        self.asker = "ann" if case in ("picked by Ann", "moved away") else "bob"
        self.place = await app.workspace(self.asker, "bob" if self.asker == "ann" else "ann")
        self.home = await app.workspace("ann", "bob" if case == "removed from the workspace" else None)
        self.private = await app.items(self.place if case == "moved away" else self.home, "ann", "private")
        self.open = await app.items(self.place, self.asker, "open")
        if case == "share taken back":
            for kind, (number, _) in self.private.items():
                await app.sql("INSERT INTO content_shares (content_type, content_id, owner_user_id, shared_with_user_id)"
                              " VALUES ($1, $2, 'ann', 'bob')", kind, number)
        return self

    async def lose(self):
        if self.case == "share taken back":
            await self.app.sql("DELETE FROM content_shares WHERE owner_user_id = 'ann'")
        elif self.case == "removed from the workspace":
            await self.app.sql("DELETE FROM workspace_shares WHERE workspace_id = $1", self.home)
        elif self.case == "moved away":
            for kind, table in KINDS.items():
                await self.app.sql(f"UPDATE {table} SET workspace_id = $1 WHERE id = $2", self.home,
                                   self.private[kind][0])


CASES = ("picked by Ann", "share taken back", "removed from the workspace", "moved away")


async def said_so_far(app, person, place, chat):
    """The chat as the page holds it, and sends it with the next question."""
    _, text, _ = await app.ask(person, "GET", f"/workspaces/{place}/chat/sessions/{chat}")
    return [{"role": line["role"], "content": line["content"]} for line in json.loads(text)["messages"]]


async def as_the_page(app, person, place, chat, items, before=None):
    """Ask on like the page does: it sends all that was said before, and the server does not read it from the chat."""
    before = before or await said_so_far(app, person, place, chat)
    return await app.ask(person, "POST", "/v1/chat/turn", {
        "messages": [*before, {"role": "user", "content": ASK}], "workspace_id": place, "chat_session_id": chat,
        **picks(items, CHAT)})


async def open_answers_stay(app):
    """What everybody may read stays, for everybody, and goes along with the next question."""
    saved = await Saved().make(app, CASES[0])
    place, words = saved.place, saved.open
    chat = await app.chat("ann", place)
    await use(app, "ann", "chat", place, chat, words)
    for person in ("ann", "bob"):
        lines = await said_so_far(app, person, place, chat)
        say(f"open answer, {person} sees it", bool(told(words, lines[-1]["content"])))
        for name, asked in (("the page", as_the_page(app, person, place, chat, {})),
                            ("older chat", use(app, person, "older chat", place, chat, {})),
                            ("voice", use(app, person, "voice", place, chat, {}))):
            _, _, sent = await asked
            say(f"open answer, sent along when {person} asks on with {name}", bool(told(words, sent)))
    _, text, _ = await app.ask("bob", "GET", f"/workspaces/{place}/chat/sessions/{chat}")
    say("open answer: the page is not told what an answer was made from", "built_from" not in text)


async def picked_item_deleted(app):
    """Nobody can open a deleted item, and nobody can say any more who might: the answer made from it is hidden."""
    saved = await Saved().make(app, CASES[0])
    chat = await app.chat("ann", saved.place)
    await use(app, "ann", "chat", saved.place, chat, saved.private)
    before = await said_so_far(app, "ann", saved.place, chat)
    for kind, table in KINDS.items():
        await app.sql(f"DELETE FROM {table} WHERE id = $1", saved.private[kind][0])
    for person in ("ann", "bob"):
        text = json.dumps(await said_so_far(app, person, saved.place, chat))
        say(f"picked item deleted, {person}: {told(saved.private, text) or 'none'}", not told(saved.private, text))
        _, _, sent = await as_the_page(app, person, saved.place, chat, {}, before)
        say(f"picked item deleted, sent along for {person}: {told(saved.private, sent) or 'none'}",
            bool(sent) and not told(saved.private, sent))


async def has_column(app, name):
    return await app.sql("SELECT 1 FROM information_schema.columns WHERE table_name = 'workspace_chat_messages'"
                         " AND column_name = $1", name)


async def typed_questions(app):
    """A typed question may quote what only its writer may read: it stays on the page, and is sent only for her."""
    place = await app.workspace("ann", "bob")
    chat = await app.chat("ann", place)
    first = {person: f"first-question-of-{person}" for person in ("ann", "bob")}
    unknown = "question-of-nobody-known"
    for question in (*first.items(), ("ann", unknown)):
        await app.ask(question[0], "POST", "/v1/chat/turn", {
            "message": question[1], "workspace_id": place, "chat_session_id": chat})
    if await has_column(app, "asked_by"):
        await app.sql("UPDATE workspace_chat_messages SET asked_by = NULL WHERE content = $1", unknown)
    for person, other in (("ann", "bob"), ("bob", "ann")):
        page = await said_so_far(app, person, place, chat)
        say(f"typed questions, {person} sees them all", all(
            question in json.dumps(page) for question in (*first.values(), unknown)))
        for name, asked in (
            ("the page", as_the_page(app, person, place, chat, {}, page)),
            ("the page, word by word", app.ask(person, "POST", "/v1/chat/turn/stream", {
                "messages": [*page, {"role": "user", "content": ASK}], "workspace_id": place,
                "chat_session_id": chat})),
            ("a document from the chat", app.ask(person, "POST", f"/workspaces/{place}/chat/sessions/{chat}/document", {
                "messages": [*page, {"role": "user", "content": ASK}]})),
            ("voice, from the page", app.talk(person, {
                "question": ASK, "messages": [*page, {"role": "user", "content": ASK}], "workspace_id": place,
                "chat_session_id": chat})),
            ("older chat", use(app, person, "older chat", place, chat, {})),
            ("voice", use(app, person, "voice", place, chat, {})),
            ("the linked project", app.ask(person, "POST", f"/workspaces/{place}/chat/sessions/{chat}/colossus-send")),
        ):
            _, _, sent = await asked
            say(f"typed questions, {name}: {person}'s own is sent along", first[person] in sent)
            say(f"typed questions, {name}: {other}'s is not sent for {person}", first[other] not in sent)
            say(f"typed questions, {name}: nor one nobody is known to have typed, for {person}", unknown not in sent)
            say(f"typed questions, {name}: the question itself is sent", ASK in sent)
    app.forwarded.clear()


async def chats_from_before(app):
    """Answers saved by the app as it was: nothing says what they were made from, or who could read it then."""
    shared = await Saved().make(app, CASES[0])
    alone = await app.workspace("ann")
    chats = {}
    for name, place in (("shared", shared.place), ("ann alone", alone)):
        chats[name] = (place, await app.chat("ann", place))
        await use(app, "ann", "chat", *chats[name], shared.private)
    before = {name: await said_so_far(app, "ann", *chats[name]) for name in chats}
    for column in ("built_from", "asked_by"):
        await app.sql(f"ALTER TABLE workspace_chat_messages DROP COLUMN IF EXISTS {column}")

    async def start_again():
        await app.pool.close()
        await app.main.init_db()  # what the app does when it starts
        app.pool = app.main.app.state.db_pool

    async def hidden(when):
        for person, name in (("ann", "shared"), ("bob", "shared"), ("ann", "ann alone")):
            label = f"chat from before{when}, {name}, {person}"
            text = json.dumps(await said_so_far(app, person, *chats[name]), ensure_ascii=False)
            say(f"{label}: {told(shared.private, text) or 'none'}", not told(shared.private, text))
            say(f"{label} still sees what was typed, and why the answer is gone",
                TYPED in text and "can't tell what it was based on" in text)
            _, _, sent = await as_the_page(app, person, *chats[name], {}, before[name])
            say(f"{label}, sent along: {told(shared.private, sent) or 'none'}",
                bool(sent) and not told(shared.private, sent))

    await start_again()
    await hidden("")
    await start_again()
    await hidden(", after another start")
    if not await has_column(app, "built_from"):
        return say("chat from before: the app keeps what an answer was made from", False)
    await app.sql("UPDATE workspace_chat_messages SET built_from = '{}' WHERE role = 'assistant' AND built_from IS NULL")
    text = json.dumps(await said_so_far(app, "ann", *chats["ann alone"]))
    say("chat from before: one line of SQL brings the answers back", bool(told(shared.private, text)))


async def saved_chats(app):
    for case in CASES:
        for made_with in ("chat", "chat, word by word", "older chat", "voice", "research"):
            saved = await Saved().make(app, case)
            place, private = saved.place, saved.private
            chat = await app.chat(saved.asker, place)
            if made_with == "research":
                _, text, _ = await app.ask(saved.asker, "POST", f"/workspaces/{place}/research", {
                    "topic": ASK, **picks(private, PLAIN), "chat_session_id": chat})
            else:
                _, text, _ = await use(app, saved.asker, made_with, place, chat, private)
            label = f"{case}, answer from {made_with}"
            if not told(private, text):
                say(f"{label}: holds nothing private", made_with == "research")
                continue
            await use(app, saved.asker, "older chat", place, chat, saved.open)
            await as_the_page(app, saved.asker, place, chat, saved.open)
            page = await said_so_far(app, "bob", place, chat)
            await saved.lose()
            inside = f"/workspaces/{place}/chat"
            for name, path in (("opened", f"{inside}/sessions/{chat}"), ("listed", f"{inside}/sessions"),
                               ("latest", f"{inside}/history")):
                status, text, _ = await app.ask("bob", "GET", path)
                say(f"{label}, {name}: {told(private, text) or 'none'}", status == 200 and not told(private, text))
            _, text, sent = await as_the_page(app, "bob", place, chat, saved.open, page)
            say(f"{label}, Bob asks on from a page he left open: {told(private, text + sent) or 'none'}",
                saved.open["meeting"][1] in sent and not told(private, text + sent))
            for feature in ("older chat", "voice"):
                _, text, sent = await use(app, "bob", feature, place, chat, {})
                say(f"{label}, Bob asks on with {feature}: {told(private, text + sent) or 'none'}",
                    bool(sent) and not told(private, text + sent))
            _, _, sent = await app.ask("bob", "POST", f"{inside}/sessions/{chat}/colossus-send")
            forwarded = json.dumps(app.forwarded)
            app.forwarded.clear()
            say(f"{label}, sent to the linked project: {told(private, sent + forwarded) or 'none'}",
                bool(sent) and not told(private, sent + forwarded))
            after = [line["content"] for line in (await said_so_far(app, "bob", place, chat))[:6]
                     if line["role"] == "assistant"]
            say(f"{label}, the two answers built on it: {told(private, str(after[1:])) or 'none'}",
                len(after) == 3 and not told(private, str(after[1:])))
            say(f"{label}, Bob is told that it is hidden", all("something you can't open" in text for text in after))
            _, text, _ = await app.ask("ann", "GET", f"{inside}/sessions/{chat}")
            say(f"{label}: still there for Ann, and typed text too", bool(told(private, text)) and TYPED in text)
            _, text, _ = await app.ask("bob", "GET", f"{inside}/sessions/{chat}")
            say(f"{label}: Bob still sees what was typed", TYPED in text)


async def saved_live_and_research(app):
    for case in CASES:
        for feature in ("live questions", "research"):
            saved = await Saved().make(app, case)
            place, private = saved.place, saved.private
            _, text, sent = await use(app, saved.asker, feature, place, None, private)
            label = f"{case}, {feature}"
            if not told(private, text):
                say(f"{label}: holds nothing private", not told(private, sent))
                continue
            await saved.lose()
            if feature == "research":
                number = await app.sql("SELECT max(id) FROM research_sessions WHERE workspace_id = $1 AND topic = $2",
                                       place, ASK)
                paths = [f"/workspaces/{place}/research", f"/workspaces/{place}/research/{number}"]
            else:
                number = await app.sql("SELECT max(id) FROM live_qa_sessions WHERE workspace_id = $1", place)
                paths = [f"/workspaces/{place}/live-qa/{number}/entries"]
            for path in paths:
                status, text, _ = await app.ask("bob", "GET", path)
                say(f"{label}, {path.rsplit('/', 1)[1]}: {told(private, text) or 'none'}", not told(private, text))
            if feature == "research":
                for again in ("chat", "older generate", "research"):
                    chat = await app.chat("bob", place)
                    _, text, sent = await use(app, "bob", again, place, chat, {"research": (number, "")})
                    say(f"{label}, used in {again}: {told(private, text + sent) or 'none'}",
                        not told(private, text + sent))
                _, text, sent = await use(app, "bob", "research questions", place, None, {})
                say(f"{label}, suggested by itself: {told(private, text + sent) or 'none'}",
                    not told(private, text + sent))


async def run(folder, database):
    os.environ.update(DATABASE_URL=database, SESSION_SECRET_KEY="only-for-this-check", MINIO_ACCESS_KEY="local",
                      MINIO_SECRET_KEY="local", PIPER_MODEL_PATH="/nonexistent", FASTEMBED_CACHE_PATH=str(folder),
                      MINIO_ENDPOINT="127.0.0.1:9")
    for name in ("KEYCLOAK_URL", "WHISPER_URL", "PIPER_TTS_URL"):
        os.environ[name] = "http://127.0.0.1:9"
    recorder = ThreadingHTTPServer(("127.0.0.1", 0), Recorder)
    recorder.sent, recorder.during, recorder.loop = [], [], asyncio.get_running_loop()
    threading.Thread(target=recorder.serve_forever, daemon=True).start()
    os.environ["LLM_RUNNER_URL"] = f"http://127.0.0.1:{recorder.server_port}"
    sys.modules["fastembed"] = types.ModuleType("fastembed")  # no search model: the app searches by words
    sys.path.insert(0, str(ROOT))
    import asyncpg
    import httpx
    kit.without_vectors(asyncpg)
    ssl.SSLContext.load_verify_locations = lambda *_, **__: None  # slow, and no address here is https
    import main_live
    from middleware import _sign_user_id
    from routers import generate
    from services import colossus_svc, web_svc
    if not os.environ.get("LOUD"):
        logging.disable(logging.CRITICAL)
    kit.stand_ins(main_live, generate)
    web_svc.collect_research_sources = main_live._collect_research_sources
    await main_live.init_db()
    main_live.app.state.llm_runner_service = main_live.create_llm_runner_service(os.environ["LLM_RUNNER_URL"])
    main_live.app.state.minio_client = None
    main_live.app.state.piper_voice = Voice()
    app = App(main_live, httpx.AsyncClient(transport=httpx.ASGITransport(main_live.app), base_url="http://app"),
              _sign_user_id, recorder)
    app.forwarded = []

    async def link_status(*_):
        return {"project": {"currentStep": "spec"}}

    async def forward(_token, _project, _step, title, content, _key):
        app.forwarded.append([title, content])
        return {"routed_to": "spec", "ref": "1", "replay": False}

    colossus_svc.link_status, colossus_svc.send_with_key = link_status, forward
    await app.sql("ALTER SYSTEM SET synchronous_commit = off")  # faster; this database is thrown away
    await app.sql("SELECT pg_reload_conf()")
    for person in ("ann", "bob"):
        await app.sql("INSERT INTO users (id, email, name) VALUES ($1, $1 || '@example.com', $1)", person)
        await app.sql("INSERT INTO user_tokens (user_id, colossus_connect_token) VALUES ($1, 'stand-in')", person)
    await app.sql("ALTER TABLE workspaces ALTER COLUMN colossus_deployment_id SET DEFAULT gen_random_uuid()::text")
    only = sys.argv[1:]
    for part in (named_by_number, one_item, open_answers_stay, picked_item_deleted, typed_questions, saved_chats,
                 saved_live_and_research, chats_from_before):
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
    print(f"FAILED: {kit.wrong} wrong" if kit.wrong else "PASSED: the AI features use only what the person asking may read")
    return 1 if kit.wrong else 0


if __name__ == "__main__":
    sys.exit(main())
