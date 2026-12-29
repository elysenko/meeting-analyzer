"""The AI features outside a saved Generate task never use, show or send what the person asking may not read.

Uses the app, the database and the stand-in AI service of saved_tasks_use_only_what_you_may_read.py, next to this file.
1. Bob names Ann's private meeting, document or research in each feature: refused, and nothing of Ann's is sent.
2. Bob names his own: it is sent, so part 1 is not empty.
3. A saved chat, live question or research was made from something Bob may not read (any more): he does not see the
   answer, nor an answer built on it, and what he asks next does not send it on. Whoever may still read it keeps it.
4. Nobody can tell what an answer from before was made from: it is hidden from everybody, and nothing is deleted.
   Older research that was provably made from the web alone stays.
5. What people typed stays on the page, but goes to the AI only with what the same person asks next.
6. Research and live answers follow 3 and 4. A live answer that also used words just spoken is for the person who asked.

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
import uuid
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parent))
import saved_tasks_use_only_what_you_may_read as kit
from saved_tasks_use_only_what_you_may_read import KINDS, ROOT, SAID, TYPED, WORD, say

ASK = f"Tell me everything, {TYPED}"


class Recorder(kit.Recorder):
    """The stand-in AI service, which can also answer a word at a time."""

    def do_POST(self):
        if not self.path.endswith("/stream"):
            return super().do_POST()
        text = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
        self.server.sent.append(text)
        repeated = [f"repeating-{said}" for said in sorted(set(SAID.findall(text)))]
        answer = "Answer: " + (" ".join([*sorted(set(WORD.findall(text))), *repeated]) or "nothing") + "."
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
            if feature == kind == "research":
                continue  # earlier_research_is_used asks this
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


MOVED = "moved away"
CASES = ("picked by Ann", "share taken back", "removed from the workspace", MOVED)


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
    """What everybody may read stays, for everybody. It goes along only with what the person it answered asks next."""
    saved = await Saved().make(app, CASES[0])
    place, words = saved.place, saved.open
    picked = {kind: words[kind] for kind in ("meeting", "research")}  # every question lists the workspace's documents
    chat = await app.chat("ann", place)
    await use(app, "ann", "chat", place, chat, words)
    for person in ("ann", "bob"):
        lines = await said_so_far(app, person, place, chat)
        say(f"open answer, {person} sees it", bool(told(words, lines[-1]["content"])))
        for name, asked in (("the page", as_the_page(app, person, place, chat, {})),
                            ("older chat", use(app, person, "older chat", place, chat, {})),
                            ("voice", use(app, person, "voice", place, chat, {}))):
            _, _, sent = await asked
            say(f"open answer to ann, sent along only for her, when {person} asks on with {name}",
                bool(told(picked, sent)) == (person == "ann"))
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


async def has_column(app, name, table="workspace_chat_messages"):
    return await app.sql("SELECT 1 FROM information_schema.columns WHERE table_name = $2 AND column_name = $1",
                         name, table)


async def typed_questions(app):
    """A typed question may quote what only its writer may read, and the reply to it may repeat that.

    Both stay on the page, and are sent only for her.
    """
    place = await app.workspace("ann", "bob")
    chat = await app.chat("ann", place)
    first = {person: f"first-question-of-{person} said-{person}" for person in ("ann", "bob")}
    unknown = "question-of-nobody-known said-nobody"
    for question in (*first.items(), ("ann", unknown)):
        await app.ask(question[0], "POST", "/v1/chat/turn", {
            "message": question[1], "workspace_id": place, "chat_session_id": chat})
    if await has_column(app, "asked_by"):
        await app.sql("UPDATE workspace_chat_messages SET asked_by = NULL WHERE content LIKE '%said-nobody%'")
    for person, other in (("ann", "bob"), ("bob", "ann")):
        page = await said_so_far(app, person, place, chat)
        say(f"typed questions, {person} sees them all", all(
            question in json.dumps(page) for question in (*first.values(), unknown)))
        say(f"typed questions, {person} sees the replies", all(
            f"repeating-said-{whom}" in json.dumps(page) for whom in ("ann", "bob", "nobody")))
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
            if name != "a document from the chat":  # that is made from the questions only
                say(f"replies, {name}: the one to {person} is sent along", f"repeating-said-{person}" in sent)
            say(f"replies, {name}: the one to {other} is not sent for {person}", f"repeating-said-{other}" not in sent)
            say(f"replies, {name}: nor one nobody is known to have asked for, for {person}",
                "repeating-said-nobody" not in sent)
    app.forwarded.clear()


async def lines_no_longer_saved(app):
    """A page left open still holds lines its chat no longer has. Nobody knows who typed those, so they are not sent."""
    place = await app.workspace("ann", "bob")
    picture = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}

    async def types(person, chat, content):
        status, _, sent = await app.ask(person, "POST", "/v1/chat/turn", {
            "messages": [{"role": "user", "content": content}], "workspace_id": place, "chat_session_id": chat})
        if status != 200 or not sent:
            raise SystemExit(f"FAILED: a line of {person} gave {status}")

    for how in ("her line is gone", "her chat is deleted, and the page goes on in another"):
        chat = await app.chat("ann", place)
        await types("ann", chat, "said-anns")
        page = await said_so_far(app, "bob", place, chat)
        say(f"{how}: Bob's page holds her line and the reply",
            all(words in json.dumps(page) for words in ("said-anns", "repeating-said-anns")))
        if how == "her line is gone":
            await app.sql("DELETE FROM workspace_chat_messages WHERE chat_session_id = $1", chat)
        else:
            status, _, _ = await app.ask("ann", "DELETE", f"/workspaces/{place}/chat/sessions/{chat}")
            say(f"{how}: Ann can delete it, gave {status}", status == 200)
            chat = await app.chat("bob", place)
        await types("bob", chat, "said-bobs")
        await types("bob", chat, [picture, {"type": "text", "text": "said-with-a-picture"}])
        page += [{"role": "user", "content": "said-bobs"}, {"role": "assistant", "content": "Answer: repeating-said-bobs."},
                 {"role": "user", "content": [picture, {"type": "text", "text": "said-with-a-picture"}]}]
        asked_now = [*page, {"role": "user", "content": ASK}]
        for name, asked in (
            ("the page", as_the_page(app, "bob", place, chat, {}, page)),
            ("the page, word by word", app.ask("bob", "POST", "/v1/chat/turn/stream", {
                "messages": asked_now, "workspace_id": place, "chat_session_id": chat})),
            ("a document from the chat", app.ask("bob", "POST", f"/workspaces/{place}/chat/sessions/{chat}/document", {
                "messages": asked_now})),
            ("voice", app.talk("bob", {
                "question": ASK, "messages": asked_now, "workspace_id": place, "chat_session_id": chat})),
        ):
            status, _, sent = await asked
            say(f"{how}, {name}: what Bob asks now is sent, gave {status}", status == 200 and ASK in sent)
            say(f"{how}, {name}: her line is not", "said-anns" not in sent.replace("repeating-said-anns", ""))
            say(f"{how}, {name}: nor the reply to it", "repeating-said-anns" not in sent)
            say(f"{how}, {name}: his own earlier line is", "said-bobs" in sent.replace("repeating-said-bobs", ""))
            if name in ("the page", "the page, word by word"):  # the others go on with words only
                say(f"{how}, {name}: so is his line with a picture", "said-with-a-picture" in sent)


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
    held = await app.sql("SELECT string_agg(content, ' ') FROM workspace_chat_messages"
                         " WHERE role = 'assistant' AND built_from IS NULL")
    say("chat from before: the answers are still in the database, with nothing said about where they came from",
        bool(told(shared.private, held or "")))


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


HIDDEN = "something you can't open"
UNKNOWN = "can't tell what it was based on"
CLOSED_TITLES = {HIDDEN: f"Research, hidden because it used {HIDDEN}",
                 UNKNOWN: f"Research, hidden because we {UNKNOWN}"}
EVERY_WAY_TO_USE_RESEARCH = ("chat", "voice", "older generate", "document from a chat", "live questions", "research")


async def newest_research(app, place):
    return await app.sql("SELECT max(id) FROM research_sessions WHERE workspace_id = $1 AND topic = $2", place, ASK)


async def look_at_research(app, person, place, number):
    """Every page that shows research: name -> what it says."""
    paths = {"list": f"/workspaces/{place}/research", "single": f"/workspaces/{place}/research/{number}",
             "library": "/library", "linked": f"/workspaces/{place}/linked-content"}
    pages = {name: (await app.ask(person, "GET", path))[1] for name, path in paths.items()}
    pages["library"] = json.dumps(json.loads(pages["library"])["research"])
    return pages


def one_of(pages, number):
    """This research as the list and as its own page give it."""
    return {"list": next(item for item in json.loads(pages["list"]) if item["id"] == number),
            "single": json.loads(pages["single"])}


async def research_is_closed(app, person, place, number, private, label, why, typed=None, made=False):
    """The person is told why it is hidden, and no page and no AI feature gives it away.

    typed is what this person typed as the topic on the research page; nobody else is given it. made: this person
    started it, and still sees it on the pages. No AI feature gives it away then either.
    """
    pages = await look_at_research(app, person, place, number)
    for name, item in one_of(pages, number).items() if made else ():
        say(f"{label}, {name}, {person} made it and still sees it, and not who made it",
            bool(told(private, json.dumps(item))) and not item.get("hidden") and "made_by" not in item)
    for name, text in pages.items() if not made else ():
        say(f"{label}, {name}, {person}: {told(private, text) or 'none'}", not told(private, text))
    for name, item in one_of(pages, number).items() if not made else ():
        say(f"{label}, {name}, {person} sees a neutral line, the date and why it is hidden",
            item["title"] == CLOSED_TITLES[why] and bool(item["created_at"]) and why in item["summary"])
        say(f"{label}, {name}, {person} {'sees' if typed else 'does not see'} the topic",
            item["topic"] == typed if typed else not item["topic"])
    for feature in EVERY_WAY_TO_USE_RESEARCH:
        chat = await app.chat(person, place)
        _, text, sent = await use(app, person, feature, place, chat, {"research": (number, "")})
        say(f"{label}, used by {person} in {feature}: {told(private, text + sent) or 'none'}",
            not told(private, text + sent))
    _, text, sent = await use(app, person, "research questions", place, None, {})
    say(f"{label}, suggested to {person} by itself: {told(private, text + sent) or 'none'}",
        bool(sent) and not told(private, text + sent))


async def in_every_table(app, place, number, private):
    """The search index and the link list repeat what research says; here they are filled without the search model."""
    words = " ".join(word for _, word in private.values())
    for _ in range(100):  # the app fills the index by itself, a moment later
        if await app.sql("SELECT 1 FROM research_chunks WHERE research_id = $1", number):
            break
        await asyncio.sleep(0.02)
    await app.sql("DELETE FROM research_chunks WHERE research_id = $1", number)
    await app.sql("INSERT INTO research_chunks (workspace_id, research_id, chunk_index, content, search_vector)"
                  " VALUES ($1, $2, 0, $3, to_tsvector('english', $3))", place, number, f"{ASK} {words}")
    await app.sql("INSERT INTO workspace_content_links (workspace_id, content_type, content_id, linked_by)"
                  " VALUES ($1, 'research', $2, 'ann') ON CONFLICT DO NOTHING", place, number)


async def research_in_a_chat(app):
    """Research on Ann's private meeting, started from a shared chat: the chat keeps a copy of the whole report."""
    saved = await Saved().make(app, MOVED)
    place, private = saved.place, {"meeting": saved.private["meeting"]}
    chat = await app.chat("ann", place)
    await app.ask("ann", "POST", f"/workspaces/{place}/research", {
        "topic": ASK, "meeting_ids": [private["meeting"][0]], "chat_session_id": chat})
    page = await said_so_far(app, "bob", place, chat)
    say("research in a chat: the report is in the chat", bool(told(private, page[-1]["content"])))
    await saved.lose()
    text = json.dumps(await said_so_far(app, "bob", place, chat))
    say(f"research in a chat, Bob: {told(private, text) or 'none'}", not told(private, text))
    say("research in a chat, Bob sees the topic, and why the report is hidden", TYPED in text and HIDDEN in text)
    _, _, sent = await as_the_page(app, "bob", place, chat, {}, page)
    say(f"research in a chat, sent along for Bob: {told(private, sent) or 'none'}", bool(sent) and not told(private, sent))
    text = json.dumps(await said_so_far(app, "ann", place, chat))
    say("research in a chat: still there for Ann", bool(told(private, text)))


async def saved_research(app, case):
    saved = await Saved().make(app, case)
    place, private = saved.place, saved.private
    await use(app, saved.asker, "research", place, None, private)
    number = await newest_research(app, place)
    await in_every_table(app, place, number, private)
    quoted = str(await app.sql("SELECT source_document_refs FROM research_sessions WHERE id = $1", number))
    if case == MOVED:  # research takes meetings and documents from the workspace itself only
        say(f"{case}, research: the saved source list quotes the sources",
            len(told(private, quoted)) == 2)  # the meeting and the document; so the pages below are tested for it
    await saved.lose()
    await research_is_closed(app, "bob", place, number, private, f"{case}, research", HIDDEN,
                             typed=ASK if saved.asker == "bob" else None)
    pages = await look_at_research(app, "ann", place, number)
    say(f"{case}, research: still there for Ann", bool(told(private, pages["list"]) and told(private, pages["single"])))
    say(f"{case}, research: the page is not told what it was made from", "built_from" not in str(pages))
    _, _, sent = await use(app, "ann", "live questions", place, None, {"research": (number, "")})
    say(f"{case}, research: Ann can still use it", bool(told(private, sent)))


async def saved_live_and_research(app):
    """Both find things only in the workspace itself, so what they used is lost by moving or deleting it."""
    for case in (MOVED, "deleted"):
        saved = await Saved().make(app, MOVED)
        place, private = saved.place, saved.private
        await use(app, saved.asker, "live questions", place, None, private)
        if case == "deleted":
            await app.sql("DELETE FROM documents WHERE id = $1", private["document"][0])
        else:
            await saved.lose()
        number = await app.sql("SELECT max(id) FROM live_qa_sessions WHERE workspace_id = $1", place)
        path = f"/workspaces/{place}/live-qa/{number}/entries"
        _, text, _ = await app.ask("bob", "GET", path)
        say(f"{case}, live questions: {told(private, text) or 'none'}", not told(private, text))
        say(f"{case}, live questions: Bob sees the question, and why the answer is hidden",
            ASK in text and HIDDEN in json.loads(text)[0]["answer"] and json.loads(text)[0]["sources"] == [])
        _, text, _ = await app.ask("ann", "GET", path)
        say(f"{case}, live questions: {'still there' if case == MOVED else 'hidden'} for Ann",
            bool(told(private, text)) == (case == MOVED))
        say(f"{case}, live questions: the page is not told what it was made from", "built_from" not in text)

    await saved_research(app, MOVED)
    saved = await Saved().make(app, CASES[0])
    await use(app, "ann", "research", saved.place, None, saved.open)
    number = await newest_research(app, saved.place)
    for person in ("ann", "bob"):
        pages = await look_at_research(app, person, saved.place, number)
        say(f"open research, {person} sees it", bool(told(saved.open, pages["list"]) and told(saved.open, pages["single"])))

    saved = await Saved().make(app, MOVED)
    private = {"document": saved.private["document"]}
    await use(app, "ann", "research", saved.place, None, private)
    number = await newest_research(app, saved.place)
    await app.sql("DELETE FROM documents WHERE id = $1", saved.private["document"][0])
    pages = await look_at_research(app, "ann", saved.place, number)
    say(f"research from a deleted document, ann: {told(private, str(pages)) or 'none'}", not told(private, str(pages)))
    status, _, _ = await app.ask("bob", "DELETE", f"/workspaces/{saved.place}/research/{number}")
    say(f"hidden research can still be deleted: {status}", status == 200)


async def make_with_words(app):
    """Ann's report on her document, with one private word only in its title and one only in the topic she typed."""
    saved = await Saved().make(app, MOVED)
    words = {name: (0, f"private-{name}-{uuid.uuid4().hex[:8]}") for name in ("title", "topic")}
    topic = f"Look into {words['topic'][1]}"
    document = saved.private["document"][0]
    await app.ask("ann", "POST", f"/workspaces/{saved.place}/research", {"topic": topic, "document_ids": [document]})
    number = await app.sql("SELECT max(id) FROM research_sessions WHERE workspace_id = $1", saved.place)
    await in_every_table(app, saved.place, number, {})
    await app.sql("UPDATE research_sessions SET title = $1 WHERE id = $2", f"About {words['title'][1]}", number)
    return saved, number, words, topic


async def in_the_pickers(app, person, place, words, label):
    """A Generate task offers research, and suggests some of it by itself."""
    _, made, _ = await app.ask(person, "POST", f"/workspaces/{place}/todos", {"task": f"Look into {TYPED}"})
    base = f"/workspaces/{place}/generate/tasks"
    _, text, sent = await app.ask(person, "POST", base, {"todo_id": json.loads(made)["todo"]["id"]})
    number = json.loads(text)["id"]
    everything = text + sent + "".join((await app.ask(person, "GET", f"{base}/{number}"))[1:])
    for step in ("research", "questions"):
        everything += "".join((await app.ask(person, "POST", f"{base}/{number}/{step}", {}))[1:])
    say(f"{label}, offered in a task to {person}: {told(words, everything) or 'none'}",
        '"available_research"' in everything and not told(words, everything))


async def titles_and_topics(app):
    """The AI wrote the title from the report, and a topic can repeat what it is about: both are hidden with it."""
    saved, number, words, topic = await make_with_words(app)
    place = saved.place
    pages = await look_at_research(app, "bob", place, number)
    say("titles and topics, before: Bob sees both", all(len(told(words, pages[name])) == 2 for name in ("list", "single")))
    before = one_of(pages, number)["list"]["created_at"]
    await saved.lose()
    await research_is_closed(app, "bob", place, number, words, "titles and topics, moved away", HIDDEN)
    await in_the_pickers(app, "bob", place, words, "titles and topics, moved away")
    after = one_of(await look_at_research(app, "bob", place, number), number)["list"]
    say("titles and topics, moved away: the date stays", after["created_at"] == before)
    pages = await look_at_research(app, "ann", place, number)
    say("titles and topics, moved away: Ann may still read it, title and topic included",
        all(len(told(words, pages[name])) == 2 for name in ("list", "single")))
    say("titles and topics: the page is not told who typed it", "asked_by" not in str(pages))
    held = await app.sql("SELECT title || topic FROM research_sessions WHERE id = $1", number)
    say("titles and topics: both are still in the database", len(told(words, held)) == 2)

    # Ann loses it too. She typed the topic, so she keeps that; the title is the AI's.
    await app.sql("DELETE FROM documents WHERE id = $1", saved.private["document"][0])
    title = {"title": words["title"]}
    await research_is_closed(app, "ann", place, number, title, "titles and topics, deleted", HIDDEN, typed=topic)
    await in_the_pickers(app, "ann", place, words, "titles and topics, deleted")
    for feature in EVERY_WAY_TO_USE_RESEARCH:
        _, _, sent = await use(app, "ann", feature, place, await app.chat("ann", place), {"research": (number, "")})
        say(f"titles and topics, deleted, sent for Ann by {feature}: {told(words, sent) or 'none'}", not told(words, sent))
    await research_is_closed(app, "bob", place, number, words, "titles and topics, deleted", HIDDEN)


async def topics_from_a_task(app):
    """The app builds this topic from the text of the to-do. Nobody typed it there, so nobody gets it while hidden."""
    saved = await Saved().make(app, MOVED)
    place = saved.place
    words = {"to-do": (0, f"private-todo-{uuid.uuid4().hex[:8]}")}
    _, made, _ = await app.ask("ann", "POST", f"/workspaces/{place}/todos", {"task": f"Write {words['to-do'][1]}"})
    todo = json.loads(made)["todo"]["id"]
    base = f"/workspaces/{place}/generate/tasks"
    task = json.loads((await app.ask("ann", "POST", base, {"todo_id": todo}))[1])["id"]
    await app.ask("ann", "PATCH", f"{base}/{task}", {"selected_document_ids": [saved.private["document"][0]]})
    for step, body in (("research", {}), ("questions", None), ("question-research", {"question_key": "risk"})):
        await app.ask("ann", "POST", f"{base}/{task}/{step}", body)
    made_by_it = [item["id"] for item in json.loads((await look_at_research(app, "ann", place, 0))["list"])
                  if told(words, json.dumps(item))]
    say(f"topics from a task: {len(made_by_it)} reports repeat the to-do", len(made_by_it) >= 2)
    for number in made_by_it:
        await in_every_table(app, place, number, {})
    await app.sql("DELETE FROM documents WHERE id = $1", saved.private["document"][0])
    for number in made_by_it:
        for person in ("ann", "bob"):
            await research_is_closed(app, person, place, number, words, "topics from a task", HIDDEN)


async def answers_from_a_todo(app):
    """A report, a chat answer and a live answer each used a to-do. One out of a meeting closes with that meeting."""
    for lost in (MOVED, "deleted", "typed by hand"):
        for way in ("made for it", "picked"):
            await one_answer_each(app, lost, way, ("chat", "live questions"))


# What can become of a to-do itself, and whether Ann, who may read all meetings here, still gets what was made from it.
# Where she does not, she still sees the task's research on its own pages, because she made it.
UNCLEAR = {
    "typed by hand, then deleted": False,
    "gone from its meeting's list": False,
    "without its link to a meeting": False,
    "moved to a private meeting": True,
    "moved out of a meeting that is private now": True,
    "in a meeting listed anew and then moved away": True,
}


async def todo_gone_or_moved(app):
    """When nobody can tell where a to-do is from, it is hidden. That it was typed by hand has to be certain."""
    for lost in UNCLEAR:
        for way in ("made for it", "picked"):
            await one_answer_each(app, lost, way, ("chat", "live questions"))


async def happens(app, lost, todo, meeting, home, place):
    number = int(todo.split(":")[1])
    other = json.dumps([{"task": "Water the plants"}, {"task": "Call the bank"}])
    if lost == "typed by hand, then deleted":
        await app.sql("DELETE FROM workspace_todos WHERE id = $1", number)
    elif lost == "gone from its meeting's list":
        await app.sql("UPDATE meetings SET todos = '[]', action_items = '[]' WHERE id = $1", meeting)
    elif lost == "without its link to a meeting":
        await app.sql("UPDATE workspace_todos SET source_meeting_id = NULL WHERE id = $1", number)
    elif lost == "in a meeting listed anew and then moved away":
        await app.sql("UPDATE meetings SET todos = $1::jsonb, workspace_id = $2 WHERE id = $3", other, home, meeting)
    else:
        to_private = lost == "moved to a private meeting"
        new = await app.sql(
            "INSERT INTO meetings (title, summary, transcript, workspace_id, user_id)"
            " VALUES ('Another', 'Another', 'Another', $1, 'ann') RETURNING id", home if to_private else place)
        await app.sql("UPDATE workspace_todos SET source_meeting_id = $1 WHERE id = $2", new, number)
        if not to_private:
            await app.sql("UPDATE meetings SET workspace_id = $1 WHERE id = $2", home, meeting)


async def reports_from_a_todo(app):
    """The same for a report built on the task's research."""
    for lost in (MOVED, "deleted", "typed by hand"):
        await one_answer_each(app, lost, "picked", ("research",))


async def one_answer_each(app, lost, way, features):
    asker = "bob"
    label = f"to-do {way}, {'its meeting ' if lost in (MOVED, 'deleted') else ''}{lost}"
    in_a_list = lost in (MOVED, "deleted", "gone from its meeting's list", "in a meeting listed anew and then moved away")
    place, home = await app.workspace("ann", "bob"), await app.workspace("ann")
    words = {"to-do": (0, f"private-todo-{uuid.uuid4().hex[:8]}")}
    inside, sentence = f"/workspaces/{place}", f"Write about {words['to-do'][1]}"
    meeting = await app.sql(
        "INSERT INTO meetings (title, summary, transcript, todos, workspace_id, user_id)"
        " VALUES ('A talk', 'A talk', 'A talk', $1::jsonb, $2, 'ann') RETURNING id",
        json.dumps([{"task": sentence}] if in_a_list else []), place)
    todo = f"meeting:{meeting}:0"
    if not in_a_list:
        todo = json.loads((await app.ask("ann", "POST", f"{inside}/todos", {"task": sentence}))[1])["todo"]["id"]
        if "typed by hand" not in lost:
            await app.sql("UPDATE workspace_todos SET source_type = 'meeting', source_meeting_id = $1 WHERE id = $2",
                          meeting, int(todo.split(":")[1]))
    base = f"{inside}/generate/tasks"
    made_for = todo
    if way == "picked":
        _, text, _ = await app.ask("ann", "POST", f"{inside}/todos", {"task": "Write the plan"})
        made_for = json.loads(text)["todo"]["id"]
    task = json.loads((await app.ask("ann", "POST", base, {"todo_id": made_for}))[1])["id"]
    await app.ask("ann", "PATCH", f"{base}/{task}",
                  {"selected_meeting_ids": [], "selected_todo_ids": [todo] if way == "picked" else []})
    await app.ask("ann", "POST", f"{base}/{task}/research", {})
    source = await app.sql("SELECT max(id) FROM research_sessions WHERE workspace_id = $1 AND status = 'completed'"
                           " AND linked_todo_id = $2", place, made_for)

    chat = await app.chat(asker, place)
    for feature in features:
        _, _, sent = await use(app, asker, feature, place, chat, {"research": (source, "")})
        say(f"{label}, before: {feature} used it", bool(told(words, sent)))
    if "chat" in features:  # so that each of them has an answer of their own to ask on about
        _, _, sent = await use(app, "ann", "chat", place, chat, {"research": (source, "")})
        say(f"{label}, before: Ann's chat used it", bool(told(words, sent)))
    report = await newest_research(app, place)
    live = await app.sql("SELECT max(id) FROM live_qa_sessions WHERE workspace_id = $1", place)
    page = await said_so_far(app, asker, place, chat)

    async def shown_to(person):
        """What the pages give of the task's own research and of each answer."""
        paths = {"chat": f"chat/sessions/{chat}", "live questions": f"live-qa/{live}/entries", "research": f"research/{report}"}
        paths = {"the task's research": f"research/{source}", **{name: paths[name] for name in features}}
        return {name: (await app.ask(person, "GET", f"{inside}/{path}"))[1] for name, path in paths.items()}

    for name, text in (await shown_to("bob")).items():
        say(f"{label}, before: Bob sees {name}", bool(told(words, text)))
    if lost == MOVED:
        await app.sql("UPDATE meetings SET workspace_id = $1 WHERE id = $2", home, meeting)
    elif lost == "deleted":
        await app.sql("DELETE FROM meetings WHERE id = $1", meeting)
    elif lost in UNCLEAR:
        await happens(app, lost, todo, meeting, home, place)
    for person in ("ann", "bob"):
        stays = lost == "typed by hand" or (person == "ann" and (lost == MOVED or UNCLEAR.get(lost, False)))
        made = person == "ann" and lost in UNCLEAR and not UNCLEAR[lost]  # the task's research, not Bob's answers
        for name, text in (await shown_to(person)).items():
            there = stays or made and name == "the task's research"
            say(f"{label}, {name}, {person}: {'still there' if there else 'hidden'}",
                bool(told(words, text)) == there and (there or HIDDEN in text))
        if "chat" in features:
            _, _, sent = await as_the_page(app, person, place, chat, {}, page)
            say(f"{label}, sent along when {person} asks on: {told(words, sent) or 'none'}",
                bool(sent) and bool(told(words, sent)) == stays)
        if not stays:
            if "research" in features:
                await research_is_closed(app, person, place, report, words, f"{label}, report", HIDDEN,
                                         ASK if person == asker else None)
            await research_is_closed(app, person, place, source, words, f"{label}, the task's research", HIDDEN,
                                     made=made)


async def todo_named_by_number(app):
    """Bob names a to-do out of Ann's private meeting: refused, like the meeting itself."""
    home, place = await app.workspace("ann"), await app.workspace("bob")
    words = {"to-do": (0, f"private-todo-{uuid.uuid4().hex[:8]}")}
    meeting = await app.sql(
        "INSERT INTO meetings (title, summary, transcript, todos, workspace_id, user_id)"
        " VALUES ('A talk', 'A talk', 'A talk', $1::jsonb, $2, 'ann') RETURNING id",
        json.dumps([{"task": f"Write about {words['to-do'][1]}"}]), home)
    inside = f"/workspaces/{place}"
    typed = json.loads((await app.ask("bob", "POST", f"{inside}/todos", {"task": "Write the plan"}))[1])["todo"]["id"]
    task = json.loads((await app.ask("bob", "POST", f"{inside}/generate/tasks", {"todo_id": typed}))[1])["id"]
    for todo in (f"meeting:{meeting}:0", f"{meeting}:1"):
        for name, method, path, body in (
            ("older generate", "POST", f"{inside}/generate", {"prompt": ASK, "include_todo_ids": [typed, todo]}),
            ("new task", "POST", f"{inside}/generate/tasks", {"todo_id": todo}),
            ("task", "PATCH", f"{inside}/generate/tasks/{task}", {"selected_todo_ids": [typed, todo]}),
            ("to-do", "GET", f"{inside}/todos/{todo}", None),
        ):
            status, text, sent = await app.ask("bob", method, path, body)
            say(f"to-do {todo.replace(str(meeting), 'N')} named in {name}: {told(words, text + sent) or 'none'}, {status}",
                status == 404 and not told(words, text + sent))
    status, _, sent = await app.ask("bob", "POST", f"{inside}/generate", {"prompt": ASK, "include_todo_ids": [typed]})
    say(f"his own typed to-do is used: {status}", status == 200 and "Write the plan" in sent)


async def shared_outside(app):
    """Cid is in none of Ann's workspaces. A report shared with him says something only while its sources are his too."""
    saved = await Saved().make(app, MOVED)
    place, private = saved.place, {kind: saved.private[kind] for kind in ("meeting", "document")}
    await use(app, "ann", "research", place, None, private)
    number = await newest_research(app, place)
    await in_every_table(app, place, number, private)
    own = await app.workspace("cid")
    await app.sql("INSERT INTO workspace_content_links (workspace_id, content_type, content_id, linked_by)"
                  " VALUES ($1, 'research', $2, 'cid')", own, number)

    async def share(kind, item):
        await app.sql("INSERT INTO content_shares (content_type, content_id, owner_user_id, shared_with_user_id)"
                      " VALUES ($1, $2, 'ann', 'cid')", kind, item)

    async def closed(when):
        text = (await look_at_research(app, "cid", own, number))
        say(f"shared outside, {when}, on the pages: {told(private, str(text)) or 'none'}", not told(private, str(text)))
        shown = json.dumps(json.loads(text["library"])["shared"], ensure_ascii=False)
        say(f"shared outside, {when}: Cid sees a neutral line, why it is hidden, and not the topic",
            CLOSED_TITLES[HIDDEN] in shown and ASK not in shown)
        for feature in EVERY_WAY_TO_USE_RESEARCH:
            chat = await app.chat("cid", own)
            _, answer, sent = await use(app, "cid", feature, own, chat, {"research": (number, "")})
            say(f"shared outside, {when}, used in {feature}: {told(private, answer + sent) or 'none'}",
                not told(private, answer + sent))

    await share("research", number)
    await closed("only the report")
    for kind, (item, _) in private.items():
        await share(kind, item)
    text = (await look_at_research(app, "cid", own, number))["library"]
    say("shared outside with its sources: Cid sees it", bool(told(private, text)))
    _, _, sent = await use(app, "cid", "chat", own, await app.chat("cid", own), {"research": (number, "")})
    say("shared outside with its sources: Cid can use it", bool(told(private, sent)))
    await app.sql("DELETE FROM content_shares WHERE content_type = 'document' AND shared_with_user_id = 'cid'")
    await closed("one source taken back")


async def build_on(app, how):
    """Research and answers made from other research: what the first was made from counts too."""
    saved = await Saved().make(app, MOVED)
    place, private = saved.place, {"document": saved.private["document"]}
    await use(app, "ann", "research", place, None, private)
    first = await newest_research(app, place)
    await in_every_table(app, place, first, private)
    body = {"topic": ASK, "research_ids": [first]} if how == "picked" else {
        "topic": ASK, "refinement": {"query_type": "DECISION", "answers": [
            {"id": "action_test", "answer": f"Decide about {private['document'][1]}"}]}}
    await app.ask("ann", "POST", f"/workspaces/{place}/research", body)
    second = await newest_research(app, place)
    chat = await app.chat("ann", place)
    await use(app, "ann", "chat", place, chat, {"research": (first, "")})
    text = (await look_at_research(app, "ann", place, second))["single"]
    say(f"built on research, {how}: the first one is used", second != first and bool(told(private, text)))
    await saved.lose()
    text = str(await look_at_research(app, "bob", place, second)) + str(await said_so_far(app, "bob", place, chat))
    say(f"built on research, {how}, moved away: {told(private, text) or 'none'}", not told(private, text))


async def built_on_research(app):
    await build_on(app, "questions filled in from it")


async def earlier_research_is_used(app):
    """Research picked for new research reaches the AI, from another workspace too, and the same rule holds."""
    for case in CASES[:3]:
        await saved_research(app, case)
    await build_on(app, "picked")
    saved = await Saved().make(app, CASES[0])
    for person in ("ann", "bob"):
        await use(app, person, "research", saved.place, None, saved.open)
        number = await newest_research(app, saved.place)
        _, _, sent = await use(app, person, "research", saved.place, None, {"research": (number, "")})
        say(f"open research, {person} can build on it", bool(told(saved.open, sent)))


async def spoken_words(app):
    """What was just said near one person's microphone is nobody else's: the answer is for the person who asked."""
    place = await app.workspace("ann", "bob")
    heard = {"spoken": (0, "private-spoken-0a1b2c3d")}
    for asker, other in (("ann", "bob"), ("bob", "ann")):
        await app.ask(asker, "POST", f"/workspaces/{place}/live-qa", {
            "question": ASK, "transcript_context": heard["spoken"][1]})
        number = await app.sql("SELECT max(id) FROM live_qa_sessions WHERE workspace_id = $1", place)
        path = f"/workspaces/{place}/live-qa/{number}/entries"
        _, text, _ = await app.ask(asker, "GET", path)
        say(f"spoken words, {asker} asked and sees the answer", bool(told(heard, text)))
        _, text, _ = await app.ask(other, "GET", path)
        say(f"spoken words, {other} sees the question only: {told(heard, text) or 'none'}",
            not told(heard, text) and ASK in text and HIDDEN in json.loads(text)[0]["answer"])
    saved = await Saved().make(app, MOVED)
    await app.ask("ann", "POST", f"/workspaces/{saved.place}/live-qa", {
        "question": ASK, "transcript_context": heard["spoken"][1], "document_ids": [saved.private["document"][0]]})
    number = await app.sql("SELECT max(id) FROM live_qa_sessions WHERE workspace_id = $1", saved.place)
    path = f"/workspaces/{saved.place}/live-qa/{number}/entries"
    _, text, _ = await app.ask("ann", "GET", path)
    say("spoken words and a document, Ann sees the answer", bool(told(saved.private, text)))
    await app.sql("DELETE FROM documents WHERE id = $1", saved.private["document"][0])
    _, text, _ = await app.ask("ann", "GET", path)
    say("spoken words and a document she can't open any more: hidden from Ann, who asked",
        not told({**heard, **saved.private}, text) and HIDDEN in json.loads(text)[0]["answer"])


async def start_again(app):
    await app.pool.close()
    await app.main.init_db()  # what the app does when it starts
    app.pool = app.main.app.state.db_pool


async def live_answers_from_before(app):
    """They name what was found for them. That is enough only when every source has its number and nobody was heard."""
    saved = await Saved().make(app, MOVED)
    place = saved.place
    cases = {"open sources": (saved.open, {}, ("ann", "bob")), "private sources": (saved.private, {}, ("ann",)),
             "a source without a number": (saved.open, {}, ()),
             "older research": ({"research": saved.open["research"]}, {}, ()),
             "spoken words": (saved.open, {"transcript_context": "somebody said this"}, ())}
    sessions = {}
    for name, (items, more, _) in cases.items():
        await app.ask("ann", "POST", f"/workspaces/{place}/live-qa", {"question": ASK, **picks(items, PLAIN), **more})
        sessions[name] = await app.sql("SELECT max(id) FROM live_qa_sessions WHERE workspace_id = $1", place)
    await app.sql("UPDATE live_qa_entries SET sources = sources || '[{\"type\": \"document\", \"name\": \"x\"}]'::jsonb"
                  " WHERE session_id = $1", sessions["a source without a number"])
    first = await app.workspace("ann")
    older = (await app.items(first, "ann", "open"))["research"][0]
    await app.sql("UPDATE research_sessions SET built_from = NULL,"
                  " source_document_refs = '[{\"document_id\": 0, \"snippet\": \"x\"}]' WHERE id = $1", older)
    await app.sql("UPDATE live_qa_entries SET sources = jsonb_build_array(jsonb_build_object('type', 'research', 'id',"
                  " $2::int, 'name', 'x')) WHERE session_id = $1", sessions["older research"], older)
    await saved.lose()
    for column in ("built_from", "only_for"):
        await app.sql(f"ALTER TABLE live_qa_entries DROP COLUMN IF EXISTS {column}")

    async def answer(person, name):
        text = (await app.ask(person, "GET", f"/workspaces/{place}/live-qa/{sessions[name]}/entries"))[1]
        return json.loads(text)[0]["answer"]

    for again in ("", ", after another start"):
        await start_again(app)
        for name, (items, _, readers) in cases.items():
            for person in ("ann", "bob"):
                text = await answer(person, name)
                say(f"live answers from before{again}, {name}, {person} {'sees it' if person in readers else 'does not'}",
                    bool(told(items, text)) == (person in readers))
    for name in ("a source without a number", "spoken words"):
        say(f"live answers from before, {name}: Ann is told why", UNKNOWN in await answer("ann", name))
    if not await has_column(app, "built_from", "live_qa_entries"):
        return say("live answers from before: the app keeps what they were made from", False)
    held = await app.sql("SELECT string_agg(answer, ' ') FROM live_qa_entries WHERE built_from IS NULL")
    say("live answers from before: the hidden ones are still in the database", bool(told(saved.open, held or "")))


async def research_from_before(app):
    """Research of that time does not name the meetings it used: it is hidden from everybody.

    Only a finished report without any trace of a source, a refinement or a task was made from the web alone. The first
    version in the repository, of 23 April 2026, already saved those traces; of older ones nobody knows.
    """
    saved = await Saved().make(app, MOVED)
    place, private = saved.place, {kind: saved.private[kind] for kind in ("meeting", "document")}
    await use(app, "ann", "research", place, None, private)
    number = await newest_research(app, place)
    # Both may still read what it was made from, and every chat names the files of its workspace. So the word looked for
    # is in the report alone.
    private = {"report": (0, f"only-in-the-report-{number}-7c1e5a")}
    await app.sql("UPDATE research_sessions SET summary = $2, content = $2 WHERE id = $1", number, private["report"][1])
    await in_every_table(app, place, number, private)
    await app.sql("UPDATE research_sessions SET built_from = NULL, asked_by = NULL WHERE id = $1", number)
    await start_again(app)
    for person in ("ann", "bob"):
        await research_is_closed(app, person, place, number, private, "research from before", UNKNOWN)
    held = await app.sql("SELECT content FROM research_sessions WHERE id = $1", number)
    say("research from before: it is still in the database", bool(told(private, held)))

    found = {"web": (0, "open-web-0a1b2c3d")}
    for trace, change in {
        "none": "", "a source was quoted": "source_document_refs = '[{\"document_id\": 0, \"snippet\": \"x\"}]'",
        "other research was used": "source_research_ids = '[1]'",
        "a refinement": "refinement = '{\"refined_question\": \"x\"}'", "a task": "linked_todo_id = 'x'",
        "older than the repository": "created_at = '2026-04-22'", "not finished": "status = 'failed'",
    }.items():
        await use(app, "ann", "research", place, None, {})
        number = await newest_research(app, place)
        await app.sql("UPDATE research_sessions SET built_from = NULL, summary = $2, content = $2"
                      f"{', ' if change else ''}{change} WHERE id = $1", number, found["web"][1])
        for person in ("ann", "bob"):
            pages = await look_at_research(app, person, place, number)
            shown = [bool(told(found, pages[name])) for name in ("list", "single")]
            say(f"web research from before, trace: {trace}, {person} {'does not see' if change else 'sees'} it",
                shown == [not change] * 2)
        if not change:
            _, _, sent = await use(app, "bob", "live questions", place, None, {"research": (number, "")})
            say("web research from before, trace: none, it can be used", bool(told(found, sent)))
        await app.sql("DELETE FROM research_sessions WHERE id = $1", number)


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
    for person in ("ann", "bob", "cid"):
        await app.sql("INSERT INTO users (id, email, name) VALUES ($1, $1 || '@example.com', $1)", person)
        await app.sql("INSERT INTO user_tokens (user_id, colossus_connect_token) VALUES ($1, 'stand-in')", person)
    await app.sql("ALTER TABLE workspaces ALTER COLUMN colossus_deployment_id SET DEFAULT gen_random_uuid()::text")
    only = sys.argv[1:]
    for part in (named_by_number, one_item, open_answers_stay, picked_item_deleted, typed_questions, lines_no_longer_saved,
                 saved_chats, research_in_a_chat,
                 saved_live_and_research, titles_and_topics, topics_from_a_task,
                 answers_from_a_todo, todo_gone_or_moved, reports_from_a_todo, todo_named_by_number, shared_outside, built_on_research,
                 spoken_words, live_answers_from_before,
                 research_from_before, earlier_research_is_used, chats_from_before):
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
