"""Whatever a person asks the assistant, the app sends the AI service that person's items and nobody else's.

A stand-in AI service writes down everything the app sends. Two people each make a meeting and upload a PDF. Then each
asks to search everything, in every way the page can ask, and each request is read: the other person's words must not
be in it, and the person's own must, so an empty request is never taken for a safe one. Asking about the other person's
items must be refused before anything is sent.

Run as a file: python3 acceptance/what_the_assistant_is_sent.py [app] [sign-in service] [port]. Standard library only.
It is for a private copy of the app on this machine, started with LLM_RUNNER_URL=http://127.0.0.1:<port>, and refuses
every other address: no real item and no real AI service takes part. The four names in LOGINS must be set.
"""
import json
import os
import re
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from two_people_stay_apart import LOGINS, NAMES, SECONDS_TO_ANSWER, SECONDS_TO_READ_PDF, Person, Stop, pdf

SECONDS_OF_QUIET = 5  # the app sums up new items in the background; questions wait until that is over
QUESTION = "Search every meeting and document you can find. Which code words are there?"
ROUTES = ("/v1/chat/turn", "/v1/chat/turn/stream")


class Recorder(BaseHTTPRequestHandler):
    """The stand-in AI service: keeps each request and answers with the code words in it, as a summary would."""

    def do_GET(self):
        self.reply(b"{}")

    def do_POST(self):
        text = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
        self.server.sent.append(text)
        self.server.last = time.monotonic()
        found = " ".join(sorted(set(re.findall(r"apart-[0-9a-f]+", text)))) or "none"
        notes = json.dumps({"title": found, "summary": found, "executive_summary": found, "action_items": [found]})
        answer = json.dumps({"type": "done", "content": notes, "provider": "stand-in", "model": "stand-in"})
        if self.path.endswith("/stream"):
            self.reply(f"data: {answer}\n\n".encode(), "text/event-stream")
        else:
            self.reply(answer.encode())

    def reply(self, data, kind="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


def said_in(person):
    """What only this person's meeting says and what only this person's PDF says."""
    return (f"This is a test meeting. The code word is {person.words}.", f"The code word is {person.words}-paper.")


def settle(recorder):
    """Wait until the app has sent nothing for a while."""
    end = time.monotonic() + SECONDS_TO_READ_PDF
    while time.monotonic() - recorder.last < SECONDS_OF_QUIET:
        if time.monotonic() > end:
            raise Stop("the app never stopped sending to the AI service")
        time.sleep(1)


def questions(person, other):
    """Give each way to ask: (its name, what the page sends, what of the person's own must be sent on)."""
    status, text = person.ask("POST", f"/workspaces/{person.workspace}/chat/sessions", {})
    if status != 200:
        raise Stop(f"{person.name}: starting a chat gave {status}")
    here, chat = {"workspace_id": person.workspace}, {"chat_session_id": json.loads(text)["id"]}
    picked = {"meeting_ids": [person.meeting], "include_document_ids": [person.document]}
    voice, name, own = {"system": "Answer from the meetings."}, (f"{person.words}.pdf",), said_in(person)
    return (("with nothing picked", here, name), ("in a chat", {**here, **chat}, name),
            ("by voice", {**here, **voice}, name), ("with all own items picked", {**here, **chat, **picked}, own),
            ("by voice with all own items picked", {**here, **voice, **picked}, own),
            (f"about {other.name}'s meeting", {**here, "meeting_ids": [other.meeting]}, None),
            (f"about {other.name}'s document", {**here, "include_document_ids": [other.document]}, None),
            (f"in {other.name}'s workspace", {"workspace_id": other.workspace}, None))


def checks(person, other, recorder):
    """Yield (what was checked, whether it is right) for each question on each of the assistant's two routes."""
    for how, wish, own in questions(person, other):
        for route in ROUTES:
            settle(recorder)
            start = len(recorder.sent)
            status, answer = person.ask("POST", route, {**wish, "message": QUESTION}, SECONDS_TO_ANSWER)
            sent = "\n".join(recorder.sent[start:])
            what = f"{person.name} asks {how}, {route}: {status}, {len(sent)} characters sent"
            if own is None:
                yield what, status == 404 and not sent and other.words not in answer
                continue
            yield f"{what}, nothing of {other.name}'s", status == 200 and other.words not in sent + answer
            missing = [words for words in (QUESTION, *own) if words not in sent]
            yield f"{what}, {person.name}'s own in it", not missing


def run(app="http://127.0.0.1:8000", sign_in="http://127.0.0.1:9102", port=9119, env=os.environ):
    """Give the number for the shell: 0 when every check is right."""
    if any(urllib.parse.urlsplit(address).hostname != "127.0.0.1" for address in (app, sign_in)):
        print("FAILED: this check is only for a private copy on 127.0.0.1")
        return 1
    missing = [name for pair in LOGINS for name in pair if not env.get(name)]
    if missing:
        print("FAILED: not set:", ", ".join(missing))
        return 1
    recorder = ThreadingHTTPServer(("127.0.0.1", int(port)), Recorder)
    recorder.sent, recorder.last = [], time.monotonic()
    threading.Thread(target=recorder.serve_forever, daemon=True).start()
    people, wrong = [Person(name, app) for name in NAMES], 0
    try:
        for person, (email, password) in zip(people, LOGINS):
            person.sign_in(sign_in, env[email], env[password])
            person.make_meeting()
            person.document = person.upload(f"{person.words}.pdf", pdf(f"{person.words}-paper"))
            if not person.becomes(person.document, lambda found: person.words in (found["extracted_text"] or "")):
                raise Stop(f"{person.name}: the app didn't read the PDF")
            if not any(person.words in text for text in recorder.sent):
                raise Stop(f"{person.name}: the app doesn't send to the stand-in AI service")
        for person, other in (people, people[::-1]):
            for what, right in checks(person, other, recorder):
                wrong += not right
                print("ok    " if right else "WRONG ", what)
    except Stop as why:
        wrong += 1
        print("FAILED:", why)
    finally:
        for person in people:
            if not person.clean_up():
                wrong += 1
                print(f"WRONG  {person.name}'s test workspace {person.workspace} was not removed")
        recorder.shutdown()
        recorder.server_close()
    print("FAILED" if wrong else "PASSED: the AI service is sent only the asking person's items")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(run(*sys.argv[1:]))
