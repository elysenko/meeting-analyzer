"""The check in acceptance/two_people_stay_apart.py passes on an app that keeps people apart, and fails on every other.

Run as a file: python3 tests/test_two_people_check_can_fail.py. Standard library only: a made-up app and a made-up
sign-in service answer on this computer. No real address is asked and no real login is used.
"""
import contextlib
import http.server
import importlib.util
import io
import itertools
import json
import re
import threading
import unittest
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "acceptance/two_people_stay_apart.py"
ONE, TWO = "made-up-word-1", "made-up-word-2"
LOGINS = {"JOURNEY_MEMBER_ONE_EMAIL": "one@example.invalid", "JOURNEY_MEMBER_ONE_PASSWORD": ONE,
          "JOURNEY_MEMBER_TWO_EMAIL": "two@example.invalid", "JOURNEY_MEMBER_TWO_PASSWORD": TWO}


class Answering(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, body="", **headers):
        body = (body if isinstance(body, str) else json.dumps(body)).encode()
        self.send_response(status)
        for name, value in {**headers, "Content-Length": str(len(body))}.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def sent(self):
        return self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()


class SignIn(Answering):
    """The sign-in service: a page with a password form, then back to the app."""

    def do_GET(self):
        if self.path.startswith("/realms/mycluster/.well-known"):
            return self.reply(self.server.up, {})
        action = f"{self.server.form_site}/check?ticket=a&amp;step=b"
        self.reply(200, '<form action="/search"><input name="q"></form>'
                        f'<form action="{action}"><input type="hidden" name="credentialId" value="c">'
                        '<input name="username"><input type="password" name="password"></form>')

    def do_POST(self):
        fields = dict(urllib.parse.parse_qsl(self.sent()))
        self.server.seen.append(self.path)
        known = {LOGINS["JOURNEY_MEMBER_ONE_EMAIL"]: ONE, LOGINS["JOURNEY_MEMBER_TWO_EMAIL"]: TWO}
        if self.path != "/check?ticket=a&step=b" or fields.get("credentialId") != "c":
            return self.reply(400)
        if known.get(fields["username"]) != fields["password"]:
            return self.reply(200, "Wrong password")
        self.reply(302, Location=f"{self.server.app}/auth/callback?who={fields['username']}")


# What the made-up app answers, by the name of the door in the script. {names} stand for a number.
ROUTES = (
    ("open the meeting", "GET", "/meetings/{meeting}"),
    ("list the workspace's meetings", "GET", "/workspaces/{workspace}/meetings"),
    ("list the workspace's documents", "GET", "/workspaces/{workspace}/documents"),
    ("open the document", "GET", "/workspaces/{workspace}/documents/{document}"),
    ("open the document's file", "GET", "/documents/{document}/raw"),
    ("download the document", "GET", "/workspaces/{workspace}/documents/{document}/download"),
    ("see the document's preview", "GET", "/documents/{document}/preview"),
    ("rename the meeting", "PATCH", "/meetings/{meeting}"),
    ("move the meeting", "PATCH", "/meetings/{meeting}/workspace"),
    ("turn the document's pages", "POST", "/workspaces/{workspace}/documents/{document}/rotate-pages"),
    ("delete the document", "DELETE", "/workspaces/{workspace}/documents/{document}"),
    ("delete the meeting", "DELETE", "/meetings/{meeting}"),
    ("join the workspace", "POST", "/workspaces/{workspace}/shares"),
    ("remove the workspace", "DELETE", "/workspaces/{workspace}"),
)
ASSISTANT = ("ask the assistant about the meeting", "ask the assistant about the document")
DOORS = {what for what, _, _ in ROUTES[:12]} | set(ASSISTANT)


class App(Answering):
    """The app. server.fault names the one thing it does wrong; a door's name leaves that door open to everybody."""

    def do_GET(self):
        self.answer("GET")

    do_POST = do_PATCH = do_DELETE = lambda self: self.answer(self.command)

    def answer(self, method):
        app, fault = self.server, self.server.fault
        parts = urllib.parse.urlsplit(self.path)
        path, body = parts.path, self.sent()
        if "urllib" in self.headers.get("User-Agent", ""):  # as Cloudflare does in front of the real sites
            return self.reply(403, "error code: 1010")
        if path == "/health":
            return self.reply(200, "ok")
        if path == "/auth/login":
            client = "somebody-else" if fault == "other client" else "meeting-analyzer-sandbox"
            return self.reply(302, Location=f"{app.sign_in}/login?client_id={client}")
        if path == "/auth/callback":
            who = urllib.parse.parse_qs(parts.query)["who"][0]
            return self.reply(302, Location="/", **{"Set-Cookie": f"who={who}; Path=/"})
        who = self.headers.get("X-User-Id")
        signed = who is not None and self.headers.get("X-User-Sig") == f"signed-{who}"
        if not signed and method == "GET":  # like the real app: cookies are enough for reading, not for changing
            who = (re.search(r"who=(\S+)", self.headers.get("Cookie") or "") or [None, None])[1]
        if who is None:
            return self.reply(401)
        if path == "/":
            shown = json.dumps(app.items) if fault == "page shows it" else ""
            return self.reply(200, f"<script>const __USER_ID='{who}';const __USER_SIG='signed-{who}';</script>{shown}")
        if method == "GET" and path in ("/meetings", "/workspaces", "/library"):
            kind = {"/meetings": "meeting", "/workspaces": "workspace"}.get(path)  # none: the library lists every kind
            return self.reply(200, [{"id": number, **item} for number, item in app.items.items()
                                    if kind in (None, item["kind"])
                                    and (item["owner"] == who or fault == f"{path} shows it")])
        if method == "POST" and re.fullmatch(r"/workspaces|/analyze-text|/workspaces/\d+/documents", path):
            return self.make(who, path, body)
        if path == "/v1/chat/turn":
            return self.assistant(who, json.loads(body))
        if path.startswith("/library/share"):
            return self.share(who, method, path, body)
        for what, wanted, pattern in ROUTES:
            found = re.fullmatch(re.sub(r"{(\w+)}", r"(?P<\1>\\d+)", pattern), path)
            if found and wanted == method:
                numbers = [int(number) for number in found.groups()]
                return self.door(who, signed, what, numbers, body)
        self.reply(405)

    def add(self, **item):
        number = next(self.server.numbers)  # a number is never used twice, even after its item is deleted
        self.server.items[number] = item
        return number

    def make(self, who, path, body):
        if path == "/workspaces":
            return self.reply(200, {"id": self.add(kind="workspace", owner=who, text=json.loads(body)["name"])})
        if path != "/analyze-text":
            data = body.partition("\r\n\r\n")[2].rpartition("\r\n--")[0]
            text = "".join(re.findall(r"\((.*?)\) Tj", data)) if self.server.fault != "never read" else None
            damaged = not data.endswith("%%EOF\n") and self.server.fault != "not marked"
            name = re.search(r'filename="(.*?)"', body)[1]
            number = self.add(kind="document", owner=who, text=text, data=data, damaged=damaged, title=name)
            return self.reply(200, {"id": number})
        if self.server.fault == "no meeting":
            return self.reply(200, json.dumps({"error": "Failed to save meeting"}) + "\n")
        number = self.add(kind="meeting", owner=who, text=json.loads(body)["text"], title="", lent=None)
        self.reply(200, '{"status": "Working"}\n' + json.dumps({"result": {"id": number}}) + "\n")

    def reaches(self, who, what, number):
        item = self.server.items.get(number)
        if item is None or self.server.fault == f"own: {what}":
            return False
        return item["owner"] == who or self.server.fault == what

    def assistant(self, who, asked):
        numbers = [*asked.get("meeting_ids", []), *asked.get("include_document_ids", [])]
        if not numbers and self.server.fault == "assistant knows all":
            numbers = list(self.server.items)
        elif not all(self.reaches(who, ASSISTANT["include_document_ids" in asked], number) for number in numbers):
            return self.reply(404)
        if not self.server.answers:
            return self.reply(502, {"detail": "no AI service"})
        self.reply(200, {"content": " ".join(str(self.server.items[number]["text"]) for number in numbers)})

    def share(self, who, method, path, body):
        app = self.server
        if method == "POST":
            asked = json.loads(body)
            item = app.items.get(asked["content_id"])
            if item is None or item["owner"] != who and app.fault != f"share the {asked['content_type']}":
                return self.reply(404)
            item["lent"] = asked["share_with_email"]
            return self.reply(200, {"ok": True})
        number = int(path.rsplit("/", 1)[1])
        if number not in app.items:
            return self.reply(404)
        if method == "GET":
            return self.reply(200, [{"id": number}] if app.items[number]["lent"] else [])
        if app.fault != "stays shared":
            app.items[number]["lent"] = None
        self.reply(200, {"ok": True})

    def door(self, who, signed, what, numbers, body):
        app, fault = self.server, self.server.fault
        number = numbers[-1]
        item = app.items.get(number)
        allowed = all(self.reaches(who, what, each) for each in numbers)
        if not signed and fault == "links open to all" and item:
            allowed = True
        lent = item and item.get("lent") == who
        if lent and (what == "open the meeting" or fault == "shared can be renamed"):
            allowed = True
        quietly = fault == f"quietly: {what}" and item  # says no, but does it
        if not allowed and not quietly:
            return self.reply(404)
        if what == "remove the workspace":
            if fault == "stays":
                return self.reply(500)
            app.removed.append(number)
        elif what.startswith("delete"):
            del app.items[number]
        elif what == "rename the meeting":
            item["title"] = json.loads(body)["title"]
        elif what == "turn the document's pages" and item["damaged"] and fault != "cut PDF turned":
            return self.reply(422)
        if not allowed:
            return self.reply(404)
        if what == "open the document's file":
            return self.reply(200, item["data"] + ("changed" if fault == "cut PDF changed" and item["damaged"] else ""))
        self.reply(200, {**item, "extracted_text": item["text"], "is_damaged": item.get("damaged")}
                   if what in ("open the meeting", "open the document") else
                   [each for each in app.items.values() if each["owner"] == item["owner"]])


class TheCheck(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SCRIPT.exists(), "acceptance/two_people_stay_apart.py is missing")
        spec = importlib.util.spec_from_file_location("two_people_stay_apart", SCRIPT)
        self.script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.script)

    def start(self, handler):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server, f"http://127.0.0.1:{server.server_port}"

    def run_check(self, fault="", up=200, form_site=None, visitors=("One", "Two"), answers=True, **logins):
        app, app_address = self.start(App)
        sign_in, sign_in_address = self.start(SignIn)
        app.fault, app.sign_in, app.answers = fault, sign_in_address, answers
        app.items, app.removed, app.numbers = {}, [], itertools.count(100)
        self.script.SECONDS_TO_READ_PDF = 0
        sign_in.app, sign_in.up, sign_in.seen = app_address, up, []
        sign_in.form_site = sign_in_address if form_site is None else form_site
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            result = self.script.run(app_address, sign_in_address, {**LOGINS, **logins}, visitors)
        self.said, self.app, self.sign_in = said.getvalue(), app, sign_in
        for secret in (ONE, TWO, "signed-"):
            self.assertNotIn(secret, self.said)
        return result

    def assert_all_removed(self):
        made = [number for number, item in self.app.items.items() if item["kind"] == "workspace"]
        self.assertEqual(self.app.removed, made)

    def test_it_passes_when_people_stay_apart(self):
        result = self.run_check()
        self.assertEqual(result, 0, self.said)
        self.assertIn("PASSED", self.said)
        self.assertNotIn("WRONG", self.said)
        self.assertEqual({item["kind"] for item in self.app.items.values()}, {"workspace"}, "items stay behind")
        self.assertEqual(len(self.app.removed), 2)
        self.assert_all_removed()

    def assert_it_catches(self, fault, line):
        """The run fails, and one of its WRONG lines says this."""
        with self.subTest(fault=fault):
            self.assertEqual(self.run_check(fault), 1)
            self.assertRegex(self.said, f"WRONG .*{line}")
            self.assertNotIn("PASSED", self.said)
            self.assertEqual(len(self.app.removed), 2)

    def test_it_tries_every_door(self):
        self.assertEqual({door[0] for door in self.script.DOORS}, DOORS)

    def test_it_fails_when_a_door_is_open_to_a_visitor(self):
        for door in DOORS:
            self.assert_it_catches(door, f"tries to {door}, (One|Two)'s: 200")

    def test_it_fails_when_a_door_is_closed_to_the_owner(self):
        for door in DOORS:
            if door == "open the document":  # the script waits at this door for the app to read the PDF
                continue
            self.assert_it_catches(f"own: {door}", f"tries to {door}, own: 404")

    def test_it_fails_when_a_refused_change_is_made_anyway(self):
        self.assert_it_catches("quietly: rename the meeting", "tries to open the meeting, own: 200")
        self.assert_it_catches("quietly: delete the meeting", "shares own meeting: 404")
        self.assert_it_catches("quietly: delete the document", "tries to open the document, own: 404")

    def test_it_fails_when_something_leaks_or_can_be_shared(self):
        for fault, line in (("links open to all", "follows a link to (One|Two)'s file: 200"),
                            ("/meetings shows it", "meeting list, (One|Two)'s"),
                            ("/workspaces shows it", "workspace list, (One|Two)'s"),
                            ("/library shows it", "library, (One|Two)'s"),
                            ("page shows it", "opens the page at (One|Two)'s"),
                            ("assistant knows all", "asks the assistant about everything"),
                            ("share the meeting", "tries to share (One|Two)'s meeting: 200"),
                            ("share the document", "tries to share (One|Two)'s document: 200"),
                            ("join the workspace", "tries to join (One|Two)'s workspace: 200"),
                            ("shared can be renamed", "tries to rename the shared meeting: 200"),
                            ("stays shared", "opens the meeting after it was taken back: 200")):
            self.assert_it_catches(fault, line)

    def test_it_fails_when_a_cut_off_pdf_is_treated_as_whole(self):
        for fault, line in (("not marked", "marked as damaged: False"), ("cut PDF turned", "turn the cut-off PDF: 200"),
                            ("cut PDF changed", "is as it was uploaded: 200")):
            self.assert_it_catches(fault, line)

    def test_without_the_ai_service_only_the_answers_are_left_out(self):
        self.assertEqual(self.run_check(answers=False), 0, self.said)
        self.assertIn("NOT CHECKED: 6 answers", self.said)
        self.assertIn("NOT CHECKED One asks the assistant about everything: 502", self.said)
        self.assertNotIn("WRONG", self.said)
        for door in ASSISTANT:
            self.assertEqual(self.run_check(door, answers=False), 1)
            self.assertRegex(self.said, f"WRONG .*tries to {door}, (One|Two)'s: 502")

    def test_it_stops_when_the_app_never_reads_the_pdf(self):
        self.assertEqual(self.run_check("never read"), 1)
        self.assertIn("One: the app didn't read the PDF", self.said)
        self.assert_all_removed()

    def test_it_fails_when_no_meeting_is_made_and_still_removes_the_workspace(self):
        self.assertEqual(self.run_check("no meeting"), 1)
        self.assertIn("no meeting", self.said)
        self.assertEqual(len(self.app.removed), 1)
        self.assert_all_removed()

    def test_it_fails_when_the_test_workspace_stays_behind(self):
        self.assertEqual(self.run_check("stays"), 1)
        self.assertIn("was not removed", self.said)

    def test_a_missing_login_is_named_and_nothing_is_asked(self):
        for name in LOGINS:
            with self.subTest(name=name):
                self.assertEqual(self.run_check(**{name: ""}), 1)
                self.assertIn(name, self.said)
                self.assertEqual((self.app.items, self.sign_in.seen), ({}, []))

    def test_one_person_twice_is_refused(self):
        self.assertEqual(self.run_check(JOURNEY_MEMBER_TWO_EMAIL=" One@example.invalid "), 1)
        self.assertIn("same person", self.said)

    def test_a_refused_sign_in_fails(self):
        self.assertEqual(self.run_check(JOURNEY_MEMBER_TWO_PASSWORD="made-up-but-wrong"), 1)
        self.assertIn("Two: sign-in was not accepted", self.said)
        self.assert_all_removed()

    def test_no_password_is_sent_to_another_site_or_for_another_client(self):
        self.assertEqual(self.run_check(form_site="http://127.0.0.1:9"), 1)
        self.assertEqual(self.sign_in.seen, [])
        self.assertEqual(self.run_check("other client"), 1)
        self.assertIn("somebody-else", self.said)
        self.assertEqual(self.sign_in.seen, [])

    def test_a_sign_in_service_that_is_down_is_named(self):
        self.assertEqual(self.run_check(up=503), 1)
        self.assertIn("503", self.said)
        self.assertEqual(self.app.items, {})
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            self.assertEqual(self.script.run("http://127.0.0.1:9", "http://127.0.0.1:9", LOGINS), 1)
        self.assertIn("can't reach http://127.0.0.1:9", said.getvalue())

    def test_one_visitor_tries_the_other_meeting_and_both_open_their_own(self):
        for visitor, other in (("One", "Two"), ("Two", "One")):
            with self.subTest(visitor=visitor):
                self.assertEqual(self.run_check(visitors=(visitor,)), 0)
                self.assertIn(f"{visitor} tries to open the meeting, {other}'s: 404", self.said)
                self.assertNotIn(f"{visitor}'s:", self.said)
                self.assertIn(f"{other} tries to open the meeting, own: 200", self.said)
                self.assertEqual(self.run_check("open the meeting", visitors=(visitor,)), 1)
                self.assert_all_removed()

    def test_it_asks_the_sandbox_and_the_test_site_only(self):
        sandbox, test_site = self.script.SANDBOX, self.script.TEST_SITE
        self.assertIn("-sandbox-", sandbox)
        asked = []
        self.script.run = lambda app, visitors: asked.append((app, visitors)) or 0
        with contextlib.redirect_stdout(io.StringIO()) as said:
            for wrong in ("https://example.invalid",), ("",), (f"{sandbox}.example.invalid",), (sandbox, "Three"):
                self.assertEqual(self.script.main(*wrong), 1)
        self.assertIn("https://example.invalid", said.getvalue())
        self.assertEqual(asked, [])
        for right in (), (f"{sandbox}/", "Two"), (test_site, "One"):
            self.assertEqual(self.script.main(*right), 0)
        self.assertEqual(asked, [(sandbox, ("One", "Two")), (sandbox, ("Two",)), (test_site, ("One",))])


if __name__ == "__main__":
    unittest.main()
