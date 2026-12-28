"""The check in acceptance/two_people_stay_apart.py passes on an app that keeps people apart, and fails on every other.

Run as a file: python3 tests/test_two_people_check_can_fail.py. Standard library only: a made-up app and a made-up
sign-in service answer on this computer. No real address is asked and no real login is used.
"""
import contextlib
import http.server
import importlib.util
import io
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


class App(Answering):
    """The app. server.fault names the one thing it does wrong."""

    def do_GET(self):
        self.answer("GET")

    def do_POST(self):
        self.answer("POST")

    def do_DELETE(self):
        self.answer("DELETE")

    def answer(self, method):
        app, fault = self.server, self.server.fault
        parts = urllib.parse.urlsplit(self.path)
        path, body = parts.path, self.sent()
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
            shown = "".join(meeting[1] for meeting in app.meetings.values()) if fault == "page shows it" else ""
            return self.reply(200, f"<script>const __USER_ID='{who}';const __USER_SIG='signed-{who}';</script>{shown}")
        if path == "/workspaces" and method == "POST":
            app.workspaces[len(app.workspaces) + 1] = who
            return self.reply(200, {"id": len(app.workspaces)})
        if path == "/analyze-text":
            if fault == "no meeting":
                return self.reply(200, json.dumps({"error": "Failed to save meeting"}) + "\n")
            asked = json.loads(body)
            number = 100 + len(app.meetings)
            app.meetings[number] = (who, asked["text"], asked["workspace_id"])
            return self.reply(200, '{"status": "Working"}\n' + json.dumps({"result": {"id": number}}) + "\n")
        lists = {"/meetings": ("list shows it", {n: m[0] for n, m in app.meetings.items()}),
                 "/workspaces": ("workspaces show it", app.workspaces)}
        if path in lists:
            leak, owners = lists[path]
            return self.reply(200, [{"id": n} for n, owner in owners.items() if owner == who or fault == leak])
        kind, number = path.strip("/").split("/")[:2]
        number = int(number)
        owner = app.meetings[number][0] if kind == "meetings" else app.workspaces.get(number)
        if method == "DELETE":
            if owner != who or fault == "stays":
                return self.reply(500)
            app.removed.append(number)
            return self.reply(200, {"ok": True})
        opens = owner == who or (fault == "links open to all" and not signed)
        if fault == f"{kind} open to all":
            opens = True
        elif fault == f"own {kind} closed":
            opens = False
        if not opens:
            return self.reply(404)
        self.reply(200, {"transcript": app.meetings[number][1]} if kind == "meetings" else [])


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

    def run_check(self, fault="", up=200, form_site=None, visitors=("One", "Two"), **logins):
        app, app_address = self.start(App)
        sign_in, sign_in_address = self.start(SignIn)
        app.fault, app.sign_in = fault, sign_in_address
        app.workspaces, app.meetings, app.removed = {}, {}, []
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
        self.assertEqual(self.app.removed, list(self.app.workspaces))

    def test_it_passes_when_people_stay_apart(self):
        result = self.run_check()
        self.assertEqual(result, 0, self.said)
        self.assertIn("PASSED", self.said)
        self.assertEqual(len(self.app.meetings), 2)
        self.assertEqual(len(self.app.removed), 2)

    def test_it_fails_when_something_leaks_or_the_own_meeting_is_closed(self):
        for fault in ("links open to all", "meetings open to all", "workspaces open to all", "list shows it",
                      "workspaces show it", "page shows it", "own meetings closed", "own workspaces closed"):
            with self.subTest(fault=fault):
                self.assertEqual(self.run_check(fault), 1)
                self.assertIn("WRONG", self.said)
                self.assertNotIn("PASSED", self.said)
                self.assertEqual(len(self.app.removed), 2)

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
                self.assertEqual((self.app.workspaces, self.sign_in.seen), ({}, []))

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
        self.assertEqual(self.app.workspaces, {})
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            self.assertEqual(self.script.run("http://127.0.0.1:9", "http://127.0.0.1:9", LOGINS), 1)
        self.assertIn("can't reach http://127.0.0.1:9", said.getvalue())

    def test_one_visitor_tries_the_other_meeting_and_both_open_their_own(self):
        for visitor, other in (("One", "Two"), ("Two", "One")):
            with self.subTest(visitor=visitor):
                self.assertEqual(self.run_check(visitors=(visitor,)), 0)
                self.assertIn(f"{visitor} asks for {other}'s meeting: 404", self.said)
                self.assertNotIn(f"{other} asks for {visitor}'s meeting", self.said)
                self.assertIn(f"{other} asks for own meeting: 200", self.said)
                self.assertEqual(self.run_check("meetings open to all", visitors=(visitor,)), 1)
                self.assert_all_removed()

    def test_it_asks_the_sandbox_only(self):
        self.assertIn("-sandbox-", self.script.SANDBOX)
        asked = []
        self.script.run = lambda **how: asked.append(how["visitors"]) or 0
        with contextlib.redirect_stdout(io.StringIO()) as said:
            for wrong in (("https://example.invalid",), ("",), (self.script.SANDBOX, "Three")):
                self.assertEqual(self.script.main(*wrong), 1)
        self.assertIn("https://example.invalid", said.getvalue())
        self.assertEqual(asked, [])
        self.assertEqual(self.script.main(), 0)
        self.assertEqual(self.script.main(self.script.SANDBOX + "/", "Two"), 0)
        self.assertEqual(asked, [("One", "Two"), ("Two",)])

    def test_each_journey_file_sends_its_own_visitor(self):
        for name in ("One", "Two"):
            text = (ROOT / f"journeys/member-{name.lower()}-stays-out.spec.ts").read_text(encoding="utf-8")
            self.assertIn(f"role: 'member-{name.lower()}'", text)
            self.assertIn(f"[script, baseURL, '{name}']", text)
            self.assertNotIn("page", re.findall(r"async \(\{(.*?)\}\)", text)[0])


if __name__ == "__main__":
    unittest.main()
