"""The check in acceptance/what_the_assistant_is_sent.py passes on an app that sends the AI service the asking person's
items only, and fails on every other.

Run as a file: python3 tests/test_what_the_assistant_is_sent_can_fail.py. Standard library only: the made-up app and
sign-in service of test_two_people_check_can_fail.py answer on this computer, and the check itself plays the AI service.
"""
import contextlib
import importlib.util
import io
import itertools
import re
import socket
import sys
import unittest
import urllib.request
from pathlib import Path

import test_two_people_check_can_fail as made_up

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "acceptance/what_the_assistant_is_sent.py"
STREAM = "/v1/chat/turn/stream"
HERE, ELSEWHERE = "http://127.0.0.1:9", "https://example.invalid"


class App(made_up.App):
    """The made-up app, with an assistant that asks the AI service. server.fault names the one thing it does wrong."""

    def answer(self, method):
        self.route = self.path
        if self.path == STREAM:
            self.path = "/v1/chat/turn"
        if self.path.endswith("/chat/sessions"):
            self.sent()
            return self.reply(200, {"id": 1})
        super().answer(method)

    def tell(self, text):
        """Send this to the AI service."""
        if self.server.fault != "another AI service":
            urllib.request.urlopen(self.server.ai_service, text.encode(), timeout=10).close()

    def make(self, who, path, body):
        if path == "/analyze-text":
            self.tell(body)
        super().make(who, path, body)

    def assistant(self, who, asked):
        items, fault = self.server.items, self.server.fault
        if fault == "only the stream sends all" and self.route == STREAM:
            fault = "sends all names"
        picked = [*asked.get("meeting_ids", []), *asked.get("include_document_ids", [])]
        strange = [number for number in (asked["workspace_id"], *picked) if items[number]["owner"] != who]
        refused = strange and fault != f"lets in a {items[strange[0]]['kind']}"
        if refused and fault != "refuses too late":
            return self.reply(404)
        names = [item["title"] for item in items.values()
                 if item["kind"] == "document" and (item["owner"] == who or fault == "sends all names")]
        found = [items[number]["text"] for number in (items if picked and fault == "search finds all" else picked)]
        sent = [*(names if fault != "own names left out" else []), *(found if fault != "own items left out" else []),
                *([asked["message"]] if fault != "question left out" else [])]
        self.tell("\n".join(sent))
        said = " ".join(item["text"] for item in items.values()) if fault == "answers from memory" else "Noted."
        self.reply(404 if refused else 200, said)


class TheCheck(unittest.TestCase):
    start = made_up.TheCheck.start

    def setUp(self):
        self.assertTrue(SCRIPT.exists(), "acceptance/what_the_assistant_is_sent.py is missing")
        sys.path.insert(0, str(SCRIPT.parent))
        self.addCleanup(sys.path.remove, str(SCRIPT.parent))
        spec = importlib.util.spec_from_file_location("what_the_assistant_is_sent", SCRIPT)
        self.script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.script)
        self.script.SECONDS_OF_QUIET = 0

    def run_check(self, fault="", **logins):
        app, app_address = self.start(App)
        sign_in, sign_in_address = self.start(made_up.SignIn)
        with socket.create_server(("127.0.0.1", 0)) as free:
            port = free.getsockname()[1]
        app.fault, app.sign_in, app.ai_service = fault, sign_in_address, f"http://127.0.0.1:{port}/"
        app.items, app.removed, app.numbers = {}, [], itertools.count(100)
        sign_in.app, sign_in.up, sign_in.seen, sign_in.form_site = app_address, 200, [], sign_in_address
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            result = self.script.run(app_address, sign_in_address, port, {**made_up.LOGINS, **logins})
        self.said, self.app, self.sign_in = said.getvalue(), app, sign_in
        for secret in (made_up.ONE, made_up.TWO, "signed-", "apart-"):
            self.assertNotIn(secret, self.said)
        return result

    def test_it_passes_when_only_own_items_are_sent(self):
        self.assertEqual(self.run_check(), 0, self.said)
        self.assertIn("PASSED", self.said)
        self.assertNotIn("WRONG", self.said)
        # Two people on two routes: five questions with two checks each, and three that must be refused.
        self.assertEqual(len(re.findall("^ok ", self.said, re.M)), 2 * 2 * (5 * 2 + 3))
        self.assertEqual(len(self.app.removed), 2)

    def test_it_fails_on_every_leak_and_on_every_empty_request(self):
        theirs, own = "nothing of (One|Two)'s", "(One|Two)'s own in it"
        for fault, line in (("sends all names", f"with nothing picked, /v1/chat/turn: 200, .*{theirs}"),
                            ("only the stream sends all", f"by voice, {STREAM}: 200, .*{theirs}"),
                            ("search finds all", f"with all own items picked, .*{theirs}"),
                            ("answers from memory", f"in a chat, .*{theirs}"),
                            ("lets in a meeting", "about (One|Two)'s meeting, .*: 200"),
                            ("lets in a document", "about (One|Two)'s document, .*: 200"),
                            ("lets in a workspace", "in (One|Two)'s workspace, .*: 200"),
                            ("refuses too late", "about (One|Two)'s meeting, .*: 404, [1-9]"),
                            ("own names left out", f"with nothing picked, .*{own}"),
                            ("own items left out", f"with all own items picked, .*{own}"),
                            ("question left out", f"by voice, .*{own}")):
            with self.subTest(fault=fault):
                self.assertEqual(self.run_check(fault), 1)
                self.assertRegex(self.said, f"WRONG .*{line}")
                self.assertNotIn("PASSED", self.said)
                self.assertEqual(len(self.app.removed), 2)

    def test_it_says_which_route_leaks(self):
        self.run_check("only the stream sends all")
        self.assertNotRegex(self.said, "WRONG .*/v1/chat/turn:")

    def test_it_fails_when_the_app_uses_another_ai_service(self):
        self.assertEqual(self.run_check("another AI service"), 1)
        self.assertIn("doesn't send to the stand-in", self.said)

    def test_it_fails_when_a_test_workspace_stays_behind(self):
        self.assertEqual(self.run_check("stays"), 1)
        self.assertIn("was not removed", self.said)

    def test_a_missing_login_is_named_and_nothing_is_asked(self):
        self.assertEqual(self.run_check(JOURNEY_MEMBER_TWO_PASSWORD=""), 1)
        self.assertIn("JOURNEY_MEMBER_TWO_PASSWORD", self.said)
        self.assertEqual((self.app.items, self.sign_in.seen), ({}, []))

    def test_it_refuses_every_address_but_this_computer(self):
        for app, sign_in in ((ELSEWHERE, HERE), (HERE, ELSEWHERE), ("http://127.0.0.1.example.invalid", HERE)):
            with self.subTest(app=app, sign_in=sign_in), contextlib.redirect_stdout(io.StringIO()) as said:
                self.assertEqual(self.script.run(app, sign_in, 0, made_up.LOGINS), 1)
                self.assertIn("only for a private copy", said.getvalue())


if __name__ == "__main__":
    unittest.main()
