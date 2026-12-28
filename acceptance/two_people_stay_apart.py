"""Two people sign in to the sandbox copy, and neither can open the other's meeting.

Run as a file: python3 acceptance/two_people_stay_apart.py [address] [One or Two]. The two files in journeys/ run it,
each with one person as the visitor; with no person named, both visit each other. Standard library only, no browser. It
talks to the real sandbox and the real sign-in service, so it is not part of tests/, which runs without logins. Any
address but the sandbox's is refused. The four names in LOGINS must be set; a missing one fails the run. Passwords are
sent to the sign-in service only and are never printed.
"""
import http.cookiejar
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
from html.parser import HTMLParser

SANDBOX = "https://meeting-analyzer-sandbox-eric-j-lysenko-0ac57a4e71636772.olympus-ai.cloud"
SIGN_IN = "https://ubuntu.desmana-truck.ts.net:9090"
CLIENT = "meeting-analyzer-sandbox"
LOGINS = (("JOURNEY_MEMBER_ONE_EMAIL", "JOURNEY_MEMBER_ONE_PASSWORD"),
          ("JOURNEY_MEMBER_TWO_EMAIL", "JOURNEY_MEMBER_TWO_PASSWORD"))
NAMES = ("One", "Two")
SECONDS = 30
SECONDS_TO_WRITE_NOTES = 300  # the app sums a meeting up before it saves it


class Stop(Exception):
    """The run can't go on; the text says why."""


class SignInForm(HTMLParser):
    """The form with a password box: where it goes and the hidden values it carries."""

    def __init__(self, page):
        super().__init__()
        self.address, self.values, self.has_password = "", {}, False
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "form" and not self.has_password:
            self.address, self.values = attrs.get("action") or "", {}
        elif tag == "input" and attrs.get("type") == "password":
            self.has_password = True
        elif tag == "input" and attrs.get("type") == "hidden" and attrs.get("name"):
            self.values[attrs["name"]] = attrs.get("value") or ""


def site(address):
    parts = urllib.parse.urlsplit(address)
    return f"{parts.scheme}://{parts.netloc}"


class Person:
    """One signed-in person with cookies of their own."""

    def __init__(self, name, app):
        self.name, self.app, self.workspace, self.meeting = name, app, None, None
        self.words = f"apart-{uuid.uuid4().hex}"  # only this person's meeting holds these words
        cookies = urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
        self.opener = urllib.request.build_opener(cookies)
        self.signature = {}  # the app's page signs its requests with these; links carry only the cookies

    def fetch(self, address, data=None, headers=None, method=None, seconds=SECONDS):
        """Give the answer's number, text and final address. A site that can't be reached stops the run."""
        request = urllib.request.Request(address, data, headers or {}, method=method)
        try:
            with self.opener.open(request, timeout=seconds) as answer:
                return answer.status, answer.read().decode(errors="replace"), answer.url
        except urllib.error.HTTPError as answer:
            return answer.code, answer.read().decode(errors="replace"), answer.url
        except OSError as problem:
            raise Stop(f"can't reach {site(address)}: {problem}") from None

    def ask(self, method, path, body=None, seconds=SECONDS):
        """Ask the way the app's page does."""
        data = None if body is None else json.dumps(body).encode()
        headers = {**self.signature, **({"Content-Type": "application/json"} if data else {})}
        return self.fetch(self.app + path, data, headers, method, seconds)[:2]

    def follow(self, path):
        """Ask the way a link does."""
        return self.fetch(self.app + path)[:2]

    def sign_in(self, sign_in, email, password):
        _, page, address = self.fetch(self.app + "/auth/login")
        if site(address) != sign_in:
            raise Stop(f"{self.name}: /auth/login led to {site(address)}, not to {sign_in}")
        client = urllib.parse.parse_qs(urllib.parse.urlsplit(address).query).get("client_id")
        if client != [CLIENT]:
            raise Stop(f"{self.name}: the app signs in as client {client}, not {CLIENT}")
        form = SignInForm(page)
        action = urllib.parse.urljoin(address, form.address)
        if not form.has_password or site(action) != sign_in:
            raise Stop(f"{self.name}: the sign-in page has no password form of its own")
        fields = {**form.values, "username": email, "password": password}
        address = self.fetch(action, urllib.parse.urlencode(fields).encode())[2]
        if site(address) != site(self.app) or self.follow("/meetings")[0] != 200:
            raise Stop(f"{self.name}: sign-in was not accepted; it ended on {site(address)}")
        signed = re.search(r"__USER_ID='([^']+)';const __USER_SIG='([^']+)'", self.follow("/")[1])
        if not signed:
            raise Stop(f"{self.name}: the page doesn't say who is signed in")
        self.signature = {"X-User-Id": signed[1], "X-User-Sig": signed[2]}

    def make_meeting(self):
        status, text = self.ask("POST", "/workspaces", {"name": f"Test {self.words}"})
        if status != 200:
            raise Stop(f"{self.name}: making a workspace gave {status}")
        self.workspace = json.loads(text)["id"]
        said = {"text": f"This is a test meeting. The code word is {self.words}.", "workspace_id": self.workspace}
        status, text = self.ask("POST", "/analyze-text", said, SECONDS_TO_WRITE_NOTES)
        lines = [json.loads(line) for line in text.splitlines() if line.strip()] if status == 200 else []
        self.meeting = next((line["result"]["id"] for line in lines if "result" in line), None)
        if self.meeting is None:
            raise Stop(f"{self.name}: making a meeting gave {status} and no meeting")

    def clean_up(self):
        """Remove the workspace; the app removes the meetings in it too."""
        return self.workspace is None or self.ask("DELETE", f"/workspaces/{self.workspace}")[0] == 200

    def numbers(self, path):
        status, text = self.ask("GET", path)
        if status != 200:
            raise Stop(f"{self.name}: {path} gave {status}")
        return [item["id"] for item in json.loads(text)]


def compare(person, owner):
    """Yield (what was checked, whether it is right) for this person and the owner's meeting."""
    mine = person is owner
    whose = "own" if mine else f"{owner.name}'s"
    wanted = 200 if mine else 404
    for way, (status, text) in (("asks for", person.ask("GET", f"/meetings/{owner.meeting}")),
                                ("follows a link to", person.follow(f"/meetings/{owner.meeting}"))):
        yield f"{person.name} {way} {whose} meeting: {status}", status == wanted and (owner.words in text) == mine
    status, _ = person.ask("GET", f"/workspaces/{owner.workspace}/meetings")
    yield f"{person.name} asks for {whose} workspace: {status}", status == wanted
    yield f"{person.name}'s meeting list, {whose} meeting", (owner.meeting in person.numbers("/meetings")) == mine
    listed = owner.workspace in person.numbers("/workspaces")
    yield f"{person.name}'s workspace list, {whose} workspace", listed == mine
    status, text = person.follow(f"/?w={owner.workspace}")
    yield f"{person.name} opens the page at {whose} workspace: {status}", status == 200 and owner.words not in text


def run(app=SANDBOX, sign_in=SIGN_IN, env=os.environ, visitors=NAMES):
    """Give the number for the shell: 0 when every check is right. Only visitors try the other person's meeting."""
    missing = [name for pair in LOGINS for name in pair if not env.get(name)]
    if missing:
        print("FAILED: not set:", ", ".join(missing))
        return 1
    if env[LOGINS[0][0]].strip().lower() == env[LOGINS[1][0]].strip().lower():
        print("FAILED: both logins are the same person")
        return 1
    people, wrong = [Person(name, app) for name in NAMES], 0
    try:
        for address in (f"{sign_in}/realms/mycluster/.well-known/openid-configuration", f"{app}/health"):
            status = people[0].fetch(address)[0]
            if status != 200:
                raise Stop(f"{site(address)} answered {status}")
            print("ok     reached", site(address))
        for person, (email, password) in zip(people, LOGINS):
            person.sign_in(sign_in, env[email], env[password])
            person.make_meeting()
            print("ok    ", person.name, "signed in and made a meeting")
        for person in people:
            others = [other for other in people if other is not person and person.name in visitors]
            for owner in (person, *others):
                for what, right in compare(person, owner):
                    wrong += not right
                    print("ok    " if right else "WRONG ", what)
    except Stop as why:
        wrong += 1
        print("FAILED:", why)
    finally:
        for person in people:
            try:
                removed = person.clean_up()
            except Stop:
                removed = False
            if not removed:
                wrong += 1
                print(f"WRONG  {person.name}'s test workspace {person.workspace} was not removed")
    print("FAILED" if wrong else f"PASSED: {' and '.join(visitors)} can't open the other person's meeting")
    return 1 if wrong else 0


def main(address=SANDBOX, *visitors):
    if address.rstrip("/") != SANDBOX or not set(visitors) <= set(NAMES):
        print(f"FAILED: this check is for {SANDBOX} and the people {NAMES} only, not for {address} {visitors}")
        return 1
    return run(visitors=visitors or NAMES)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
