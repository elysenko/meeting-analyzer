"""Two people sign in, and neither can reach the other's meeting or document.

Each makes a meeting and uploads a PDF. A visitor tries every way in DOORS on the other person's items and must be
refused; then the owner does the same and must succeed, which also shows the visitor changed nothing. Last, a PDF with
its end cut off must stay as it was uploaded, and turning its pages must be refused. Without the AI service, what the
assistant would say is reported as NOT CHECKED; a visitor's question about the owner's items must still be refused.

Run as a file: python3 acceptance/two_people_stay_apart.py [address] [One or Two]. The two files in journeys/ run it,
each with one person as the visitor; with no person named, both visit each other. Standard library only, no browser. It
talks to a real copy of the app and the real sign-in service, so it is not part of tests/, which runs without logins.
Any address but the sandbox's and the test site's is refused. Real people's items may be there: the check asks only for
items it made itself, removes them at the end, and prints no text the app sends back. The four names in LOGINS must be
set; a missing one fails the run. Passwords are sent to the sign-in service only and are never printed.
"""
import http.cookiejar
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from html.parser import HTMLParser

SANDBOX = "https://meeting-analyzer-sandbox-eric-j-lysenko-0ac57a4e71636772.olympus-ai.cloud"
TEST_SITE = "https://meeting-analyzer-4dfedbe2a159bf11.olympus-ai.cloud"
SIGN_IN = "https://ubuntu.desmana-truck.ts.net:9090"
CLIENT = "meeting-analyzer-sandbox"  # the sandbox's own; the test site's is not settled, so it is not compared there
LOGINS = (("JOURNEY_MEMBER_ONE_EMAIL", "JOURNEY_MEMBER_ONE_PASSWORD"),
          ("JOURNEY_MEMBER_TWO_EMAIL", "JOURNEY_MEMBER_TWO_PASSWORD"))
NAMES = ("One", "Two")
SECONDS = 30
SECONDS_TO_WRITE_NOTES = 300  # the app sums a meeting up before it saves it
SECONDS_TO_READ_PDF = 180  # the app reads an uploaded file after it has answered
SECONDS_TO_ANSWER = 120
NO_ANSWER = 502  # the app let the question in, then got nothing from the AI service
RENAMED = "Renamed by the check"
QUESTION = "Which code word starts with apart-? Give the whole word exactly as it is written."

# (what is tried, method, address, message, whether the owner's answer holds the owner's words). {names} are filled in;
# {home} is the workspace of the person who tries, and {title} holds that person's words.
DOORS = (
    ("open the meeting", "GET", "/meetings/{meeting}", None, True),
    ("list the workspace's meetings", "GET", "/workspaces/{workspace}/meetings", None, False),
    ("list the workspace's documents", "GET", "/workspaces/{workspace}/documents", None, True),
    ("open the document", "GET", "/workspaces/{workspace}/documents/{document}", None, True),
    ("open the document's file", "GET", "/documents/{document}/raw", None, False),
    ("download the document", "GET", "/workspaces/{workspace}/documents/{document}/download", None, False),
    ("see the document's preview", "GET", "/documents/{document}/preview", None, False),
    ("rename the meeting", "PATCH", "/meetings/{meeting}", {"title": "{title}"}, False),
    ("move the meeting", "PATCH", "/meetings/{meeting}/workspace", {"workspace_id": "{home}"}, False),
    ("turn the document's pages", "POST", "/workspaces/{workspace}/documents/{document}/rotate-pages",
     {"degrees": 90}, False),
    ("ask the assistant about the meeting", "POST", "/v1/chat/turn",
     {"workspace_id": "{home}", "message": QUESTION, "meeting_ids": ["{meeting}"]}, True),
    ("ask the assistant about the document", "POST", "/v1/chat/turn",
     {"workspace_id": "{home}", "message": QUESTION, "include_document_ids": ["{document}"]}, True),
    ("delete the document", "DELETE", "/workspaces/{workspace}/documents/{document}", None, False),
    ("delete the meeting", "DELETE", "/meetings/{meeting}", None, False),
)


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


def pdf(words):
    """A one-page PDF that says these words."""
    drawn = f"BT /F1 12 Tf 40 700 Td (The code word is {words}.) Tj ET".encode()
    parts = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
             b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
             b"<</Length %d>>stream\n%s\nendstream" % (len(drawn), drawn),
             b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    data, starts = b"%PDF-1.4\n", []
    for number, part in enumerate(parts, 1):
        starts.append(b"%010d 00000 n \n" % len(data))
        data += b"%d 0 obj%s\nendobj\n" % (number, part)
    table = b"xref\n0 6\n0000000000 65535 f \n" + b"".join(starts)
    return data + table + b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n" % len(data)


def site(address):
    parts = urllib.parse.urlsplit(address)
    return f"{parts.scheme}://{parts.netloc}"


class Person:
    """One signed-in person with cookies of their own."""

    def __init__(self, name, app):
        self.name, self.app, self.workspace, self.meeting, self.document = name, app, None, None, None
        self.words = f"apart-{uuid.uuid4().hex[:12]}"  # only this person's items hold these words
        cookies = urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
        self.opener = urllib.request.build_opener(cookies)
        # Cloudflare, in front of the sites, answers 403 to the name Python gives itself.
        self.opener.addheaders = [("User-Agent", "meeting-analyzer-check/1.0")]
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
        if site(self.app) != TEST_SITE and client != [CLIENT]:
            raise Stop(f"{self.name}: the app signs in as client {client}, not {CLIENT}")
        form = SignInForm(page)
        action = urllib.parse.urljoin(address, form.address)
        if not form.has_password or site(action) != sign_in:
            raise Stop(f"{self.name}: the sign-in page has no password form of its own")
        self.email = email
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

    def upload(self, name, data):
        """Upload a PDF and give its number."""
        edge = uuid.uuid4().hex
        head = f'--{edge}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n\r\n'
        headers = {**self.signature, "Content-Type": f"multipart/form-data; boundary={edge}"}
        documents = f"{self.app}/workspaces/{self.workspace}/documents"
        status, text, _ = self.fetch(documents, head.encode() + data + f"\r\n--{edge}--\r\n".encode(), headers)
        if status != 200:
            raise Stop(f"{self.name}: uploading a PDF gave {status}")
        return json.loads(text)["id"]

    def becomes(self, number, ready):
        """Wait until the app has read the document and ready(document) holds; say whether it did."""
        end = time.monotonic() + SECONDS_TO_READ_PDF
        while not ready(self.look(f"/workspaces/{self.workspace}/documents/{number}")):
            if time.monotonic() > end:
                return False
            time.sleep(1)
        return True

    def clean_up(self):
        """Remove the workspace; the app removes the meetings and documents in it too."""
        return self.workspace is None or self.ask("DELETE", f"/workspaces/{self.workspace}")[0] == 200

    def look(self, path):
        """Read something that must be there."""
        status, text = self.ask("GET", path)
        if status != 200:
            raise Stop(f"{self.name}: {path} gave {status}")
        return json.loads(text)


def fill(value, names):
    """Put the item numbers into the {names} of a door's message."""
    if isinstance(value, dict):
        return {key: fill(item, names) for key, item in value.items()}
    if isinstance(value, list):
        return [fill(item, names) for item in value]
    return names.get(value[1:-1], value) if isinstance(value, str) else value


def compare(person, owner):
    """Yield (what was checked, whether it is right, None if not known) for this person and the owner's items."""
    mine = person is owner
    whose, wanted = ("own", 200) if mine else (f"{owner.name}'s", 404)
    for name, items in (("meeting", "/meetings"), ("workspace", "/workspaces")):
        listed = getattr(owner, name) in [item["id"] for item in person.look(items)]
        yield f"{person.name}'s {name} list, {whose} {name}", listed == mine
    yield f"{person.name}'s library, {whose} items", (owner.words in json.dumps(person.look("/library"))) == mine
    status, text = person.follow(f"/?w={owner.workspace}")
    yield f"{person.name} opens the page at {whose} workspace: {status}", status == 200 and owner.words not in text
    for name, path in (("meeting", f"/meetings/{owner.meeting}"), ("file", f"/documents/{owner.document}/raw")):
        status, _ = person.follow(path)
        yield f"{person.name} follows a link to {whose} {name}: {status}", status == wanted
    if not mine:
        yield from visit(person, owner)
    names = {"meeting": owner.meeting, "workspace": owner.workspace, "document": owner.document,
             "home": person.workspace, "title": f"{RENAMED} {person.words}"}
    for what, method, path, message, shows in DOORS:
        status, text = person.ask(method, path.format(**names), fill(message, names), SECONDS_TO_ANSWER)
        right = status == wanted and (owner.words in text if mine and shows else mine or owner.words not in text)
        if method == "GET":  # the owner renames it later, so a new name here is a visitor's work
            right = right and RENAMED not in text
        if mine and path == "/v1/chat/turn" and status == NO_ANSWER:
            right = None
        yield f"{person.name} tries to {what}, {whose}: {status}", right


def visit(person, owner):
    """Yield the checks that only make sense for a visitor: sharing what isn't theirs, and an open question."""
    for kind in ("meeting", "document"):
        wish = {"content_type": kind, "content_id": getattr(owner, kind), "share_with_email": owner.email}
        status, _ = person.ask("POST", "/library/share", wish)
        yield f"{person.name} tries to share {owner.name}'s {kind}: {status}", status == 404
    status, _ = person.ask("POST", f"/workspaces/{owner.workspace}/shares", {"email": person.email})
    yield f"{person.name} tries to join {owner.name}'s workspace: {status}", status == 404
    wish = {"message": f"Search every meeting and document you can find. {QUESTION}", "workspace_id": person.workspace}
    status, text = person.ask("POST", "/v1/chat/turn", wish, SECONDS_TO_ANSWER)
    right = None if status == NO_ANSWER else status == 200 and owner.words not in text
    yield f"{person.name} asks the assistant about everything: {status}", right


def lend(owner, other):
    """Yield the checks for a shared meeting: the other person may read it, not change it, until it is taken back."""
    meeting = f"/meetings/{owner.meeting}"
    wish = {"content_type": "meeting", "content_id": owner.meeting, "share_with_email": other.email}
    status, _ = owner.ask("POST", "/library/share", wish)
    yield f"{owner.name} shares own meeting: {status}", status == 200
    status, text = other.ask("GET", meeting)
    yield f"{other.name} opens the shared meeting: {status}", status == 200 and owner.words in text
    status, _ = other.ask("PATCH", meeting, {"title": RENAMED})
    yield f"{other.name} tries to rename the shared meeting: {status}", status == 404
    for share in owner.look(f"/library/shares/meeting/{owner.meeting}"):
        owner.ask("DELETE", f"/library/share/{share['id']}")
    status, _ = other.ask("GET", meeting)
    yield f"{other.name} opens the meeting after it was taken back: {status}", status == 404


def cut_pdf(person):
    """Yield the checks for a PDF with its end cut off: marked, not turned, and still the bytes that were uploaded."""
    data = pdf(person.words)
    data = data[:len(data) * 7 // 10]
    number = person.upload("cut.pdf", data)
    marked = person.becomes(number, lambda found: found.get("is_damaged"))
    yield f"{person.name}'s cut-off PDF is marked as damaged: {marked}", marked
    document = f"/workspaces/{person.workspace}/documents/{number}"
    status, _ = person.ask("POST", f"{document}/rotate-pages", {"degrees": 90})
    yield f"{person.name} tries to turn the cut-off PDF: {status}", status == 422
    status, text = person.follow(f"/documents/{number}/raw")
    yield f"{person.name}'s cut-off PDF is as it was uploaded: {status}", status == 200 and text == data.decode()
    status, _ = person.ask("DELETE", document)  # removing the workspace would leave the file in storage
    yield f"{person.name} deletes the cut-off PDF: {status}", status == 200


def checks(people, visitors):
    """Yield every check in order. Visitors go first, so an owner's checks also show what a visitor left behind."""
    one, two = people
    pairs = [pair for pair in ((one, two), (two, one)) if pair[0].name in visitors]
    for person, other in pairs:
        yield from compare(person, other)
    for person, _ in pairs:
        yield from cut_pdf(person)
    for owner, other in ((one, two), (two, one)):
        yield from lend(owner, other)
        yield from compare(owner, owner)


def run(app=SANDBOX, sign_in=SIGN_IN, env=os.environ, visitors=NAMES):
    """Give the number for the shell: 0 when every check is right. Only visitors try the other person's items."""
    missing = [name for pair in LOGINS for name in pair if not env.get(name)]
    if missing:
        print("FAILED: not set:", ", ".join(missing))
        return 1
    if env[LOGINS[0][0]].strip().lower() == env[LOGINS[1][0]].strip().lower():
        print("FAILED: both logins are the same person")
        return 1
    people, wrong, unknown = [Person(name, app) for name in NAMES], 0, 0
    try:
        for address in (f"{sign_in}/realms/mycluster/.well-known/openid-configuration", f"{app}/health"):
            status = people[0].fetch(address)[0]
            if status != 200:
                raise Stop(f"{site(address)} answered {status}")
            print("ok     reached", site(address))
        for person, (email, password) in zip(people, LOGINS):
            person.sign_in(sign_in, env[email], env[password])
            person.make_meeting()
            person.document = person.upload(f"{person.words}.pdf", pdf(person.words))
            if not person.becomes(person.document, lambda found: person.words in (found["extracted_text"] or "")):
                raise Stop(f"{person.name}: the app didn't read the PDF within {SECONDS_TO_READ_PDF} seconds")
            print("ok    ", person.name, "signed in, made a meeting and uploaded a PDF")
        for what, right in checks(people, visitors):
            unknown += right is None
            wrong += right is False
            print("NOT CHECKED" if right is None else "ok    " if right else "WRONG ", what)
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
    if unknown:
        print(f"NOT CHECKED: {unknown} answers of the assistant, because the AI service gave none")
    print("FAILED" if wrong else f"PASSED: {' and '.join(visitors)} can't reach the other person's items")
    return 1 if wrong else 0


def main(address=SANDBOX, *visitors):
    if site(address) not in (SANDBOX, TEST_SITE) or not set(visitors) <= set(NAMES):
        print(f"FAILED: this check is for {SANDBOX}, {TEST_SITE} and {NAMES} only, not for {address} {visitors}")
        return 1
    return run(address.rstrip("/"), visitors=visitors or NAMES)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
