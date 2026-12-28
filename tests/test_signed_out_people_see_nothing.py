"""Someone who is not signed in gets nothing from the app but the way to sign in.

Run as a file: python3 tests/test_signed_out_people_see_nothing.py. Standard library only. The app's own start-up lines
from main_live.py put its layers together here, in the order the real app runs them, around a small stand-in app.
"""
import ast
import asyncio
import importlib
import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
MAIN = (ROOT / "main_live.py").read_text(encoding="utf-8")
COOKIE = "meeting_analyzer_session"
CHANGES = ("POST", "PUT", "PATCH", "DELETE")
ANN = {"user": {"sub": "ann"}}
OPEN = {"/health", "/health/live", "/health/ready", "/healthz",
        "/auth/login", "/auth/callback", "/auth/logout", "/auth/user"}
# FastAPI adds these by itself; they list every address of the app.
ADDED_BY_FASTAPI = ("/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json")


class SessionMiddleware:
    """Reads the session cookie as Starlette does; the signature on the real cookie is Starlette's own work."""

    def __init__(self, app, secret_key, session_cookie, max_age):
        self.app, self.name = app, session_cookie

    async def __call__(self, scope, receive, send):
        cookie = dict(scope["headers"]).get(b"cookie", b"").decode()
        name, _, value = cookie.partition("=")
        await self.app({**scope, "session": json.loads(value) if name == self.name else {}}, receive, send)


class App:
    """Collects the layers and keeps what gets through all of them."""

    def __init__(self):
        self.layers, self.arrived = [], []

    def add_middleware(self, layer, **options):
        self.layers.append((layer, options))

    def middleware(self, kind):
        return lambda function: function  # a function added this way never sees live connections

    async def routes(self, scope, receive, send):
        self.arrived.append((scope["path"], scope.get("state", {}).get("user_id")))
        await send({"type": "http.response.start", "status": 200, "headers": []})

    def together(self):
        app = self.routes
        for layer, options in self.layers:  # the last one added is the outermost
            app = layer(app, **options)
        return app


def adds_a_layer(node):
    text = ast.unparse(node)
    return text.startswith("from middleware import") or (
        isinstance(node, (ast.Expr, ast.If)) and ("app.add_middleware(" in text or "app.middleware(" in text))


class SignedOut(unittest.TestCase):
    def setUp(self):
        self.build()

    def build(self, prefix="", secret="a secret"):
        """Put the app's layers together as main_live.py does."""
        config = types.SimpleNamespace(SESSION_SECRET_KEY=secret, APP_PATH_PREFIX=prefix)
        fakes = {"config": config, "fastapi": types.SimpleNamespace(Request=object)}
        with mock.patch.dict(sys.modules, fakes), mock.patch.object(sys, "path", [str(ROOT), *sys.path]):
            sys.modules.pop("middleware", None)
            self.sign = importlib.import_module("middleware")._sign_user_id
            self.app = App()
            lines = ast.Module([node for node in ast.parse(MAIN).body if adds_a_layer(node)], [])
            exec(compile(lines, "main_live.py", "exec"), {
                "app": self.app, "SessionMiddleware": SessionMiddleware, "APP_PATH_PREFIX": prefix,
                "SESSION_SECRET_KEY": secret, "os": importlib.import_module("os")})

    def ask(self, path, method="GET", headers=None, session=None, query="", kind="http"):
        """Send one request; return the answer's status or close code, and who arrived at the routes."""
        headers = dict(headers or {})
        if session:
            headers["cookie"] = f"{COOKIE}={json.dumps(session)}"
        scope = {"type": kind, "path": path, "raw_path": path.encode(), "query_string": query.encode(),
                 "headers": [(name.lower().encode(), value.encode()) for name, value in headers.items()]}
        if kind == "http":
            scope["method"] = method
        sent = []
        self.app.arrived.clear()

        async def send(message):
            sent.append(message)

        asyncio.run(self.app.together()(scope, None, send))
        return sent[0].get("status") or sent[0].get("code"), list(self.app.arrived)

    def signed(self, user_id="ann"):
        return {"X-User-Id": user_id, "X-User-Sig": self.sign(user_id)}

    def test_signed_out_requests_are_refused(self):
        for method in ("GET", "HEAD", *CHANGES):
            for path in ("/workspaces", "/workspaces/1/meetings", "/documents/1/raw", "/jobs/1", "/llm/tokens"):
                with self.subTest(method=method, path=path):
                    self.assertEqual(self.ask(path, method), (401, []))

    def test_a_made_up_signature_is_refused(self):
        for headers in ({"X-User-Id": "ann"}, {"X-User-Id": "ann", "X-User-Sig": "0" * 16},
                        {"X-User-Id": "bob", "X-User-Sig": self.sign("ann")}, {"X-User-Id": "ann", "X-User-Sig": "é"}):
            with self.subTest(headers=headers):
                self.assertEqual(self.ask("/workspaces", headers=headers), (401, []))

    def test_without_a_secret_no_signature_counts(self):
        self.build(secret="")
        self.assertEqual(self.ask("/workspaces", headers=self.signed()), (401, []))

    def test_a_live_connection_needs_the_signature(self):
        path = "/ws/transcribe"
        self.assertEqual(self.ask(path, kind="websocket"), (1008, []))
        self.assertEqual(self.ask(path, kind="websocket", query="_uid=ann&_usig=wrong"), (1008, []))
        # Another website can open a live connection that carries the cookie, so the cookie is not enough.
        self.assertEqual(self.ask(path, kind="websocket", session=ANN), (1008, []))
        arrived = self.ask(path, kind="websocket", query=f"lang=en&_uid=ann&_usig={self.sign('ann')}")[1]
        self.assertEqual(arrived, [(path, "ann")])

    def test_signed_in_requests_arrive_with_their_user(self):
        for method in ("GET", *CHANGES):
            with self.subTest(method=method):
                self.assertEqual(self.ask("/workspaces", method, self.signed()), (200, [("/workspaces", "ann")]))

    def test_links_and_pictures_open_with_the_cookie_but_it_changes_nothing(self):
        path = "/documents/1/raw"
        for method in ("GET", "HEAD"):
            self.assertEqual(self.ask(path, method, session=ANN), (200, [(path, "ann")]))
        for method in CHANGES:
            self.assertEqual(self.ask(path, method, session=ANN), (401, []))
        self.assertEqual(self.ask(path, session={"state": "still signing in"}), (401, []))

    def test_the_way_to_sign_in_stays_open(self):
        for path in ("/", *sorted(OPEN)):
            with self.subTest(path=path):
                self.assertEqual(self.ask(path), (200, [(path, None)]))

    def test_nothing_else_is_open(self):
        opened = set()
        for source in (ROOT / "main_live.py", *sorted((ROOT / "routers").glob("*.py"))):
            for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    opened |= {path for path in map(self.route, node.decorator_list)
                               if path and self.ask(path, "DELETE")[1]}
        self.assertEqual(opened, OPEN | {"/"})

    @staticmethod
    def route(decorator):
        if isinstance(decorator, ast.Call) and decorator.args and isinstance(decorator.args[0], ast.Constant):
            value = decorator.args[0].value
            return value if isinstance(value, str) and value.startswith("/") else None

    def test_the_list_of_addresses_is_for_signed_in_people(self):
        for path in ADDED_BY_FASTAPI:
            with self.subTest(path=path):
                self.assertEqual(self.ask(path), (401, []))
                self.assertEqual(self.ask(path, session=ANN), (200, [(path, "ann")]))

    def test_the_same_holds_under_a_path_prefix(self):
        self.build(prefix="/meeting-analyzer")
        self.assertEqual(self.ask("/meeting-analyzer/workspaces"), (401, []))
        self.assertEqual(self.ask("/meeting-analyzer/workspaces", headers=self.signed())[1], [("/workspaces", "ann")])
        self.assertEqual(self.ask("/meeting-analyzer/health")[1], [("/health", None)])

    def test_shared_caches_do_not_keep_documents(self):
        for node in ast.parse(MAIN).body:
            addresses = " ".join(map(ast.unparse, getattr(node, "decorator_list", ())))
            if "/documents/{" in addresses:
                self.assertNotIn("public, max-age", ast.unparse(node), node.name)


if __name__ == "__main__":
    unittest.main()
