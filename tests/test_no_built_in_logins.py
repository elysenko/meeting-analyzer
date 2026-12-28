"""No login may be built into the code, and a missing one must be named.

Standard library only: third-party modules are replaced by empty stand-ins, so
this runs without installing the app and never opens a network connection.
"""
import ast
import asyncio
import logging
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SECRET_NAMES = {"DATABASE_URL", "MINIO_ACCESS_KEY", "MINIO_SECRET_KEY", "LIVEKIT_API_SECRET"}
DB_URL_WITH_PASSWORD = re.compile(r"postgres(?:ql)?://[^:/@\s\"']+:([^@/\s\"']+)@")
STORAGE = {"MINIO_ACCESS_KEY": "test-key", "MINIO_SECRET_KEY": "test-secret"}
SCRIPTS = {
    "backfill_coordinator.py": ["DATABASE_URL"],
    "backfill_embeddings.py": ["DATABASE_URL"],
    "backfill_phase2.py": ["DATABASE_URL"],
    "backfill_ocr.py": ["DATABASE_URL", *STORAGE],
    "backfill_phase1.py": ["DATABASE_URL", *STORAGE],
    "backfill_worker.py": ["DATABASE_URL", *STORAGE],
}


def source_files():
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if rel.parts[0] in {".git", ".claude-bridge", ".worktrees", "node_modules", "tests"}:
            continue
        if path.is_file() and (path.suffix in {".py", ".sh", ".md", ".yaml", ".yml", ".json"} or path.name == ".env.example"):
            yield rel, path.read_text(encoding="utf-8", errors="ignore")


def run_python(args, env, stubs=()):
    with tempfile.TemporaryDirectory() as tmp:
        for name in stubs:
            target = Path(tmp, *name.split("."))
            target.mkdir(parents=True, exist_ok=True)
            (target / "__init__.py").write_text("")
        clean = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": tmp, "PYTHONDONTWRITEBYTECODE": "1", **env}
        return subprocess.run([sys.executable, *args], cwd=ROOT, env=clean, capture_output=True, text=True, timeout=60)


class FakeHTTPException(Exception):
    def __init__(self, status_code, detail=None, headers=None):
        super().__init__(f"{status_code}: {detail}")
        self.status_code, self.detail = status_code, detail


def load_function(filename, name, **values):
    """Run one top-level function on its own, with the settings given here."""
    sys.path.insert(0, str(ROOT))
    try:
        from importlib import import_module
        fastapi = types.ModuleType("fastapi")
        fastapi.HTTPException = FakeHTTPException
        saved = {k: sys.modules.get(k) for k in ("fastapi", "core.required_settings")}
        sys.modules["fastapi"] = fastapi
        sys.modules.pop("core.required_settings", None)
        try:
            helpers = vars(import_module("core.required_settings"))
        finally:
            for key, old in saved.items():
                sys.modules.pop(key, None)
                if old is not None:
                    sys.modules[key] = old
    finally:
        sys.path.remove(str(ROOT))
    tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)
    node.decorator_list, node.returns = [], None
    scope = {k: v for k, v in helpers.items() if not k.startswith("__")}
    scope.update(HTTPException=FakeHTTPException, asyncio=asyncio, Any=object, logger=logging.getLogger("login-test"), **values)
    exec(compile(ast.Module([node], []), filename, "exec"), scope)
    return scope[name]


class NoBuiltInLogins(unittest.TestCase):
    def test_no_secret_has_a_default(self):
        found = []
        for rel, text in source_files():
            if rel.suffix != ".py":
                continue
            for node in ast.walk(ast.parse(text)):
                if not isinstance(node, ast.Call) or len(node.args) < 2:
                    continue
                key, default = node.args[0], node.args[1]
                if isinstance(key, ast.Constant) and key.value in SECRET_NAMES:
                    if not (isinstance(default, ast.Constant) and default.value in ("", None)):
                        found.append(f"{rel}:{node.lineno} {key.value}")
        self.assertEqual(found, [], "settings that still have a built-in login")

    def test_no_database_address_holds_a_password(self):
        found = [str(rel) for rel, text in source_files()
                 for m in DB_URL_WITH_PASSWORD.finditer(text)
                 if not (m.group(1).startswith(("<", "$", "{", "***")))]
        self.assertEqual(found, [], "files with a database password")

    def test_example_file_lists_livekit_placeholders(self):
        text = (ROOT / ".env.example").read_text(encoding="utf-8")
        for name in ("LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "LIVEKIT_WS_URL", "LIVEKIT_INTERNAL_URL", "DATABASE_URL"):
            self.assertRegex(text, rf"(?m)^{name}=.*<[a-z-]+>", name)


class AppStart(unittest.TestCase):
    def test_missing_or_blank_database_setting_stops_the_app(self):
        for env in ({}, {"DATABASE_URL": ""}):
            result = run_python(["-c", "import config"], env)
            self.assertNotEqual(result.returncode, 0, "the app started without a database setting")
            self.assertIn("Missing setting: DATABASE_URL", result.stderr)

    def test_missing_storage_or_video_settings_do_not_stop_the_app(self):
        code = ("import config as c; print([c.MINIO_ACCESS_KEY, c.MINIO_SECRET_KEY, c.LIVEKIT_API_SECRET, c.LIVEKIT_API_KEY],"
                " bool(c.LIVEKIT_WS_URL and c.LIVEKIT_INTERNAL_URL))")
        result = run_python(["-c", code], {"DATABASE_URL": "postgresql://db/test"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "['', '', '', 'devkey'] True")


class Storage(unittest.TestCase):
    def test_start_continues_without_documents_and_names_the_setting(self):
        for missing in STORAGE:
            app = types.SimpleNamespace(state=types.SimpleNamespace(minio_client=None, minio_error=None))
            values = {**STORAGE, missing: ""}
            start = load_function("main_live.py", "_init_minio", app=app, MINIO_ENDPOINT="unused", MINIO_BUCKET="unused", **values)
            with self.assertLogs("login-test", "WARNING") as logs:
                self.assertIs(asyncio.run(asyncio.wait_for(start(), 2)), False)
            self.assertIn(f"Missing setting: {missing}", app.state.minio_error)
            self.assertIn(f"Missing setting: {missing}", "\n".join(logs.output))
            self.assertNotIn("test-secret", "\n".join(logs.output))

    def test_document_calls_name_the_setting(self):
        session = types.SimpleNamespace(create_client=lambda *a, **k: "client")
        for missing in STORAGE:
            values = {"MINIO_ENDPOINT": "unused", "MINIO_BUCKET": "unused", **STORAGE, missing: ""}
            app = types.SimpleNamespace(state=types.SimpleNamespace(minio_client=session))
            shared = load_function("services/storage.py", "get_minio_client", **values)
            main = load_function("main_live.py", "_get_minio_client", app=app, **values)
            for opener in (lambda: shared(session), main):
                with self.assertLogs("meeting-analyzer", "WARNING") as logs, self.assertRaises(FakeHTTPException) as caught:
                    opener()
                self.assertEqual(caught.exception.status_code, 503)
                self.assertEqual(caught.exception.detail, "Document storage is off for now.")
                self.assertIn(f"Missing setting: {missing}", "\n".join(logs.output))

    def test_every_direct_storage_call_in_the_main_file_is_checked(self):
        lines = (ROOT / "main_live.py").read_text(encoding="utf-8").splitlines()
        unchecked = []
        for number, line in enumerate(lines):
            if "aws_access_key_id=MINIO_ACCESS_KEY" in line:
                before = "\n".join(lines[max(0, number - 30):number])
                if "require_settings(" not in before and "missing_message(" not in before:
                    unchecked.append(number + 1)
        self.assertEqual(unchecked, [], "lines that open storage without checking the settings")

    def test_document_calls_work_when_set(self):
        session = types.SimpleNamespace(create_client=lambda *a, **k: "client")
        opener = load_function("services/storage.py", "get_minio_client", MINIO_ENDPOINT="unused", MINIO_BUCKET="unused", **STORAGE)
        self.assertEqual(opener(session), "client")


class VideoCalls(unittest.TestCase):
    PLACES = (("main_live.py", "_livekit_token"), ("routers/live.py", "_livekit_token"), ("services/livekit_svc.py", "livekit_token"))

    def test_no_token_is_signed_without_the_secret(self):
        signer = types.SimpleNamespace(encode=lambda claims, key, algorithm: "signed")
        for filename, name in self.PLACES:
            sign = load_function(filename, name, jwt=signer, LIVEKIT_API_SECRET="")
            with self.assertLogs("meeting-analyzer", "WARNING") as logs, self.assertRaises(FakeHTTPException, msg=filename) as caught:
                sign({})
            self.assertEqual(caught.exception.status_code, 503)
            self.assertEqual(caught.exception.detail, "Video calls are off for now.")
            self.assertIn("Missing setting: LIVEKIT_API_SECRET", "\n".join(logs.output))
            self.assertEqual(load_function(filename, name, jwt=signer, LIVEKIT_API_SECRET="test")({}), "signed")


class CallPage(unittest.TestCase):
    def test_page_shows_the_plain_message_from_the_server(self):
        page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        for address, end in (("/livekit/rooms", "'No active rooms'"), ("/livekit/token", "tokenData = await")):
            start = page.index(f"fetch('{address}'")
            answer = page[start:page.index(end, start)]
            self.assertRegex(answer, r"!\w+\.ok", address)
            self.assertIn(".detail", answer, address)


class Scripts(unittest.TestCase):
    STUBS = ("asyncpg", "aiobotocore", "aiobotocore.session", "document_processing")

    def test_each_script_stops_and_names_the_setting(self):
        everything = {"DATABASE_URL": "postgresql://db/test", **STORAGE}
        for script, names in SCRIPTS.items():
            for missing in names:
                env = {k: v for k, v in everything.items() if k != missing}
                result = run_python([script], env, self.STUBS)
                with self.subTest(script=script, missing=missing):
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f"Missing setting: {missing}", result.stderr)


if __name__ == "__main__":
    unittest.main()
