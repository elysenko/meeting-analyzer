"""When storage does not answer at all, people hear about it in seconds and the site still starts.

Run as a file: python3 tests/test_unreachable_storage_does_not_hold_up_the_app.py. The small
stand-ins come from test_storage_off_is_said_plainly.py.
"""
import ast
import asyncio
import types
import unittest

import test_storage_off_is_said_plainly as stand_ins


class UnreachableStorage(stand_ins.StorageOff):
    def assert_gives_up_quickly(self, options):
        self.assertIn("config", options, "no time limit is set, so a silent server is waited on for minutes")
        limits = options["config"].limits
        self.assertLessEqual(limits["connect_timeout"], 5)
        self.assertLessEqual(limits["retries"]["total_max_attempts"], 3)
        self.assertNotIn("read_timeout", limits, "large files need the normal time to arrive")

    def test_document_pages_give_up_quickly(self):
        space, asked = self.app(stand_ins.ClientError("404")), []
        storage = space["app"].state.minio_client
        storage.create_client = lambda *args, **options: asked.append(options) or storage.open()
        space["_get_minio_client"]()
        self.assert_gives_up_quickly(asked[0])

    def test_the_start_up_check_gives_up_quickly(self):
        space, asked = self.app(stand_ins.ClientError("403"), "_init_minio"), []
        storage = space["app"].state.minio_client
        storage.head_bucket = storage.create_bucket = storage.refuse
        storage.create_client = lambda *args, **options: asked.append(options) or storage.open()
        session = stand_ins.sys.modules["aiobotocore.session"]
        stand_ins.sys.modules["aiobotocore"].session = session
        space.update(asyncio=types.SimpleNamespace(sleep=stand_ins.nothing), missing_message=lambda **k: "")
        self.assertFalse(asyncio.run(space["_init_minio"]()))
        self.assert_gives_up_quickly(asked[0])

    def test_the_site_starts_without_waiting_for_storage(self):
        tree = ast.parse((stand_ins.ROOT / "main_live.py").read_text(encoding="utf-8"))
        lifespan = next(node for node in tree.body if getattr(node, "name", None) == "lifespan")
        waited = {ast.unparse(node.value) for node in ast.walk(lifespan) if isinstance(node, ast.Await)}
        self.assertFalse({call for call in waited if "minio" in call}, "start-up waits for storage")
        self.assertIn("asyncio.create_task(_connect_storage())", ast.unparse(lifespan))

    def test_storage_is_tried_at_once_and_then_every_minute(self):
        steps = []

        async def try_storage():
            steps.append("try")
            return steps.count("try") == 3

        async def sleep(seconds):
            steps.append(seconds)

        space = self.app(None, "_connect_storage")
        self.assertIn("_connect_storage", space, "_connect_storage does not exist yet")
        space.update(_init_minio=try_storage, asyncio=types.SimpleNamespace(sleep=sleep))
        asyncio.run(space["_connect_storage"]())
        self.assertEqual(steps, ["try", 60, "try", 60, "try"])


def load_tests(loader, tests, pattern):
    """Only this file's own tests; the shared ones run from their own file."""
    names = [name for name in vars(UnreachableStorage) if name.startswith("test_")]
    return unittest.TestSuite(UnreachableStorage(name) for name in names)


if __name__ == "__main__":
    unittest.main()
