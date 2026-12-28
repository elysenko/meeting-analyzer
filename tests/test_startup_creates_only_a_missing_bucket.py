"""At start-up the app creates its storage bucket only when storage says it does not exist.

Run as a file: python3 tests/test_startup_creates_only_a_missing_bucket.py. The small stand-ins for
storage errors come from test_storage_off_is_said_plainly.py.
"""
import asyncio
import types
import unittest
from contextlib import asynccontextmanager

import test_storage_off_is_said_plainly as stand_ins


class Storage:
    """Answers the bucket check with the given error, or finds the bucket when there is none."""

    def __init__(self, error):
        self.error, self.checked, self.created = error, 0, []

    def create_client(self, *args, **kwargs):
        return self.open()

    @asynccontextmanager
    async def open(self):
        yield self

    async def head_bucket(self, Bucket):
        self.checked += 1
        if self.error:
            raise self.error

    async def create_bucket(self, Bucket):
        self.created.append(Bucket)


class StartUpBucket(stand_ins.StorageOff):
    def start(self, error):
        space = self.app(error, "_init_minio")
        storage = Storage(error)
        session = stand_ins.sys.modules["aiobotocore.session"]
        session.get_session = lambda: storage
        stand_ins.sys.modules["aiobotocore"].session = session
        space.update(asyncio=types.SimpleNamespace(sleep=stand_ins.nothing), missing_message=lambda **k: "",
                     MINIO_BUCKET="papers")
        ready = asyncio.run(space["_init_minio"]())
        return ready, storage, space["app"].state

    def test_any_other_problem_never_creates_a_bucket(self):
        for error in (stand_ins.ClientError("403"), stand_ins.ClientError("400"),
                      stand_ins.ClientError("InvalidAccessKeyId"), stand_ins.BotoCoreError("connection dropped")):
            with self.subTest(error=str(error)):
                with self.assertLogs("meeting-analyzer", "WARNING") as logs:
                    ready, storage, state = self.start(error)
                self.assertEqual(storage.created, [])
                self.assertFalse(ready)
                self.assertEqual(storage.checked, 5)
                self.assertIsNone(state.minio_client)
                self.assertEqual(state.minio_error, str(error))
                self.assertIn(str(error), "\n".join(logs.output))

    def test_a_missing_bucket_is_created(self):
        for code in ("404", "NoSuchBucket"):
            with self.subTest(code=code):
                ready, storage, state = self.start(stand_ins.ClientError(code))
                self.assertEqual(storage.created, ["papers"])
                self.assertTrue(ready)
                self.assertIs(state.minio_client, storage)

    def test_an_existing_bucket_is_left_alone(self):
        ready, storage, _ = self.start(None)
        self.assertTrue(ready)
        self.assertEqual((storage.checked, storage.created), (1, []))


def load_tests(loader, tests, pattern):
    """Only this file's own tests; the shared ones run from their own file."""
    names = [name for name in vars(StartUpBucket) if name.startswith("test_")]
    return unittest.TestSuite(StartUpBucket(name) for name in names)


if __name__ == "__main__":
    unittest.main()
