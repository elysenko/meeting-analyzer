"""The short limit on connecting to storage does not cut off a large file that takes its time.

Run as a file: python3 tests/test_slow_large_files_arrive_complete.py. It uses the app's real storage library
against a slow server on this machine, so it is skipped where the app's packages are not installed.
"""
import ast
import asyncio
import hashlib
import importlib.util
import os
import sys
import time
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILE = os.urandom(1024 * 1024) * 24
PART = len(FILE) // 4
PAUSE = 5  # seconds of silence, longer than the limit on connecting
PACKAGES = ("aiobotocore", "fastapi")


async def read_slowly(reader, size):
    """Receive this many bytes in four parts with a pause after each."""
    received = b""
    while len(received) < size:
        received += await reader.readexactly(min(PART, size - len(received)))
        await asyncio.sleep(PAUSE / 4)
    return received


class SlowStorage:
    """Answers one download and one upload, falling silent part-way through each."""

    def __init__(self):
        self.received = None

    async def answer(self, reader, writer):
        head = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
        if head.startswith("get"):
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(FILE))
            writer.write(FILE[:PART])
            await writer.drain()
            await asyncio.sleep(PAUSE)
            writer.write(FILE[PART:])
        else:
            if "100-continue" in head:
                writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
            size = int(head.split("content-length: ")[1].split("\r\n")[0])
            self.received = await read_slowly(reader, size)
            await asyncio.sleep(PAUSE)
            writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 0\r\nETag: "x"\r\n\r\n')
        await writer.drain()
        writer.close()


def app_storage(port):
    """Return main_live.py's own function for opening storage, pointed at this port."""
    import core.storage_errors as storage_errors
    from aiobotocore.session import get_session
    tree = ast.parse((ROOT / "main_live.py").read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if getattr(node, "name", None) == "_get_minio_client"]
    space = {**vars(storage_errors), "require_settings": lambda *a, **k: None, "MINIO_ACCESS_KEY": "name",
             "MINIO_SECRET_KEY": "test", "MINIO_ENDPOINT": f"127.0.0.1:{port}",
             "app": types.SimpleNamespace(state=types.SimpleNamespace(minio_client=get_session()))}
    exec(compile(tree, "main_live.py", "exec"), space)
    return space["_get_minio_client"]


@unittest.skipUnless(all(map(importlib.util.find_spec, PACKAGES)), "needs the app's own packages")
class SlowLargeFiles(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(ROOT))
        self.addCleanup(sys.path.remove, str(ROOT))

    def test_a_slow_large_file_is_downloaded_and_uploaded_whole(self):
        async def download(open_storage):
            async with open_storage() as client:
                response = await client.get_object(Bucket="files", Key="large")
                return await response["Body"].read()

        async def upload(open_storage):
            async with open_storage() as client:
                await client.put_object(Bucket="files", Key="large", Body=FILE)

        async def run():
            storage = SlowStorage()
            server = await asyncio.start_server(storage.answer, "127.0.0.1", 0)
            open_storage = app_storage(server.sockets[0].getsockname()[1])
            started = time.monotonic()
            downloaded, _ = await asyncio.gather(download(open_storage), upload(open_storage))
            server.close()
            return downloaded, storage.received, time.monotonic() - started

        downloaded, received, seconds = asyncio.run(run())
        expected = hashlib.sha256(FILE).hexdigest()
        self.assertEqual(hashlib.sha256(downloaded).hexdigest(), expected)
        self.assertEqual(hashlib.sha256(received).hexdigest(), expected)
        self.assertGreater(seconds, PAUSE, "the test server was not slow")


if __name__ == "__main__":
    unittest.main()
