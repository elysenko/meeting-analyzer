"""An upload gives up when storage takes the connection and then falls silent.

Run as a file: python3 tests/test_uploads_end_when_storage_hangs.py. The small stand-ins come from
test_storage_off_is_said_plainly.py. The second class uses the app's real storage library against a silent server on
this machine, so it is skipped where the app's packages are not installed.
"""
import asyncio
import importlib
import sys
import unittest

import test_slow_large_files_arrive_complete as real
import test_storage_off_is_said_plainly as stand_ins

PATIENCE = 20  # an upload still waiting after this many seconds is taken as never ending


async def forever(**kwargs):
    await asyncio.Event().wait()


class SilentStorage(stand_ins.StorageOff):
    """Runs the shared storage tests again, then the uploads against storage that never answers."""

    def silent_app(self, *names):
        self.errors.UPLOAD_SECONDS = 0.2
        space = self.app(None, *names)
        space["app"].state.minio_client.put_object = forever
        return space

    def test_an_upload_to_silent_storage_ends_and_leaves_no_record(self):
        space = self.silent_app("upload_document", "library_upload_document")
        file = stand_ins.Upload()
        for name, call in (("upload", lambda: space["upload_document"](self.REQUEST, 7, None, file)),
                           ("library upload", lambda: space["library_upload_document"](self.REQUEST, file))):
            with self.subTest(action=name):
                problem, log = self.refused(asyncio.wait_for(call(), PATIENCE))
                self.assertEqual((problem.status_code, problem.detail), (503, stand_ins.STORAGE_OFF))
                self.assertIn("did not take", log)
                self.assertEqual(self.database.writes, [])

    def test_a_larger_file_gets_more_time(self):
        self.assertTrue(hasattr(self.errors, "UPLOAD_SECONDS"), "uploads have no time limit")
        self.assertGreaterEqual(self.errors.UPLOAD_SECONDS, 60)
        self.errors.UPLOAD_SECONDS, self.errors.UPLOAD_BYTES_PER_SECOND = 0.2, 100

        async def takes_a_second(**kwargs):
            await asyncio.sleep(1)
            return "stored"

        put = self.errors.with_time_limit(takes_a_second)
        self.assertEqual(asyncio.run(put(Key="large", Body=b"x" * 500)), "stored")
        with self.assertRaises(self.errors.StorageProblem), self.assertLogs("meeting-analyzer", "WARNING"):
            asyncio.run(put(Key="small", Body=b"x"))


@unittest.skipUnless(all(map(importlib.util.find_spec, real.PACKAGES)), "needs the app's own packages")
class SilentServer(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(real.ROOT))
        self.addCleanup(sys.path.remove, str(real.ROOT))
        sys.modules.pop("core.storage_errors", None)
        self.errors = importlib.import_module("core.storage_errors")
        self.addCleanup(sys.modules.pop, "core.storage_errors")
        self.errors.UPLOAD_SECONDS = 1

    def upload(self, body, first_words):
        """Send this file to a server that says at most these words and reads no further."""
        async def answer(reader, writer):
            await reader.readuntil(b"\r\n\r\n")
            writer.write(first_words)
            await forever()

        async def run():
            server = await asyncio.start_server(answer, "127.0.0.1", 0)
            async with real.app_storage(server.sockets[0].getsockname()[1])() as client:
                await asyncio.wait_for(client.put_object(Bucket="files", Key="paper", Body=body), PATIENCE)

        with self.assertRaises(self.errors.StorageProblem) as caught, self.assertLogs("meeting-analyzer", "WARNING"):
            asyncio.run(run())
        self.assertEqual(caught.exception.status_code, 503)

    def test_a_server_that_never_answers(self):
        self.upload(b"late", b"")

    def test_a_server_that_stops_taking_a_large_file(self):
        self.upload(bytes(16 * 1024 * 1024), b"HTTP/1.1 100 Continue\r\n\r\n")


if __name__ == "__main__":
    unittest.main()
