"""The site runs as two processes. When one starts or stops, the other's recordings and uploads are left alone.

Run as a file: python3 tests/test_two_processes_share_the_work.py. Two copies of the app's real start-up code share
one database and one clock, which the test moves forward. The stand-ins come from the test files imported below.
"""
import asyncio
import types
import unittest
from contextvars import ContextVar
from datetime import datetime, timedelta

import test_background_jobs_wait_for_storage as background
import test_storage_off_is_said_plainly as stand_ins

MINUTE = 60
SUMMARY = "UPDATE documents SET executive_summary = 'About plans' WHERE id = $1"
running_in = ContextVar("the process a task belongs to")


async def no_program(*args, **options):
    """Real programs run on real time, not on the test's clock."""
    raise FileNotFoundError("ffprobe")


class Clock:
    """Time that passes only when the test says so."""

    def __init__(self):
        self.seconds = 0

    def time(self, seconds_ago=0):
        return (datetime(2026, 12, 28, 9) + timedelta(seconds=self.seconds - seconds_ago)).isoformat()

    async def sleep(self, seconds):
        end = self.seconds + seconds
        while self.seconds < end:
            await asyncio.sleep(0)

    async def forward(self, minutes):
        for _ in range(int(minutes * MINUTE)):
            self.seconds += 1
            for _ in range(5):
                await asyncio.sleep(0)


class TwoProcesses(background.WaitingForStorage):
    def setUp(self):
        super().setUp()
        self.clock, self.summaries, self.storing_takes = Clock(), [], 0
        self.database.sql.create_function("NOW", 0, self.clock.time)
        self.database.sql.create_function("THREE_MINUTES_AGO", 0, lambda: self.clock.time(3 * MINUTE))
        self.database.close = stand_ins.nothing
        store = self.storage.put_object

        async def slow_store(**file):
            await self.clock.sleep(self.storing_takes)
            await store(**file)
        self.storage.put_object = slow_store

    async def transcribe(self, path):
        await self.clock.sleep(10 * MINUTE)
        return "Hello"

    async def summarize(self, document_id, *args):
        self.summaries.append(document_id)
        await self.clock.sleep(2 * MINUTE)
        self.database.run(SUMMARY, [document_id])

    async def read_document(self, document_id, *args):
        await super().read_document(document_id, *args)
        await self.clock.sleep(2 * MINUTE)
        self.database.run("UPDATE documents SET extracted_text = 'words' WHERE id = $1", [document_id])

    def start(self, name):
        """Start one process of the site and return its code."""
        space = self.process(self.clock.sleep)
        space.update(_analyze_document_and_store=self.summarize)
        space["asyncio"].create_subprocess_exec = no_program

        async def run():
            running_in.set(name)
            async with space["lifespan"](space["app"]):
                await asyncio.Event().wait()
        self.names[asyncio.create_task(run())] = name
        return space

    def stop(self, name):
        """Stop a process and everything it was doing."""
        for task in asyncio.all_tasks():
            if self.names.get(task) == name:
                task.cancel()

    def run_site(self, use_site):
        async def run():
            self.names = {}

            def remember(loop, work, **options):
                task = asyncio.Task(work, loop=loop, **options)
                self.names[task] = running_in.get(None)
                return task
            asyncio.get_running_loop().set_task_factory(remember)
            await use_site()
        with self.assertLogs("meeting-analyzer", "INFO"):
            asyncio.run(run())

    def upload(self, space, name):
        """Upload a recording to this process."""
        async def read():
            return b"sound"

        async def run():
            running_in.set(name)
            await space["analyze_async"](self.REQUEST, types.SimpleNamespace(filename="talk.mp3", read=read), 7)
        self.names[asyncio.create_task(run())] = name

    def test_a_recording_is_not_processed_twice_when_the_other_process_restarts(self):
        async def use_site():
            self.start("first")
            await self.clock.forward(1)
            self.database.run(background.RECORDING, ["queued"])
            await self.clock.forward(5)
            self.assertEqual(self.jobs(), [("transcribing", None, None)])
            self.start("second")
            await self.clock.forward(25)
        self.run_site(use_site)
        self.assertEqual((self.jobs(), self.saved), ([("done", None, 11)], ["talk.mp3"]))
        [last_marked] = self.database.run("SELECT updated_at FROM upload_jobs", [])[0]
        self.assertLess(last_marked, self.clock.time(3 * MINUTE), "a finished recording is still being marked")

    def test_an_upload_does_not_fail_when_the_other_process_restarts(self):
        async def use_site():
            first = self.start("first")
            self.storing_takes = 6 * MINUTE
            self.upload(first, "first")
            await self.clock.forward(1)
            self.assertEqual(self.jobs(), [("uploading", None, None)])
            self.start("second")
            await self.clock.forward(4)
            self.assertEqual(self.jobs(), [("uploading", None, None)])
            await self.clock.forward(20)
        self.run_site(use_site)
        self.assertEqual((self.jobs(), self.saved), ([("done", None, 11)], ["talk.mp3"]))

    def test_the_other_process_takes_over_a_recording_whose_process_stopped(self):
        async def use_site():
            self.start("first")
            await self.clock.forward(1)
            self.database.run(background.RECORDING, ["queued"])
            await self.clock.forward(5)
            self.start("second")
            await self.clock.forward(1)
            self.stop("first")
            await self.clock.forward(15)
        self.run_site(use_site)
        self.assertEqual((self.jobs(), self.saved), ([("done", None, 11)], ["talk.mp3"]))

    def test_an_upload_whose_process_stopped_is_marked_failed_with_the_reason(self):
        async def use_site():
            first = self.start("first")
            self.start("second")
            self.storing_takes = 6 * MINUTE
            self.upload(first, "first")
            await self.clock.forward(1)
            self.stop("first")
            await self.clock.forward(5)
        self.run_site(use_site)
        self.assertEqual(self.jobs(), [("failed", "The upload did not finish. Please upload the file again.", None)])

    def test_the_catch_up_does_each_document_once(self):
        self.add_document_without_summary()
        self.database.run("INSERT INTO documents (id, workspace_id, filename, object_key, file_size, mime_type) "
                          "VALUES (4, 7, 'notes.txt', 'notes', 5, 'text/plain')", [])

        async def use_site():
            self.start("first")
            self.start("second")
            await self.clock.forward(10)
        self.run_site(use_site)
        self.assertEqual(self.summaries, [3])
        self.assertEqual([document[0] for document in self.read_documents], [4])

    def test_the_other_process_finishes_the_catch_up_when_one_stops(self):
        self.add_document_without_summary()

        async def use_site():
            self.start("first")
            self.start("second")
            await self.clock.forward(1)
            self.stop("first")
            await self.clock.forward(5)
        self.run_site(use_site)
        rows = self.database.run("SELECT executive_summary FROM documents", [])
        self.assertEqual([row[0] for row in rows], ["About plans"])

    def add_document_without_summary(self):
        self.database.run("INSERT INTO documents (id, workspace_id, filename, object_key, file_size, mime_type, extracted_text) "
                          "VALUES (3, 7, 'plan.txt', 'plan', 5, 'text/plain', 'Plans')", [])
        self.database.run("INSERT INTO document_chunks VALUES (3, 'Plans')", [])


def load_tests(loader, tests, pattern):
    """Only this file's own tests; the shared ones run from their own files."""
    names = [name for name in vars(TwoProcesses) if name.startswith("test_")]
    return unittest.TestSuite(TwoProcesses(name) for name in names)


if __name__ == "__main__":
    unittest.main()
