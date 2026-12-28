"""A Canvas sync names every file it did not save, and says why.

Run as a file: python3 tests/test_canvas_sync_names_every_unsaved_file.py. The database, storage and course
stand-ins come from test_importing_again_keeps_the_earlier_file.py.
"""
import unittest

import test_importing_again_keeps_the_earlier_file as importing

LOCKED = "Canvas gives no download link for it. It may be locked."
TOO_LARGE = "it is larger than 50 MB."
NOT_SENT = "Canvas did not send the file."
NOT_SAVED = "it could not be saved."
ONLY_FIFTY = "Only the 50 most recently changed files are synced. Older files were not checked."
FIFTY_MB = 50 * 1024 * 1024


class Course(importing.Course):
    """A course that can also change what Canvas says about a file, or fail to send it."""

    def __init__(self):
        super().__init__()
        self.said, self.not_sent = {}, set()

    async def get_files(self, course_id):
        return [{**file, **self.said.get(file["id"], {})} for file in await super().get_files(course_id)]

    async def download_file(self, url):
        if url in self.not_sent:
            raise ConnectionError("no answer")
        return await super().download_file(url)


class EveryUnsavedFile(importing.ImportingAgain):
    def setUp(self):
        super().setUp()
        self.course = self.space["CanvasClient"] = Course()

    def add(self, *names):
        self.course.files.update({name: (name.encode(), importing.FIRST) for name in names})

    def check(self, result, errors, saved):
        self.assertEqual(result["errors"], errors)
        self.assertEqual([name for name, *_ in self.documents()], saved)
        self.assertEqual(result["synced"]["files"], len(saved))

    def test_a_locked_file_is_named(self):
        self.add("locked.pdf", "notes.pdf")
        for link in ({"url": ""}, {"url": None}):
            with self.subTest(link=link):
                self.course.said["locked.pdf"] = link
                result = self.sync()
                self.assertEqual(result["errors"], ["locked.pdf: " + LOCKED])
        self.assertEqual([name for name, *_ in self.documents()], ["notes.pdf"])

    def test_a_file_locked_after_it_was_saved_is_not_reported(self):
        self.add("plan.pdf")
        self.sync()
        self.course.said["plan.pdf"] = {"url": ""}
        self.check_no_errors(self.sync())

    def test_a_file_over_50_mb_is_named(self):
        self.add("film.mp4", "exact.pdf")
        self.course.said = {"film.mp4": {"size": FIFTY_MB + 1}, "exact.pdf": {"size": FIFTY_MB}}
        self.check(self.sync(), ["film.mp4: " + TOO_LARGE], ["exact.pdf"])

    def test_a_file_canvas_does_not_send_is_named(self):
        self.add("lost.pdf", "notes.pdf")
        self.course.not_sent.add("lost.pdf")
        with self.assertLogs("meeting-analyzer", "WARNING"):
            result = self.sync()
        self.check(result, ["lost.pdf: " + NOT_SENT], ["notes.pdf"])

    def test_a_file_that_cannot_be_saved_does_not_stop_the_others(self):
        self.add("broken.pdf", "notes.pdf")
        save = self.space["_save_canvas_file"]

        async def save_all_but_one(file, **kwargs):
            if file.filename == "broken.pdf":
                raise ValueError("bad row")
            return await save(file, **kwargs)

        self.space["_save_canvas_file"] = save_all_but_one
        with self.assertLogs("meeting-analyzer", "ERROR"):
            result = self.sync()
        self.check(result, ["broken.pdf: " + NOT_SAVED], ["notes.pdf"])

    def test_more_than_50_files_is_said(self):
        names = [f"{number}.pdf" for number in range(51)]
        self.add(*names[:50])
        self.check_no_errors(self.sync())
        self.add(names[50])
        result = self.sync()
        self.assertEqual(result["errors"], [ONLY_FIFTY])
        self.assertEqual([name for name, *_ in self.documents()], names[:50])


def load_tests(loader, tests, pattern):
    """Only this file's own tests; the shared ones run from their own file."""
    names = [name for name in vars(EveryUnsavedFile) if name.startswith("test_")]
    return unittest.TestSuite(EveryUnsavedFile(name) for name in names)


if __name__ == "__main__":
    unittest.main()
