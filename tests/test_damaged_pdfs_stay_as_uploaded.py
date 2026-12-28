"""A damaged PDF is shown as it was uploaded, with a plain note, and its pages are not turned.

Run as a file: python3 tests/test_damaged_pdfs_stay_as_uploaded.py. The in-memory database and file store
come from test_original_files_stay_unchanged.py, and the page's own functions run in node. Every file here is
made up. A small stand-in plays the PDF library; the last class uses the real library where it is installed.
"""
import asyncio
import importlib
import importlib.util
import io
import json
import logging
import sys
import types
import unittest
import zlib
from unittest import mock

import test_original_files_stay_unchanged as stand_ins
import test_rotating_keeps_the_uploaded_file as rotating

ROOT, ORIGINAL_KEY = stand_ins.ROOT, stand_ins.ORIGINAL_KEY


class ToyPart:
    """The compressed contents of a toy page."""

    def __init__(self, contents):
        self.contents = contents

    def get(self, name):
        return "/FlateDecode" if name == "/Filter" else None

    def read_raw_bytes(self):
        if not self.contents:
            return b""
        whole = zlib.compress(self.contents.encode())
        return whole[:6] + bytes(len(whole) - 6) if self.contents == "zeros" else whole

    def read_bytes(self):
        if self.contents == "garbled":
            raise ValueError("error decoding stream data")
        return self.contents.encode()


class ToyPage:
    """One page of a toy PDF: its contents and its turn."""

    MediaBox = (0, 0, 200, 100)

    def __init__(self, contents, turn):
        self.contents, self.turn = contents, turn
        self.obj = {"/Contents": ToyPart(contents)}

    def get(self, name, default=None):
        return self.turn if name == "/Rotate" else default

    def rotate(self, degrees, relative):
        self.turn = (self.turn + degrees if relative else degrees) % 360


class ToyPdf:
    """Opens the toy format, which is JSON: pages, repairs made on opening or saving, pages lost on saving."""

    def __init__(self, source):
        self.facts = json.loads(source.read())  # a file that isn't toy JSON fails here, as a real one can
        self.pages = [ToyPage(*page) for page in self.facts["pages"]]
        self.objects = [None, *(page.obj["/Contents"] for page in self.pages)]
        self.warnings = list(self.facts.get("repairs", []))

    def __enter__(self):
        return self

    def __exit__(self, *details):
        return False

    def get_warnings(self):
        told, self.warnings = self.warnings, []  # the real library also tells each one only once
        return told

    def save(self, out, linearize=False):
        kept = self.pages[: len(self.pages) - self.facts.get("lost", 0)]
        self.warnings += self.facts.get("save_repairs", [])
        out.write(json.dumps({"pages": [[p.contents, p.turn] for p in kept], "rebuilt": True}).encode())


TOY_LIBRARY = types.ModuleType("pikepdf")
TOY_LIBRARY.open, TOY_LIBRARY.Array, TOY_LIBRARY.Stream = ToyPdf, list, ToyPart


def toy(pages=(("one", 0), ("two", 0)), **facts):
    return json.dumps({"pages": pages, **facts}).encode()


GOOD = toy()
EMPTY_PAGE = toy((("one", 0), ("", 0)))
DAMAGED = {
    "cut off, and opened only after repairs": toy(repairs=["file is damaged"]),
    "repaired while saving": toy(save_repairs=["object has no end"]),
    "loses a page while saving": toy(lost=1),
    "a page can't be read": toy((("one", 0), ("garbled", 0))),
    "a page is partly zeros, which the library doesn't mention": toy((("one", 0), ("zeros", 0))),
    "no pages left": toy(()),
    "can't be opened": GOOD[:20],
}


class NotingDatabase(stand_ins.FakeDatabase):
    """Also keeps the damaged mark and the text."""

    async def execute(self, query, *args):
        if "is_damaged" in query:
            self.document["is_damaged"] = next(a for a in args if isinstance(a, bool))
        return await super().execute(query, *args)


class Refused(Exception):
    def __init__(self, status_code, detail):
        super().__init__(detail)
        self.status_code, self.detail = status_code, detail


class Uploads(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(ROOT))
        self.addCleanup(sys.path.remove, str(ROOT))
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        library = mock.patch.dict(sys.modules, {"pikepdf": TOY_LIBRARY})
        library.start()
        self.addCleanup(library.stop)
        self.read_from = []

    def store(self, data, preview_key=None):
        self.database, self.storage = NotingDatabase(preview_key), stand_ins.FakeStorage()
        self.storage.files[ORIGINAL_KEY] = data

    def shared(self, private=""):
        """What the app takes from services/pdf_rebuild.py, under the names it uses."""
        try:
            rebuild = importlib.import_module("services.pdf_rebuild")
        except ImportError:
            return {}
        return {
            "DamagedPdf": rebuild.DamagedPdf, "ROTATE_REFUSED": rebuild.ROTATE_REFUSED,
            "linearize_or_keep_sync": rebuild.linearize_or_keep_sync,
            f"{private}linearize_pdf_sync": rebuild.linearize_pdf_sync,
            f"{private}rotate_pdf_pages_sync": rebuild.rotate_pdf_pages_sync,
        }

    def read_text(self, data, *_):
        self.read_from.append(data)
        return "some text"

    def app(self):
        from services import pdf_fast_view
        state = types.SimpleNamespace(db_pool=self.database, minio_client=object())
        return stand_ins.load(
            "main_live.py",
            {"_extract_and_store", "rotate_document_pages", "get_document_detail", "_serialize_document_row",
             "_linearize_pdf_sync", "_rotate_pdf_pages_sync"},
            app=types.SimpleNamespace(state=state), _get_minio_client=self.storage.open, HTTPException=Refused,
            _extract_text_sync=self.read_text, _extract_tables_sync=lambda *a: [], _replace_document_chunks=stand_ins.nothing,
            _analyze_document_and_store=stand_ins.nothing, _ensure_user_workspace=stand_ins.nothing,
            _supports_document_text_extraction=lambda *a: True, asyncpg=types.SimpleNamespace(Record=dict),
            datetime=rotating.datetime, Any=object, Request=object, RotatePagesRequest=object,
            save_rotated_copy=pdf_fast_view.save_rotated_copy, **self.shared("_"),
        )

    def upload_through_app(self, data):
        asyncio.run(self.app()["_extract_and_store"](1, 7, data, "application/pdf", "report.pdf"))

    def upload_through_service(self, data):
        reader = types.ModuleType("document_processing")
        reader._extract_text_sync = reader._extract_text_pptx_hybrid_sync = self.read_text
        reader._extract_tables_sync = lambda *a: []
        storage = types.ModuleType("services.storage")
        storage.get_minio_client = self.storage.open
        with mock.patch.dict(sys.modules, {"document_processing": reader, "services.storage": storage}):
            space = stand_ins.load(
                "services/documents_svc.py", {"extract_and_store", "linearize_pdf_sync"}, io=io,
                replace_document_chunks=stand_ins.nothing, analyze_document_and_store=stand_ins.nothing, **self.shared(),
            )
            asyncio.run(space["extract_and_store"](self.database, object(), 1, 7, data, "application/pdf", "report.pdf"))

    def rotate(self, page_indices=None):
        body = types.SimpleNamespace(degrees=90, landscape_only=False, page_indices=page_indices)
        return asyncio.run(self.app()["rotate_document_pages"](None, 7, 1, body))

    def test_a_damaged_upload_is_kept_and_shown_as_it_is(self):
        for upload in (self.upload_through_app, self.upload_through_service):
            for what, data in DAMAGED.items():
                with self.subTest(what, step=upload.__name__):
                    self.store(data)
                    self.read_from.clear()
                    upload(data)
                    self.assertEqual(self.storage.files, {ORIGINAL_KEY: data}, "no rebuilt copy may be saved")
                    self.assertIsNone(self.database.document["preview_pdf_key"])
                    self.assertIs(self.database.document.get("is_damaged"), True)
                    self.assertEqual(self.read_from, [data], "its text is read from the uploaded file")

    def test_a_good_upload_still_gets_its_fast_copy(self):
        for upload in (self.upload_through_app, self.upload_through_service):
            for data in (GOOD, EMPTY_PAGE):
                with self.subTest(step=upload.__name__, data=data):
                    self.store(data)
                    upload(data)
                    self.assertIs(self.database.document.get("is_damaged"), False)
                    copy = self.storage.files[self.database.document["preview_pdf_key"]]
                    self.assertTrue(json.loads(copy)["rebuilt"])
                    self.assertEqual(self.storage.files[ORIGINAL_KEY], data)

    def test_pages_of_a_damaged_file_are_not_turned(self):
        for what, data in DAMAGED.items():
            for preview_key in (None, "previews/old.pdf"):
                with self.subTest(what, viewing=preview_key or "the upload"):
                    self.store(data, preview_key)
                    if preview_key:
                        self.storage.files[preview_key] = data
                    before = dict(self.storage.files), dict(self.database.document)
                    with self.assertRaises(Refused) as refused:
                        self.rotate()
                    self.assertEqual(refused.exception.status_code, 422)
                    self.assertIn("Nothing was changed", refused.exception.detail)
                    self.assertEqual((self.storage.files, self.database.document), before)

    def test_pages_of_a_good_file_still_turn(self):
        self.store(GOOD)
        self.rotate(page_indices=[1, 9])
        copy = json.loads(self.storage.files[self.database.document["preview_pdf_key"]])
        self.assertEqual(copy["pages"], [["one", 0], ["two", 90]])
        self.assertEqual(self.storage.files[ORIGINAL_KEY], GOOD)


class Page(unittest.TestCase):
    """What the person sees."""

    def run_page(self, script):
        html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        names = ("function pdfViewUrl", "function getDocumentPreviewHtml", "function expandDocPreview",
                 "async function showDocumentPreview")
        starts = [html.index(f"\n{name}(") for name in names]
        functions = "".join(html[at:html.index("\n}\n", at) + 3] for at in starts)
        done = rotating.subprocess.run(
            ["node", "-e", rotating.BROWSER + functions + script], capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout)

    def shown(self, **facts):
        document = {"id": 1, "filename": "report.pdf", "mime_type": "application/pdf", **facts}
        return self.run_page("""
          var shown, globalDocumentAnalysisState = {}, esc = text => text, fetch;
          var resetDetailActions = () => {}, renderGlobalActivityBar = resetDetailActions;
          var openDetailModal = (title, meta, html) => { shown = html; };
          byId.detailAnalyzeDocBtn = new Element();
          fetch = async () => ({ ok: true, json: async () => (%s) });
          showDocumentPreview(1).then(() => console.log(JSON.stringify(shown)));
        """ % json.dumps(document))

    def test_the_note_shows_only_on_a_damaged_file(self):
        page = self.shown(is_damaged=True)
        self.assertIn("looks damaged", page)
        self.assertIn("shown exactly as it was uploaded", page)
        self.assertLess(page.index("looks damaged"), page.index("/documents/1/raw"), "the note stands above the file")
        self.assertNotIn("looks damaged", self.shown(is_damaged=False))

    def test_the_note_never_calls_an_older_copy_the_upload(self):
        page = self.shown(is_damaged=True, has_preview=True, preview_version="old")
        self.assertIn("looks damaged", page)
        self.assertNotIn("exactly as it was uploaded", page)

    def test_the_turn_button_says_why_nothing_changed(self):
        label, button, frame = self.run_page("""
          var fetch = async () => ({ ok: false, status: 422, json: async () => ({ detail: "It looks damaged." }) });
          frame.src = '/app/documents/1/raw';
          expandDocPreview();
          byId.docFsRotateBtn.on.click[0]().then(() => console.log(JSON.stringify(
            [byId.docFsRotateBar.children[0].textContent, byId.docFsRotateBtn.textContent, frame.src])));
        """)
        self.assertEqual(label, "It looks damaged.")
        self.assertIn("Rotate", button)
        self.assertEqual(frame, "/app/documents/1/raw")


@unittest.skipUnless(importlib.util.find_spec("pikepdf"), "the real PDF library is not installed here")
class RealLibrary(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(ROOT))
        self.addCleanup(sys.path.remove, str(ROOT))
        self.rebuild = importlib.import_module("services.pdf_rebuild")

    @staticmethod
    def sample(pages=3):
        import pikepdf
        pdf = pikepdf.Pdf.new()
        for number in range(pages):
            pdf.add_blank_page(page_size=(200, 100))
            pdf.pages[-1].obj.Contents = pikepdf.Stream(pdf, b"BT (page %d) Tj ET " % number * 200)
        out = io.BytesIO()
        pdf.save(out, object_stream_mode=pikepdf.ObjectStreamMode.disable)
        return out.getvalue()

    def refuses(self, data):
        for change in (self.rebuild.linearize_pdf_sync, lambda d: self.rebuild.rotate_pdf_pages_sync(d, 90, False)):
            with self.assertRaises(self.rebuild.DamagedPdf):
                change(data)

    def test_a_good_file_is_rebuilt_whole_and_can_be_rebuilt_again(self):
        import pikepdf
        copy = self.rebuild.linearize_pdf_sync(self.sample())
        turned = self.rebuild.rotate_pdf_pages_sync(copy, 90, False, [1])
        with pikepdf.open(io.BytesIO(turned)) as pdf:
            self.assertEqual([int(page.get("/Rotate", 0)) for page in pdf.pages], [0, 90, 0])
            self.assertIn(b"(page 2)", pdf.pages[2].obj.Contents.read_bytes())

    def test_a_cut_off_file_is_refused(self):
        good = self.sample()
        for part in (0.98, 0.9, 0.7, 0.5, 0.3, 0.05):
            with self.subTest(kept=part):
                self.refuses(good[: int(len(good) * part)])

    def test_a_garbled_page_is_refused(self):
        good = self.sample()
        page = good.index(b"stream\n", good.index(b"endstream") + 9) + 7
        for at in (page + 2, page + 5, page + 20):
            for junk in (b"\0", b"\xff"):
                with self.subTest(at=at - page, junk=junk):
                    self.refuses(good[:at] + junk * 30 + good[at + 30:])


if __name__ == "__main__":
    unittest.main()
