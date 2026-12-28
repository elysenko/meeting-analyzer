"""Rotating pages changes the copy people view, never the file they uploaded.

Run as a file: python3 tests/test_rotating_keeps_the_uploaded_file.py. The in-memory database and
file store come from test_original_files_stay_unchanged.py. The page's own functions run in node.
"""
import asyncio
import json
import subprocess
import sys
import types
import unittest
from datetime import datetime

import test_original_files_stay_unchanged as stand_ins

ROOT, ORIGINAL_KEY, ORIGINAL = stand_ins.ROOT, stand_ins.ORIGINAL_KEY, stand_ins.ORIGINAL

# Just enough of a browser to open the full-screen view and press its rotate button.
BROWSER = """
var __BASE = '/app', currentWorkspaceId = 7, currentDetailDocumentId = 1;
class Element {
  constructor() { this.children = []; this.on = {}; this.style = {}; this.dataset = {}; }
  addEventListener(name, run) { (this.on[name] = this.on[name] || []).push(run); }
  removeEventListener() {}
  setAttribute() {}
  appendChild(child) { this.children.push(child); if (child.id) byId[child.id] = child; }
  contains(child) { return this.children.includes(child); }
  remove() {}
}
var byId = {}, frame = new Element(), window = new Element();
var document = { body: new Element(), createElement: () => new Element(), getElementById: id => byId[id] };
byId.docPreviewMedia = { querySelector: tag => tag === 'iframe' ? frame : null };
var address = doc => getDocumentPreviewHtml(doc).match(/src="([^"]+)"/)[1];
"""


class FailingStorage(stand_ins.FakeStorage):
    async def put_object(self, **kwargs):
        raise RuntimeError("storage is full")


class Rotating(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(ROOT))
        self.addCleanup(sys.path.remove, str(ROOT))
        self.database, self.storage = stand_ins.FakeDatabase(), stand_ins.FakeStorage()

    def app(self):
        from services import pdf_fast_view
        state = types.SimpleNamespace(db_pool=self.database, minio_client=object())
        return stand_ins.load(
            "main_live.py",
            {"rotate_document_pages", "get_document_detail", "_serialize_document_row", "delete_document"},
            app=types.SimpleNamespace(state=state), _get_minio_client=self.storage.open,
            _rotate_pdf_pages_sync=lambda data, *a: data + b" +90", _ensure_user_workspace=stand_ins.nothing,
            _supports_document_text_extraction=lambda *a: True, HTTPException=RuntimeError,
            asyncpg=types.SimpleNamespace(Record=dict), datetime=datetime, Any=object, Request=object, RotatePagesRequest=object,
            save_rotated_copy=getattr(pdf_fast_view, "save_rotated_copy", None),
        )

    def rotate(self):
        body = types.SimpleNamespace(degrees=90, landscape_only=False, page_indices=None)
        return asyncio.run(self.app()["rotate_document_pages"](None, 7, 1, body))

    def viewed(self):
        return self.storage.files[self.database.document["preview_pdf_key"]]

    def page(self, script):
        """Run the page's own viewer functions, then the script; return what it prints."""
        html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        names = ("pdfViewUrl", "getDocumentPreviewHtml", "expandDocPreview")
        starts = [html.find(f"function {name}(") for name in names]
        functions = "".join(html[at:html.index("\n}\n", at) + 3] for at in starts if at >= 0)
        done = subprocess.run(["node", "-e", BROWSER + functions + script], capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout)

    def test_the_uploaded_file_survives_two_rotations(self):
        self.rotate()
        self.assertEqual(self.storage.files[ORIGINAL_KEY], ORIGINAL)
        self.assertEqual(self.viewed(), ORIGINAL + b" +90")
        self.rotate()
        self.assertEqual(self.storage.files[ORIGINAL_KEY], ORIGINAL)
        self.assertEqual(self.viewed(), ORIGINAL + b" +90 +90", "the second turn must build on the first")
        self.assertEqual(self.database.document["object_key"], ORIGINAL_KEY)
        self.assertEqual(len(self.storage.files), 2, "only the upload and the current viewing copy are kept")

    def test_an_office_file_turns_only_its_viewing_copy(self):
        self.database.document.update(filename="plan.docx", mime_type="application/msword", preview_pdf_key="old.pdf")
        self.storage.files["old.pdf"] = b"converted"
        self.rotate()
        self.assertEqual(self.viewed(), b"converted +90")
        self.assertEqual(self.storage.files[ORIGINAL_KEY], ORIGINAL)
        self.assertNotIn("old.pdf", self.storage.files)

    def test_a_viewing_copy_that_is_the_upload_itself_is_kept(self):
        self.database.document["preview_pdf_key"] = ORIGINAL_KEY
        self.rotate()
        self.assertEqual(self.storage.files[ORIGINAL_KEY], ORIGINAL)
        self.assertEqual(self.viewed(), ORIGINAL + b" +90")

    def test_a_failed_save_changes_nothing(self):
        self.rotate()
        record, files = dict(self.database.document), dict(self.storage.files)
        self.storage = FailingStorage()
        self.storage.files = dict(files)
        with self.assertRaises(RuntimeError):
            self.rotate()
        self.assertEqual((self.database.document, self.storage.files), (record, files))

    def test_deleting_a_rotated_document_leaves_no_file_behind(self):
        self.rotate()
        self.rotate()
        asyncio.run(self.app()["delete_document"](None, 7, 1))
        self.assertEqual(self.storage.files, {})

    def test_the_page_opens_the_rotated_copy_at_a_new_address_each_time(self):
        upload = asyncio.run(self.app()["get_document_detail"](None, 7, 1))
        script = "console.log(JSON.stringify([%s].map(address)))"
        addresses = self.page(script % ", ".join(map(json.dumps, [upload, self.rotate(), self.rotate()])))
        self.assertEqual(addresses[0], "/app/documents/1/raw")
        self.assertTrue(all(a.startswith("/app/documents/1/preview?v=") for a in addresses[1:]), addresses)
        self.assertEqual(len(set(addresses)), 3, "browsers keep a file for an hour, so each copy needs its own address")

    def test_the_button_shows_the_rotated_copy_in_both_views(self):
        views = self.page("""
          var rotated = %s, reply = { ok: true, json: async () => rotated };
          var fetch = async () => reply;
          frame.src = '/app/documents/1/raw';
          expandDocPreview();
          var overlay = document.body.children[0], button = byId.docFsRotateBtn;
          button.on.click[0]().then(() => console.log(JSON.stringify(
            [frame.src, overlay.children[overlay.children.length - 1].src, address(rotated), button.title])));
        """ % json.dumps(self.rotate()))
        self.assertIn("/preview?v=", views[2])
        self.assertEqual(views[:2], [views[2], views[2]])
        self.assertIn("Download", views[3], "the button says where the uploaded file is")


if __name__ == "__main__":
    unittest.main()
