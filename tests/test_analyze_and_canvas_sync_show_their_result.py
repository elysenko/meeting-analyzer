"""After Analyze or a Canvas sync, people see what happened, including anything that went wrong.

Run as a file: python3 tests/test_analyze_and_canvas_sync_show_their_result.py. The web framework and database
stand-ins come from test_storage_off_is_said_plainly.py. The page's own functions run in node.
"""
import asyncio
import json
import subprocess
import unittest

import test_storage_off_is_said_plainly as stand_ins

# Just enough of a browser to press "Sync" and read the status box afterwards.
BROWSER = """
var currentWorkspaceId = 7, canvasGlobalStatus = null, calls = [];
class Element {
  constructor() { this.style = {}; this.markup = ''; this.children = []; this.textContent = ''; }
  set innerHTML(markup) { this.markup = markup; this.children = []; }
  get innerHTML() { return this.markup; }
  appendChild(child) { this.children.push(child); }
  get seen() { return this.markup.replace(/<[^>]+>/g, '') + this.children.map(c => c.textContent + c.seen).join(''); }
}
var elements = {};
var document = {
  getElementById: id => elements[id] || (elements[id] = new Element()),
  createElement: () => new Element(),
};
function esc(text) { return text || ''; }
function loadDocuments() { calls.push('documents'); }
function loadWorkspaceCalendar() { calls.push('calendar'); }
async function fetch(url) {
  if (url.endsWith('/canvas-sync')) {
    if (typeof switchTo !== 'undefined') currentWorkspaceId = switchTo;
    if (reply === null) throw new Error('offline');
    return { ok: !reply.detail, json: async () => reply };
  }
  return { ok: true, json: async () => ({ connected: true, linked: true, course_name: 'Biology' }) };
}
"""
SYNCED = {"success": True, "synced": {"assignments": 2, "files": 1, "syllabus": True}, "errors": None}


class ResultsAreShown(stand_ins.StorageOff):
    def sync(self, reply, before=""):
        """Press Sync with this answer from the app; return what the page shows and what it reloaded."""
        html = (stand_ins.ROOT / "static" / "index.html").read_text(encoding="utf-8")
        names = ("refreshCanvasStatus", "canvasSyncMessage", "triggerCanvasSync")
        starts = [html.find(f"function {name}(") for name in names]
        functions = "".join(
            ("" if name == "canvasSyncMessage" else "async ") + html[at:html.index("\n}\n", at) + 3]
            for name, at in zip(names, starts) if at >= 0
        )
        script = f"""var reply = {json.dumps(reply)}; {before}
        triggerCanvasSync().then(() => new Promise(done => setTimeout(done, 20))).then(() => console.log(JSON.stringify(
          {{seen: document.getElementById('wsCanvasStatus').seen, calls: calls,
            busy: document.getElementById('wsCanvasSyncBtn').disabled}})));"""
        done = subprocess.run(["node", "-e", BROWSER + functions + script], capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)
        page = json.loads(done.stdout)
        self.assertFalse(page["busy"], "the Sync button must work again afterwards")
        return page

    def test_analyze_answers_with_the_analyzed_document(self):
        analyzed = []

        async def fetchrow(query, *args):
            return {"id": 1, "extracted_text": "notes", "executive_summary": "A summary" if analyzed else None}

        async def analyze(doc_id, workspace_id, text):
            analyzed.append((doc_id, workspace_id, text))

        self.database.fetchrow = fetchrow
        space = self.app(None, "analyze_document_summary", "get_document_detail")
        space.update(_analyze_document_and_store=analyze, _serialize_document_row=lambda row, include_text: dict(row))
        document = asyncio.run(space["analyze_document_summary"](self.REQUEST, 7, 1))
        self.assertEqual(document["executive_summary"], "A summary")
        self.assertEqual(analyzed, [(1, 7, "notes")])

    def test_a_sync_says_what_came_in_and_reloads_the_lists(self):
        page = self.sync(SYNCED)
        self.assertIn("Biology", page["seen"])
        self.assertIn("Synced: 2 assignments, 1 files, syllabus", page["seen"])
        self.assertEqual(sorted(page["calls"]), ["calendar", "documents"])

    def test_a_file_that_was_not_synced_is_named_with_the_reason(self):
        page = self.sync({**SYNCED, "errors": ["plan.pdf: " + stand_ins.STORAGE_OFF, "notes.pdf: too big"]})
        self.assertIn("Synced: 2 assignments", page["seen"])
        self.assertIn("plan.pdf: " + stand_ins.STORAGE_OFF, page["seen"])
        self.assertIn("notes.pdf: too big", page["seen"])

    def test_a_sync_that_failed_says_why(self):
        for reply, reason in (({"error": "Canvas not connected"}, "Canvas not connected"),
                              ({"detail": "Canvas token expired"}, "Canvas token expired"), (None, "Sync failed.")):
            with self.subTest(reason=reason):
                seen = self.sync(reply)["seen"]
                self.assertIn("Sync failed.", seen)
                self.assertIn(reason, seen)

    def test_the_result_is_not_shown_on_another_workspace(self):
        page = self.sync(SYNCED, before="var switchTo = 8;")
        self.assertNotIn("Synced:", page["seen"])


def load_tests(loader, tests, pattern):
    """Only this file's own tests; the shared ones run from their own file."""
    names = [name for name in vars(ResultsAreShown) if name.startswith("test_")]
    return unittest.TestSuite(ResultsAreShown(name) for name in names)


if __name__ == "__main__":
    unittest.main()
