"""The Documents list says so when the app has read a file and found no text in it.

Run as a file: python3 tests/test_documents_list_says_no_text.py. The page's own loadDocuments runs in node.
"""
import json
import pathlib
import re
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGE = """
var currentWorkspaceId = 7, _lastDocTableClickIdx = null, docSelectedIds = new Set(), elements = {};
var document = {getElementById: id => elements[id] = elements[id] || {style: {}}};
var esc = String, fmtBytes = String, fmtDate = String, docExtension = String, updateDocSelectUI = () => {};
var _driveIndicator = () => '', _canvasIndicator = () => '';
var fetch = async () => ({json: async () => documents});
"""
FILE = {"filename": "plan.pdf", "pending": False, "has_text": False, "has_summary": False, "is_image": False}


class DocumentsList(unittest.TestCase):
    def states(self, **file):
        """The Text and Summary words the list shows for one file."""
        html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        start = html.index("async function loadDocuments(")
        script = f"var documents = {json.dumps([{**FILE, 'id': 1, **file}])};" + html[start:html.index("\n}\n", start) + 3]
        script += "loadDocuments().then(() => console.log(elements.docTableBody.innerHTML));"
        done = subprocess.run(["node", "-e", PAGE + script], capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)
        return re.findall(r'<span class="doc-status-\w+">([^<]*)</span>', done.stdout)

    def test_a_file_without_text_says_so(self):
        self.assertEqual(self.states(), ["no text", "n/a"])

    def test_the_other_states_keep_their_words(self):
        self.assertEqual(self.states(pending=True), ["processing", "waiting"])
        self.assertEqual(self.states(has_text=True), ["extracted", "pending"])
        self.assertEqual(self.states(has_text=True, has_summary=True), ["extracted", "ready"])
        self.assertEqual(self.states(is_image=True), ["asset", "n/a"])


if __name__ == "__main__":
    unittest.main()
