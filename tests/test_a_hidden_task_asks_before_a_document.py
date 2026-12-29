"""The page asks before a document is made that the server says everyone would be able to read, and only then.

Run as a file: python3 tests/test_a_hidden_task_asks_before_a_document.py. The page's own code runs in node.
"""
import json
import pathlib
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
QUESTION = "Everyone in this workspace will be able to read the document. Make it?"
PAGE = """
var sent = [], asked = [], ended = [], failed = [], button = {}, currentWorkspaceId = 7, currentGenerateTaskId = 1;
var currentGenerateTask = {output_type: 'pdf'}, generateTaskStatusEl = {}, currentGenerateDisplayedStep = () => 'review';
var document = {querySelector: () => button, getElementById: () => null};
var window = {confirm: text => { asked.push(text); return SAYS_YES; }};
var beginGenerateTaskAction = () => {}, finishGenerateTaskAction = text => ended.push(text);
var failGenerateTaskAction = text => failed.push(String(text)), setGenerateTaskStatus = () => {};
var isEditableGenerateRun = () => true, showGenerateHistoricalRunMessage = () => {}, esc = String;
var nothing = async () => {}, loadDocuments = nothing, loadDocCtx = nothing, loadGenerateDocCtx = nothing;
var loadWorkspaceTodos = nothing, loadGenerateSessions = nothing, loadGenerateSupportData = nothing;
var reloadCurrentGenerateTask = nothing, renderGenerateTaskWorkspace = () => {};
var fetch = async (url, options) => {
  sent.push(JSON.parse(options.body));
  var [status, answer] = ANSWERS.shift();
  return new Response(typeof answer === 'string' ? answer : JSON.stringify(answer), {status: status});
};
"""
MADE = [200, json.dumps({"result": {"document": {"id": 5, "filename": "plan.pdf"}}}) + "\n"]


class HiddenTask(unittest.TestCase):
    def press(self, answers, says_yes=True):
        """Press Generate once: what the page sent, what it asked, and how it ended."""
        page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        script = f"var ANSWERS = {json.dumps(answers)}, SAYS_YES = {json.dumps(says_yes)};\n{PAGE}"
        for name in ("parseJSONError", "generateDeliverableFromTask"):
            start = page.find(f"async function {name}(")
            self.assertGreater(start, 0, f"the page has no {name}")
            script += page[start:page.index("\n}\n", start) + 3]
        script += ("generateDeliverableFromTask().catch(() => {}).then(() => console.log(JSON.stringify("
                   "[sent, asked, ended, failed, button.disabled])));")
        done = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)
        sent, asked, ended, failed, waiting = json.loads(done.stdout)
        self.assertFalse(waiting, "the button stays grey")
        return sent, asked, ended, failed

    def test_an_ordinary_task_asks_nothing(self):
        sent, asked, ended, failed = self.press([MADE])
        self.assertEqual((len(sent), asked, failed), (1, [], []))
        self.assertFalse(sent[0].get("everyone_may_read"))
        self.assertIn("plan.pdf", ended[0])

    def test_a_yes_makes_the_document(self):
        sent, asked, ended, failed = self.press([[409, {"detail": QUESTION}], MADE])
        self.assertEqual(asked, [QUESTION])
        self.assertEqual([bool(body.get("everyone_may_read")) for body in sent], [False, True])
        self.assertEqual({body["output_type"] for body in sent}, {"pdf"})
        self.assertIn("plan.pdf", ended[0])
        self.assertEqual(failed, [])

    def test_a_no_sends_nothing_more(self):
        sent, asked, ended, failed = self.press([[409, {"detail": QUESTION}]], says_yes=False)
        self.assertEqual((len(sent), asked, failed), (1, [QUESTION], []))
        self.assertEqual(ended, ["No document was made."])

    def test_a_refusal_is_shown_and_asks_nothing(self):
        for answers in ([[403, {"detail": "Not open to you"}]], [[409, {"detail": QUESTION}], [403, {"detail": "Not open to you"}]]):
            with self.subTest(len(answers)):
                sent, asked, ended, failed = self.press(list(answers))
                self.assertEqual((len(sent), len(asked), ended), (len(answers), len(answers) - 1, []))
                self.assertIn("Not open to you", failed[0])


if __name__ == "__main__":
    unittest.main()
