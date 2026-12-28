"""A saved Generate task says what was left out for the person looking, and looking never replaces hidden notes.

Run as a file: python3 tests/test_a_saved_task_says_what_was_left_out.py. The page's own code runs in node.
"""
import html
import json
import pathlib
import re
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
STEPS = ("setup", "research", "intake", "review")
PICKS = "Left out because you can't open them: "
STAY = " They stay saved in this task."
NOTES = ("The AI's earlier notes are hidden because they may use something you can't open. "
         "Making them again replaces the saved ones for everyone.")
PAGE = """
var elements = {}, started = 0, GENERATE_TEMPLATES = {}, DOCUMENT_UPLOAD_ACCEPT = '', currentWorkspaceId = 7;
var pendingGenerateAutoSelectedDocIds = [], generateTemplateOutlineRendered = false;
var generateSupportData = {meetings: [], documents: [], research: []};
var document = {getElementById: id => elements[id] = elements[id] || {style: {}}, querySelectorAll: () => []};
var generateTaskBodyEl = {}, generateTaskStatusEl = {};
var esc = s => String(s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
var fmtDate = String, fmtDateTime = String, generateStepLabel = String, generateStepButtonClass = String;
var currentGenerateDisplayedStep = () => currentGenerateTask.current_step;
var isEditableGenerateRun = () => currentGenerateTask.is_editable_run;
var renderContextChecklist = () => '', renderQuestionPlan = () => '', renderTemplateDraftPreview = () => '';
var renderGenerateReviewBlockers = () => '', generateDocumentContextMeta = String;
var updateTaskHints = () => {}, syncQuestionActivityDom = () => {}, renderTemplateOutlinePanel = () => {};
var renderGenerateSupportingUploadSurface = () => {}, syncGenerateSetupSavedSignature = () => {};
var addTemplateChatBubble = () => {}, runGenerateResearch = async () => { started += 1; };
"""


class SavedTask(unittest.TestCase):
    def shown(self, step="setup", **task):
        """What the page draws for one open task, and how often it started research by itself."""
        page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        task = {"id": 1, "title": "Plan", "todo": {"task": "Write plan"}, "current_step": step,
                "is_editable_run": True, **task}
        script = PAGE + f"var currentGenerateTask = {json.dumps(task)};\n"
        for name in ("renderGenerateLeftOut", "renderGenerateTaskWorkspace"):
            start = page.find(f"function {name}(")
            self.assertGreater(start, 0, f"the page has no {name}")
            script += page[start:page.index("\n}\n", start) + 3]
        script += "renderGenerateTaskWorkspace(); console.log(JSON.stringify([generateTaskBodyEl.innerHTML, started]));"
        done = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)
        drawn, started = json.loads(done.stdout)
        return drawn, html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", drawn))), started

    def test_every_step_names_how_many_of_each_kind(self):
        for step in STEPS:
            with self.subTest(step):
                text = self.shown(step, left_out={"meeting": 1, "document": 2, "research": 3})[1]
                self.assertIn(PICKS + "1 meeting, 2 documents, 3 research items." + STAY, text)
                self.assertNotIn(NOTES, text)

    def test_a_kind_with_nothing_left_out_is_not_named(self):
        text = self.shown(left_out={"meeting": 2, "document": 0, "research": 1})[1]
        self.assertIn(PICKS + "2 meetings, 1 research item." + STAY, text)
        self.assertIn(PICKS + "1 document." + STAY, self.shown(left_out={"document": 1})[1])

    def test_hidden_notes_are_said_with_or_without_a_pick(self):
        for step in STEPS:
            with self.subTest(step):
                text = self.shown(step, left_out={"notes": True})[1]
                self.assertIn(NOTES, text)
                self.assertNotIn(PICKS, text)
        text = self.shown(left_out={"meeting": 1, "notes": True})[1]
        self.assertIn(PICKS + "1 meeting." + STAY, text)
        self.assertIn(NOTES, text)

    def test_nothing_is_said_when_nothing_was_left_out(self):
        for task in ({}, {"left_out": None}, {"left_out": {}}):
            for step in STEPS:
                with self.subTest(step, task=task):
                    text = self.shown(step, **task)[1]
                    self.assertNotIn("Left out", text)
                    self.assertNotIn("hidden", text)

    def test_looking_does_not_replace_hidden_notes(self):
        drawn, _, started = self.shown("research", left_out={"notes": True})
        self.assertEqual(started, 0, "opening the step started research and would replace the hidden notes")
        self.assertIn('data-gaction="run-quick-research"', drawn, "the person has no button to make them again")

    def test_a_new_task_still_starts_by_itself(self):
        for left_out in ({}, {"meeting": 1}):
            with self.subTest(left_out=left_out):
                self.assertEqual(self.shown("research", left_out=left_out)[2], 1)

    def test_an_older_attempt_has_no_button(self):
        drawn, _, started = self.shown("research", left_out={"notes": True}, is_editable_run=False)
        self.assertEqual(started, 0)
        self.assertNotIn("run-quick-research", drawn)


if __name__ == "__main__":
    unittest.main()
