"""A workspace opens on the right tab at once, also when the AI service is slow, silent or refuses.

Run as a file: python3 tests/test_workspaces_open_without_the_ai_service.py. The page's own functions run in node;
every name they use that is not set below does nothing.
"""
import json
import pathlib
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
FUNCTIONS = ("async function _initFromUrl(", "async function _restoreFromUrl(", "async function openWorkspace(",
             "async function loadModelSettings(")
PAGE = """
const nothing = new Proxy(function () {}, {
  get: (_, name) => name === Symbol.toPrimitive ? () => '' : name === 'then' ? undefined : nothing,
  set: () => true, apply: () => nothing});
const did = [], address = '?w=7&tab=wsDocumentsTab';
const page = {
  currentWorkspaceId: null, _restoringFromPopstate: false, window: {location: {search: address}},
  guardLiveSessionWorkspaceNavigation: () => true, activateWorkspaceTab: tab => { did.push(tab); },
  setResearchInputStatus: text => { did.push(text); }, updateTaskHints: () => { did.push('model names'); },
  fetch: async () => ({json: async () => [{id: 7, name: 'Course', is_shared: false}]}),
  loadWorkspaceLLMPreferences: () => models, loadGlobalLLMDefaults: async () => {},
  loadRuntimeAssignments: async () => {}, loadSkillCatalog: async () => {},
};
const names = new Proxy(page, {
  has: (_, name) => typeof name === 'string' && (name in page || !(name in globalThis)),
  get: (_, name) => name === Symbol.unscopables ? undefined : name in page ? page[name] : nothing});
"""


class OpeningAWorkspace(unittest.TestCase):
    def opens(self, models, start="_initFromUrl()"):
        """What the page did, in order, after it was opened at the address of a workspace's Documents tab."""
        html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        found = [html.index(name) for name in FUNCTIONS if name in html]
        functions = "".join(html[at:html.index("\n}\n", at) + 3] for at in found)
        script = (f"{PAGE}const models = {models}; models.catch(() => {{}});\n"
                  f"with (names) {{\n{functions}\n{start}; }}\n"
                  "setTimeout(() => console.log(JSON.stringify(did)), 200);")
        done = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout)

    def test_the_tab_opens_while_the_ai_service_is_silent(self):
        for start in ("_initFromUrl()", "_restoreFromUrl()"):
            with self.subTest(start=start):
                did = self.opens("new Promise(() => {})", start)
                self.assertEqual([step for step in did if step.startswith("ws")], ["wsMeetingsTab", "wsDocumentsTab"])

    def test_the_model_names_are_filled_in_when_they_arrive(self):
        self.assertIn("model names", self.opens("Promise.resolve()"))
        self.assertNotIn("model names", self.opens("new Promise(() => {})"))

    def test_a_failure_is_still_said(self):
        did = self.opens("Promise.reject(new Error('no list'))")
        self.assertIn("Model configuration could not be loaded: no list", did)

    def test_an_answer_for_a_workspace_the_person_has_left_is_dropped(self):
        leave = "page.currentWorkspaceId = 8; refuse(new Error('late'));"
        late = f"new Promise((_, refuse) => setTimeout(() => {{ {leave} }}, 50))"
        self.assertNotIn("Model configuration could not be loaded: late", self.opens(late))


if __name__ == "__main__":
    unittest.main()
