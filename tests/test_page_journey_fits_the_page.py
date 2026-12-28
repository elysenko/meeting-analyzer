"""The journey that opens PDFs on the page finds what it looks for there, gives its password to nobody else, and says
what it really removed.

Run as a file: python3 tests/test_page_journey_fits_the_page.py. The second part needs Node, but no packages: the
journey runs with a small stand-in for Playwright, so no address is asked and no real login is used.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOURNEY = ROOT / "journeys" / "member-one-sees-damaged-note.spec.ts"
CHECK = ROOT / "acceptance" / "two_people_stay_apart.py"
LOGIN = {"JOURNEY_MEMBER_ONE_EMAIL": "one@example.invalid", "JOURNEY_MEMBER_ONE_PASSWORD": "made-up"}
PLAYWRIGHT = """
const seen = { annotations: [], after: [] };
export const test = (name, body) => Object.assign(seen, { body });
Object.assign(test, { use() {}, setTimeout() {}, afterEach: (hook) => seen.after.push(hook), info: () => seen });
export const expect = (got, words) => ({
  toBe: (wanted) => { if (got !== wanted) throw new Error(words); },
  toBeVisible: () => { throw new Error(words); },
});
/** Without a list of uploaded documents, signing in leads away from the app. With one, no workspace ever opens. */
export async function play(action, uploaded) {
  const posted = [];
  const back = uploaded ? 'https://made-up.invalid/' : 'https://nowhere.invalid/';
  const post = async (address) => { posted.push(address); return { url: () => back }; };
  const answer = (path) => ({ status: 200, data: path.endsWith('/documents') ? uploaded : { id: 7 } });
  const evaluate = async (_, asked) => asked ? answer(asked[1]) : { action, hidden: {} };
  const page = { goto() {}, evaluate, getByTestId() {}, request: { post } };
  const problem = await seen.body({ page, baseURL: 'https://made-up.invalid' }).then(() => null, (e) => e.message);
  for (const hook of seen.after) await hook({ page });
  return { posted, problem, kept: seen.annotations };
}
"""
PLAY = """
import './journeys/journey.mjs';
import { play } from '@playwright/test';
console.log(JSON.stringify(await play(process.argv[2], JSON.parse(process.argv[3]))));
"""


class PageJourney(unittest.TestCase):
    def test_the_page_has_every_name_the_journey_looks_for(self):
        self.assertTrue(JOURNEY.exists(), "no journey opens a PDF on the page")
        page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        given = re.findall(r"""(?:data-testid=|dataset\.testid = )["']([^"']+)["']""", page)
        wanted = set(re.findall(r"getByTestId\('([^']+)'\)", JOURNEY.read_text(encoding="utf-8")))
        self.assertGreater(len(wanted), 5)
        self.assertEqual({name: given.count(name) for name in wanted}, dict.fromkeys(wanted, 1))

    def play(self, action, login=LOGIN, uploaded=None):
        """Run the journey with a sign-in form that sends to this address; give what was posted and what went wrong."""
        files = {"journeys/journey.mjs": JOURNEY.read_text(encoding="utf-8"), "play.mjs": PLAY,
                 "acceptance/two_people_stay_apart.py": CHECK.read_text(encoding="utf-8"),
                 "node_modules/@playwright/test/package.json": '{"type": "module", "main": "index.js"}',
                 "node_modules/@playwright/test/index.js": PLAYWRIGHT}
        env = {name: value for name, value in os.environ.items() if not name.startswith("JOURNEY_")} | login
        with tempfile.TemporaryDirectory() as folder:
            for name, text in files.items():
                path = Path(folder, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            done = subprocess.run(["node", "play.mjs", action, json.dumps(uploaded)], cwd=folder, env=env,
                                  capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        played = json.loads(done.stdout)
        self.assertEqual([note["type"] for note in played["kept"]], ["journey-steps"])
        self.steps = [step["text"] for step in json.loads(played["kept"][0]["description"])]
        return played["posted"], played["problem"]

    @unittest.skipUnless(shutil.which("node"), "needs Node")
    def test_the_password_goes_to_the_sign_in_service_only(self):
        self.assertTrue(JOURNEY.exists(), "no journey opens a PDF on the page")
        sys.path.insert(0, str(CHECK.parent))
        from two_people_stay_apart import SIGN_IN
        self.assertEqual(self.play(f"{SIGN_IN}/form"), ([f"{SIGN_IN}/form"], "signing in leads back to the app"))
        self.assertEqual(self.play("https://elsewhere.invalid/form"),
                         ([], "the password goes to the sign-in service"))
        self.assertEqual(self.play(f"{SIGN_IN}/form", login={}), ([], "the login of member one is set"))

    @unittest.skipUnless(shutil.which("node"), "needs Node")
    def test_a_run_that_stops_early_says_how_many_pdfs_it_removed(self):
        sys.path.insert(0, str(CHECK.parent))
        from two_people_stay_apart import SIGN_IN
        for uploaded in ([], [{"id": 3}]):
            _, problem = self.play(f"{SIGN_IN}/form", uploaded=uploaded)
            self.assertEqual(problem, "the new workspace opens")
            self.assertEqual(self.steps, ["Member one signs in",
                                          f"Removes the workspace. PDFs removed with it: {len(uploaded)}"])


if __name__ == "__main__":
    unittest.main()
