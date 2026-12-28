"""The journeys keep every line the two-people check prints, and a check that is stopped still removes what it made.

Run as a file: python3 tests/test_journeys_keep_what_the_check_says.py. It needs Node, but no packages: the journey
files run with a small stand-in for Playwright and a made-up check, so no address is asked and no login is used.
"""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

JOURNEYS = Path(__file__).resolve().parent.parent / "journeys"
SHARED = JOURNEYS / "stays-out.mjs"
PLAYWRIGHT = """
const seen = { annotations: [] };
export const test = (name, body) => Object.assign(seen, { name, body });
test.setTimeout = () => {};
test.afterEach = (after) => Object.assign(seen, { after });
test.info = () => seen;
export const expect = (got, words) => ({ toBe: (wanted) => { if (got !== wanted) throw new Error(words); } });
export async function play() {
  const problem = await seen.body({ baseURL: 'https://made-up.invalid' }).then(() => null, (error) => error.message);
  seen.after();
  return { name: seen.name, problem, annotations: seen.annotations };
}
"""
PLAY = """
import './journeys/member.mjs';
import { play } from '@playwright/test';
console.log(JSON.stringify(await play()));
"""


@unittest.skipUnless(shutil.which("node"), "needs Node")
class Journeys(unittest.TestCase):
    def play(self, check, who="one", limit="13 * 60 * 1000"):
        """Run this member's journey with a made-up check; give its name, its problem and the steps it kept."""
        self.assertTrue(SHARED.exists(), "the journeys don't keep what the check prints")
        shared = SHARED.read_text(encoding="utf-8")
        self.assertEqual(shared.count("timeout: 13 * 60 * 1000"), 1)
        files = {"journeys/stays-out.mjs": shared.replace("13 * 60 * 1000", limit),
                 "journeys/member.mjs": (JOURNEYS / f"member-{who}-stays-out.spec.ts").read_text(encoding="utf-8"),
                 "acceptance/two_people_stay_apart.py": check, "play.mjs": PLAY,
                 "node_modules/@playwright/test/package.json": '{"type": "module", "main": "index.js"}',
                 "node_modules/@playwright/test/index.js": PLAYWRIGHT}
        with tempfile.TemporaryDirectory() as folder:
            for name, text in files.items():
                path = Path(folder, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            done = subprocess.run(["node", "play.mjs"], cwd=folder, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        played = json.loads(done.stdout)
        self.assertEqual([note["type"] for note in played["annotations"]], ["journey-steps"])
        steps = json.loads(played["annotations"][0]["description"])
        return played["name"], played["problem"], [(step["text"], step["ok"]) for step in steps]

    def test_each_file_sends_its_own_visitor_to_the_site_under_test(self):
        for who in ("one", "two"):
            name, problem, steps = self.play("import sys; print('ok', *sys.argv[1:])", who)
            self.assertEqual((name, problem), (f"member-{who}-stays-out", None))
            self.assertEqual(steps, [(f"ok https://made-up.invalid {who.capitalize()}", True)])
            journey = (JOURNEYS / f"member-{who}-stays-out.spec.ts").read_text(encoding="utf-8")
            self.assertIn(f"role: 'member-{who}'", journey)  # the platform looks this person's login up by it

    def test_a_failed_check_keeps_every_line_and_starts_its_problem_with_the_wrong_one(self):
        said = "ok     signed in", "WRONG  a door is open: 200", "ok     a door is closed: 404", "FAILED"
        _, problem, steps = self.play(f"import sys; print({chr(10).join(said)!r}); sys.exit(1)")
        self.assertEqual(problem, "WRONG  a door is open: 200\nFAILED")
        self.assertEqual(steps, list(zip(said, (True, False, True, False))))

    def test_a_check_that_breaks_says_why(self):
        _, problem, steps = self.play("raise ValueError('the page is empty')")
        self.assertIn("the page is empty", problem)
        self.assertIn(("ValueError: the page is empty", False), steps)

    def test_a_check_that_takes_too_long_is_stopped_and_cleans_up(self):
        check = "import time\ntry:\n    print('ok     started')\n    time.sleep(50)\nfinally:\n    print('cleaned up')"
        _, problem, steps = self.play(check, limit="2000")
        self.assertIsNotNone(problem)
        self.assertEqual(steps[0], ("ok     started", True))
        self.assertIn(("cleaned up", False), steps)


if __name__ == "__main__":
    unittest.main()
