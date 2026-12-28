// The journey both member files share: run the two-people script with one person as the visitor and keep what it says.
import { expect, test } from '@playwright/test';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

const script = fileURLToPath(new URL('../acceptance/two_people_stay_apart.py', import.meta.url));
const isRight = (line) => /^(ok|PASSED)\b/.test(line);

// No page is opened, so no picture or recording can hold a password. The script never prints one.
export function staysOut(name, visitor) {
  const lines = [];

  test(name, async ({ baseURL }) => {
    test.setTimeout(15 * 60 * 1000);
    // Stopped two minutes early, the way Ctrl-C does it, the script still removes what it made.
    const limit = { timeout: 13 * 60 * 1000, killSignal: 'SIGINT' };
    const run = spawn('python3', ['-u', script, baseURL, visitor], { stdio: ['ignore', 'pipe', 'pipe'], ...limit });
    for (const input of [run.stdout, run.stderr]) createInterface({ input }).on('line', (line) => lines.push(line));
    const [status] = await once(run, 'close');
    expect(status, lines.filter((line) => !isRight(line)).join('\n')).toBe(0);
  });

  // The report keeps a journey's steps and drops its printed output, so every line becomes a step.
  test.afterEach(() => {
    const steps = lines.map((text) => ({ text, ok: isRight(text) }));
    test.info().annotations.push({ type: 'journey-steps', description: JSON.stringify(steps) });
  });
}
