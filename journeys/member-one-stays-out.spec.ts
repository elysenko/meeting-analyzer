import { expect, test } from '@playwright/test';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

export const contract = {
  name: 'member-one-stays-out',
  role: 'member-one',
  start: '/',
  ends: [{ kind: 'apiResult' }],
  description: 'Member one signs in, opens a meeting of their own, and is refused the meeting of member two.',
};

const script = fileURLToPath(new URL('../acceptance/two_people_stay_apart.py', import.meta.url));

// No page is opened, so no picture or recording can hold a password. The script never prints one.
test('member-one-stays-out', async ({ baseURL }) => {
  test.setTimeout(15 * 60 * 1000); // two meetings are summed up, and the script must reach its own clean-up
  const run = spawnSync('python3', [script, baseURL, 'One'], { encoding: 'utf8' });
  console.log(run.stdout);
  expect(run.status, `${run.stdout}${run.stderr}${run.error ?? ''}`).toBe(0);
});
