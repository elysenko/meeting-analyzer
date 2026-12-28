import { expect, test } from '@playwright/test';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

export const contract = {
  name: 'member-one-sees-damaged-note',
  role: 'member-one',
  start: '/',
  ends: [{ kind: 'textVisible' }],
  description: 'Member one opens a good and a cut-off PDF: only the cut-off one has the note, only the good one turns.',
};

// No recording or picture is kept: it could hold the login.
test.use({ trace: 'off', screenshot: 'off', video: 'off' });

// The sign-in service and the made-up PDF are the two-people check's own.
const PYTHON = `import base64, json, sys
sys.path.insert(0, sys.argv[1])
from two_people_stay_apart import SIGN_IN, pdf
print(json.dumps([SIGN_IN, base64.b64encode(pdf("look")).decode()]))`;
const folder = fileURLToPath(new URL('../acceptance', import.meta.url));
const [SIGN_IN, encoded] = JSON.parse(execFileSync('python3', ['-Bc', PYTHON, folder], { encoding: 'utf8' }));
const whole = Buffer.from(encoded, 'base64');
const FILES = { 'good.pdf': whole, 'cut-off.pdf': whole.subarray(0, Math.floor(whole.length * 0.7)) };

const workspaces = [];
const steps = [];
const saw = (text) => steps.push({ text, ok: true });

/** Ask the app from its own page, which signs the request. */
const ask = (page, method, path, body = undefined) => page.evaluate(async ([method, path, body]) => {
  const answer = await fetch(path, { method, headers: { 'Content-Type': 'application/json' }, body });
  return { status: answer.status, data: await answer.json() };
}, [method, path, body && JSON.stringify(body)]);

/** The password is posted to the sign-in service, not typed, so no page or error text ever shows it. */
async function signIn(page, baseURL) {
  const { JOURNEY_MEMBER_ONE_EMAIL: username, JOURNEY_MEMBER_ONE_PASSWORD: password } = process.env;
  expect(Boolean(username && password), 'the login of member one is set').toBe(true);
  await page.goto('/auth/login');
  const { action, hidden } = await page.evaluate(() => {
    const form = document.querySelector('input[type=password]').form;
    return { action: form.action, hidden: Object.fromEntries(new FormData(form)) };
  });
  expect(new URL(action).origin, 'the password goes to the sign-in service').toBe(SIGN_IN);
  const answer = await page.request.post(action, { form: { ...hidden, username, password } });
  expect(new URL(answer.url()).origin, 'signing in leads back to the app').toBe(new URL(baseURL).origin);
  saw('Member one signs in');
}

/** Open a document from the list and make it full screen, the way a person does. */
async function open(page, workspace, name) {
  await page.goto(`/?w=${workspace}&tab=wsDocumentsTab`);
  await page.getByTestId('document-open-button').filter({ hasText: name }).click();
  await expect(page.getByTestId('document-full-screen-button'), `${name} opens`).toBeVisible();
}

test(contract.name, async ({ page, baseURL }) => {
  test.setTimeout(8 * 60 * 1000);
  const note = page.getByTestId('document-damaged-note');
  const view = page.getByTestId('document-full-screen-view');
  const message = page.getByTestId('document-turn-message');
  await signIn(page, baseURL);

  await page.goto('/');
  const made = await ask(page, 'POST', '/workspaces', { name: 'Test damaged PDF note' });
  expect(made.status, 'a workspace is made').toBe(200);
  const workspace = made.data.id;
  workspaces.push(workspace);
  await page.goto(`/?w=${workspace}&tab=wsDocumentsTab`);
  await expect(page.getByTestId('document-list-empty-message'), 'the new workspace opens').toBeVisible();
  const files = Object.entries(FILES).map(([name, buffer]) => ({ name, mimeType: 'application/pdf', buffer }));
  await page.getByTestId('document-file-input').setInputFiles(files);
  const documents = `/workspaces/${workspace}/documents`;
  const read = async () => {
    const { data } = await ask(page, 'GET', documents);
    const found = await Promise.all(data.map(({ id }) => ask(page, 'GET', `${documents}/${id}`)));
    return found.filter(({ data: one }) => one.has_text || one.is_damaged).length;
  };
  await expect.poll(read, { message: 'the app reads both PDFs', timeout: 3 * 60 * 1000 }).toBe(files.length);
  saw('Uploads a good PDF and one with its end cut off');

  await open(page, workspace, 'good.pdf');
  await expect(note, 'the good PDF has no note').toHaveCount(0);
  saw('The good PDF opens without a note');
  await page.getByTestId('document-full-screen-button').click();
  const before = await view.getAttribute('src');
  await page.getByTestId('document-turn-button').click();
  await expect(view, 'the turn button changes the view of the good PDF').not.toHaveAttribute('src', before);
  await expect(message, 'turning the good PDF gives no complaint').toHaveText('Page');
  saw('The turn button turns the good PDF');

  await open(page, workspace, 'cut-off.pdf');
  await expect(note, 'the cut-off PDF has the note').toBeVisible();
  await expect(note).toContainText('This PDF looks damaged, cut off or locked');
  await expect(note).toContainText('It is shown exactly as it was uploaded.');
  saw(`The cut-off PDF shows the note: ${await note.innerText()}`);
  await page.getByTestId('document-full-screen-button').click();
  await page.getByTestId('document-turn-button').click();
  await expect(message, 'the turn button says why it does nothing').toContainText('Nothing was changed');
  await expect(view, 'the view stays the uploaded file').toHaveAttribute('src', /\/raw$/);
  saw(`The turn button leaves the cut-off PDF alone: ${await message.innerText()}`);

  for (const { id, filename } of (await ask(page, 'GET', documents)).data) {
    const kept = await page.request.get(`${documents}/${id}/download`);
    expect((await kept.body()).equals(FILES[filename]), `${filename} downloads as it was uploaded`).toBe(true);
  }
  saw('Both PDFs download exactly as they were uploaded');
});

// Remove only what this journey made. A document goes first: removing its workspace would leave the file in storage.
test.afterEach(async ({ page }) => {
  for (const workspace of workspaces) {
    await page.goto('/');
    const { data } = await ask(page, 'GET', `/workspaces/${workspace}/documents`);
    const paths = [...data.map(({ id }) => `/workspaces/${workspace}/documents/${id}`), `/workspaces/${workspace}`];
    for (const path of paths) expect((await ask(page, 'DELETE', path)).status, `${path} is removed`).toBe(200);
    saw(`Removes the workspace. PDFs removed with it: ${data.length}`);
  }
});

test.afterEach(() => {
  test.info().annotations.push({ type: 'journey-steps', description: JSON.stringify(steps) });
});
