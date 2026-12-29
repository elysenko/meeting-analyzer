"""When a Canvas file changes, its earlier version stays in the Documents list but never feeds an AI answer.

Run as a file: python3 tests/test_earlier_versions_stay_out_of_ai_answers.py. The app's own SQL runs in SQLite and
the page's own functions run in node. The other stand-ins come from the two test files imported below.
"""
import ast
import asyncio
import json
import logging
import re
import subprocess
import types
import unittest
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import test_importing_again_keeps_the_earlier_file as imports
import test_storage_off_is_said_plainly as stand_ins

COLUMNS = """
ALTER TABLE documents ADD COLUMN drive_file_id TEXT;
ALTER TABLE document_chunks ADD COLUMN workspace_id INTEGER DEFAULT 7;
ALTER TABLE document_chunks ADD COLUMN chunk_index INTEGER DEFAULT 0;
ALTER TABLE document_chunks ADD COLUMN char_start INTEGER DEFAULT 0;
ALTER TABLE document_chunks ADD COLUMN char_end INTEGER DEFAULT 0;
ALTER TABLE document_chunks ADD COLUMN embedding TEXT;
"""
# PostgreSQL's lists, similarity search and word search, in SQLite's words.
POSTGRES = (
    (r"= ANY\((\$\d+)::int\[\]\)", r"IN (SELECT value FROM json_each(\1))"),
    (r"dc\.embedding <=> \$\d+", "0.5"),
    (r"ts_rank_cd\(.*\) AS score", "1.0 AS score"),
    (r"dc\.search_vector @@ plainto_tsquery\('english', (\$\d+)\)", r"dc.content LIKE '%' || \1 || '%'"),
)
CURRENT, EARLIER = 1, 2
PAGE = """
var currentWorkspaceId = 7, currentGenerateTask = null, generateSupportData = {}, elements = {};
var _lastDocCtxClickIdx, _lastGenDocCtxClickIdx;
var document = { getElementById: id => elements[id] || (elements[id] = { style: {}, innerHTML: '' }) };
var esc = text => text, docExtension = () => 'pdf', _vectorBadge = () => '', _driveIndicator = () => '';
function applyGenerateDraftSelections() {}
function updateScopeBadge() {}
async function fetch(url) { return { ok: true, json: async () => url.endsWith('/documents') ? documents : [] }; }
"""


class Database(imports.Database):
    """Also answers the app's search queries."""

    def __init__(self):
        super().__init__()
        self.sql.executescript(COLUMNS)

    def run(self, query, args):
        for postgres, sqlite in POSTGRES:
            query = re.sub(postgres, sqlite, query)
        return super().run(query, [json.dumps(value) if isinstance(value, list) else value for value in args])

    async def fetch(self, query, *args):
        return self.run(query, args)


async def all_readable(pool, kind, numbers):
    """Who may read what is checked elsewhere: here everybody may read everything."""
    return set(numbers)


async def all_research(pool, numbers):
    return set(numbers)


def functions(path, *names, **values):
    """Return the named functions of one of the app's files, using these values for everything else they need."""
    tree = ast.parse((stand_ins.ROOT / path).read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    for node in tree.body:
        node.decorator_list = []
    space = {"Any": Any, "HTTPException": stand_ins.HTTPException, "Request": object, "ResearchRefineRequest": object,
             "DOCUMENT_RETRIEVAL_LIMIT": 5, "CHAT_SYSTEM_PROMPT": "", "logger": logging.getLogger("meeting-analyzer"),
             "_excerpt_text": lambda text, size: text or "", "_esc_xml": str, "_json_list": json.loads,
             "_document_query_text": lambda text: text, "embed_texts": lambda texts: [[0.5]],
             "_dedupe_document_refs": lambda found, limit: found, "_ensure_user_workspace": stand_ins.nothing,
             "readable": all_readable, "saved_tasks": types.SimpleNamespace(allowed_research=all_research), **values}
    exec(compile(tree, path, "exec"), space)
    return space


class EarlierVersions(imports.ImportingAgain):
    def setUp(self):
        super().setUp()
        self.space["app"].state.db_pool = self.database = Database()
        for content, changed in ((b"Due 1 May", imports.FIRST), (b"Due 9 May", imports.SECOND)):
            self.course.files["plan.pdf"] = (content, changed)
            self.check_no_errors(self.sync())
        self.database.run("UPDATE documents SET executive_summary = 'About ' || extracted_text", [])

    async def add_to_search(self, document_id, workspace_id, text):
        self.database.run("INSERT INTO document_chunks (document_id, content) VALUES ($1, $2)", [document_id, text])

    def in_search(self):
        return [row["document_id"] for row in self.database.run("SELECT DISTINCT document_id FROM document_chunks", [])]

    def searches(self):
        """Both copies of the app's document search: one for chat and generate, one for live and research."""
        async def add_to_search(pool, *args):
            await self.add_to_search(*args)
        main = functions("main_live.py", "_retrieve_document_evidence", "_ensure_document_chunks",
                         app=self.space["app"], _replace_document_chunks=self.add_to_search)
        service = functions("services/documents_svc.py", "retrieve_document_evidence", "ensure_document_chunks",
                            replace_document_chunks=add_to_search)
        return {
            "chat and generate": lambda *args: asyncio.run(main["_retrieve_document_evidence"](*args)),
            "live and research": lambda *args: asyncio.run(service["retrieve_document_evidence"](self.database, *args)),
        }

    def check_searches(self, question):
        for name, search in self.searches().items():
            with self.subTest(search=name):
                self.assertEqual([found["document_id"] for found in search(7, [CURRENT, EARLIER], question)], [CURRENT])
                self.assertEqual(search(7, [EARLIER], question), [])

    def test_start_up_adds_the_mark_to_the_documents_table(self):
        statements = []

        class NewDatabase(imports.Database):
            async def execute(self, query, *args):
                statements.append(query)

            async def fetch(self, *args):
                return []

            async def fetchval(self, *args):
                return None

            fetchrow = fetchval

            @asynccontextmanager
            async def transaction(self):
                yield

        async def create_pool(*args, **kwargs):
            return NewDatabase()

        asyncpg = types.SimpleNamespace(create_pool=create_pool, Pool=object)
        asyncio.run(functions("db_schema.py", "init_db", "_fill_in_built_from", "_fill_in_live_answers",
                              asyncpg=asyncpg)["init_db"]("unused"))
        mark = "ADD COLUMN IF NOT EXISTS is_earlier_version BOOLEAN NOT NULL DEFAULT FALSE"
        self.assertIn("ALTER TABLE documents " + mark, statements)

    def test_search_by_meaning_finds_only_the_current_version(self):
        self.database.run("UPDATE document_chunks SET embedding = 'numbers'", [])
        self.check_searches("When is it due?")

    def test_search_by_words_finds_only_the_current_version(self):
        self.check_searches("Due")

    def test_the_answer_when_nothing_matches_uses_only_the_current_version(self):
        self.check_searches("something else")

    def test_asking_does_not_put_an_earlier_version_back_in_search(self):
        for name, search in self.searches().items():
            with self.subTest(search=name):
                self.database.run("DELETE FROM document_chunks", [])
                search(7, [CURRENT, EARLIER], "Due")
                self.assertEqual(self.in_search(), [CURRENT])

    def test_ticked_documents_reach_the_ai_only_in_their_current_version(self):
        ids, app, seen = [CURRENT, EARLIER], self.space["app"], {}

        async def questions(*args, document_manifest):
            seen["research questions"] = json.dumps(document_manifest)
            raise InterruptedError  # the rest of the request does not read documents

        main = functions("main_live.py", "_build_generation_context", "_build_chat_system_prompt",
                         "_build_generate_question_context", app=app, _get_template_config=lambda name: {"label": name})
        session = {"todo": {"task": "Plan"}, "artifact_template": "report", "selected_document_ids": ids,
                   "selected_meeting_ids": []}
        chat = functions("services/chat_svc.py", "build_chat_system_prompt")
        research = functions("routers/research.py", "refine_research_question",
                             _research_svc=types.SimpleNamespace(generate_research_refinement_questions=questions))
        request = types.SimpleNamespace(app=app)
        body = types.SimpleNamespace(topic="Dates", mode=None, research_type=None, document_ids=ids, meeting_ids=[])
        seen["generated files"] = asyncio.run(main["_build_generation_context"](7, [], include_document_ids=ids))
        seen["chat"] = asyncio.run(main["_build_chat_system_prompt"]([], include_document_ids=ids))
        seen["live"] = asyncio.run(chat["build_chat_system_prompt"](self.database, [], include_document_ids=ids))
        seen["task questions"] = asyncio.run(main["_build_generate_question_context"](7, session))
        with self.assertRaises(InterruptedError):
            asyncio.run(research["refine_research_question"](request, 7, body))
        for place, text in seen.items():
            with self.subTest(place=place):
                self.assertIn("Due 9 May", str(text))
                self.assertNotIn("Due 1 May", str(text))

    def test_the_catch_up_after_a_restart_leaves_earlier_versions_alone(self):
        worked_on = []

        async def note(document_id, *args):
            worked_on.append(document_id)

        async def restart():
            await catch_up["_backfill_document_processing"](asyncio.create_task(stand_ins.nothing()))

        catch_up = self.app(None, "_backfill_document_processing", "_finish_documents_with_text", "_read_stored_documents")
        catch_up["app"].state = self.space["app"].state
        catch_up.update(_replace_document_chunks=note, _analyze_document_and_store=note, _extract_and_store=note,
                        one_process_at_a_time=lambda *args: self.storage.open())  # there is only one process here
        for missing, change in (("search entries", "DELETE FROM document_chunks"),
                                ("summary", "UPDATE documents SET executive_summary = NULL"),
                                ("text", "UPDATE documents SET extracted_text = NULL")):
            with self.subTest(missing=missing):
                worked_on.clear()
                self.database.run("BEGIN", [])
                self.database.run(change, [])
                asyncio.run(restart())
                self.database.run("ROLLBACK", [])
                self.assertEqual(worked_on, [CURRENT])

    def test_earlier_versions_are_listed_but_cannot_be_ticked_for_the_ai(self):
        space = functions("main_live.py", "list_documents", "_serialize_document_row", app=self.space["app"], json=json,
                          datetime=datetime, asyncpg=types.SimpleNamespace(Record=dict),
                          _supports_document_text_extraction=lambda *args: True)
        listed = asyncio.run(space["list_documents"](self.REQUEST, 7))
        names = ["plan.pdf", "plan (earlier version from 2026-11-02).pdf"]
        self.assertEqual(sorted(document["filename"] for document in listed), sorted(names))

        html = (stand_ins.ROOT / "static" / "index.html").read_text(encoding="utf-8")
        starts = [html.index(f"async function {name}(")
                  for name in ("loadDocContext", "loadLiveQAContext", "loadGenerateSupportData")]
        script = "".join(html[at:html.index("\n}\n", at) + 3] for at in starts)
        script += f"""var documents = {json.dumps(listed)};
        Promise.all([loadDocContext('section', 'chat'), loadLiveQAContext(), loadGenerateSupportData()]).then(() => {{
          var generate = generateSupportData.documents.map(d => d.filename).join();
          var chat = elements.chat.innerHTML, live = elements.liveQADocList.innerHTML;
          console.log(JSON.stringify({{chat, live, generate}}));
        }});"""
        done = subprocess.run(["node", "-e", PAGE + script], capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)
        for picker, shown in json.loads(done.stdout).items():
            with self.subTest(picker=picker):
                self.assertIn(names[0], shown)
                self.assertNotIn("earlier version", shown)


def load_tests(loader, tests, pattern):
    """Only this file's own tests; the shared ones run from their own files."""
    names = [name for name in vars(EarlierVersions) if name.startswith("test_")]
    return unittest.TestSuite(EarlierVersions(name) for name in names)


if __name__ == "__main__":
    unittest.main()
