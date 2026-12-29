"""What a saved Generate task may use, show and send for the person asking now.

A task keeps numbers of meetings, documents and research, and notes the AI made from them. Nobody checks those again
when the task is opened later, so everything that reads a saved task goes through leave_out here. Nothing saved is
changed by it: what is left out comes back when the person may read it again.

built_from, on a run, a research item and an assistant line, says what the AI-made text came from: kind -> numbers.
A to-do has its id there, next to the meetings it came from at that time: a deleted one leaves no trace in those.

made_by, on a run and a research item, is who started it. That person still sees it when nobody can tell any more where
its to-do is from, because the meetings in built_from are still checked. Only showing goes by it, never use as a source.
"""
import json
from datetime import datetime, timezone
from typing import Any

from access import RULES, meetings_of_todos, person_asking, readable

PICKS = {
    "selected_meeting_ids": "meeting",
    "selected_document_ids": "document",
    "selected_research_ids": "research",
    "related_research_ids": "research",
    "selected_todo_ids": "todo",
}
HIDDEN_TASK_TITLE = "Task, hidden because its to-do is no longer available"
CLOSED_TASK = "This task can't be opened, because its to-do is no longer available."
EVERYONE_MAY_READ = ("This task uses something only you can still see, because a to-do is no longer available. "
                     "Everyone in this workspace will be able to read the document. Make it?")
CLOSED_SOURCE = ("This document can't be made, because this task used something you can't open any more. "
                 "Everyone in the workspace would be able to read it.")
NEVER_ON_A_PAGE = ("sources", "made_by", "only_maker_sees", "closed_source")
# Older research without a record. What it was made from is known only when none of these traces of a source is there.
# The first version in this repository, of 23 April 2026, already saved them; of older reports nobody knows.
_RESEARCH_RECORDS = """
    SELECT id, linked_todo_id, made_by, COALESCE(built_from, CASE
        WHEN status = 'completed' AND linked_todo_id IS NULL AND created_at >= '2026-04-23T00:00:00Z'
             AND source_document_refs = '[]'::jsonb AND source_research_ids = '[]'::jsonb
             AND (refinement IS NULL OR refinement IN ('{}'::jsonb, 'null'::jsonb))
        THEN jsonb_build_object('research', jsonb_build_array(id)) END) AS built_from
    FROM research_sessions WHERE id = ANY($1::bigint[])
"""
AI_PARTS = ("grounding_pack", "template_draft", "question_plan", "answer_evidence", "answer_meta", "question_research")


def record_of(value: Any) -> dict[str, list[int]] | None:
    """A saved built_from, or None when it is not known."""
    if isinstance(value, str):
        value = json.loads(value)
    return value if isinstance(value, dict) else None


def union(*records: dict[str, list[int]] | None) -> dict[str, list[int]]:
    numbers: dict[str, set[int]] = {}
    for record in records:
        for kind, ids in (record or {}).items():
            numbers.setdefault(kind, set()).update(ids)
    return {kind: sorted(ids) for kind, ids in numbers.items() if ids}


def with_todos(record: dict[str, list] | None, todo_ids) -> dict[str, list] | None:
    """Count the to-dos in for a record from before to-dos were noted down. Not known stays not known."""
    if record is None or "todo" in record:
        return record
    return union(record, {"todo": todo_ids})


def todos_in(task: dict[str, Any]) -> list[str]:
    return [todo_id for todo_id in (task.get("todo_id"), *(task.get("selected_todo_ids") or [])) if todo_id]


def _made_by_person_asking(made_by: str | None) -> bool:
    return bool(made_by) and made_by == person_asking()


def _within(record: dict[str, list[int]] | None, may: dict[str, set[int]]) -> bool:
    return record is not None and all(set(ids) <= may.get(kind, set()) for kind, ids in record.items())


class Reach:
    """What the person asking may read, of the numbers looked up. research: number -> its record, None when not known.

    maker_may is only for showing people their own work: there a to-do nobody can place is no reason to hide it.
    """

    def __init__(self, may: dict[str, set[int]], maker_may: dict[str, set[int]], exist: dict[str, set[int]],
                 research: dict[int, dict[str, list[int]] | None], makers: dict[int, str | None],
                 todos: dict[str, set[int]]):
        self.may, self.maker_may, self.exist = may, maker_may, exist
        self.research, self.makers, self.todos = research, makers, todos

    def covers(self, record: dict[str, list[int]] | None) -> bool:
        return _within(record, self.may)

    def covers_for_maker(self, record: dict[str, list[int]] | None) -> bool:
        return _within(record, self.maker_may)

    def shows(self, number: int) -> bool:
        """Whether a page may show this research. Being shown it does not make it a source."""
        return self.allows("research", number) or (
            _made_by_person_asking(self.makers.get(number)) and number in self.maker_may["research"])

    def with_meetings(self, record: dict[str, list]) -> dict[str, list]:
        """Add the known meetings of the to-dos in a record: once a to-do is gone, nobody can look them up."""
        return union(record, *({"meeting": self.todos[todo_id] - {0}} for todo_id in record.get("todo", ())))

    def allows(self, kind: str, number: int | str) -> bool:
        return number in self.may[kind]

    def origin(self, number: int) -> dict[str, list[int]]:
        """What this research was made from. When that is not known its own number stands for it, and closes the rest."""
        record = self.research.get(number, {})
        return {"research": [number]} if record is None else self.with_meetings(record)

    def record(self, meetings, documents, research) -> dict[str, list[int]]:
        """What an answer made from these picks came from. A pick already deleted adds nothing to an answer."""
        return union(
            {"meeting": self.exist["meeting"].intersection(meetings),
             "document": self.exist["document"].intersection(documents)},
            *(self.origin(number) for number in research),
        )


async def _research_records(
    pool, numbers: set[int],
) -> tuple[dict[int, dict[str, list[int]] | None], dict[int, str | None]]:
    """The records and the makers of these research items and of all research named in them, as far as they exist."""
    records: dict[int, dict[str, list[int]] | None] = {}
    makers: dict[int, str | None] = {}
    asked: set[int] = set()
    while numbers:
        async with pool.acquire() as conn:
            rows = await conn.fetch(_RESEARCH_RECORDS, list(numbers))
        found = {row["id"]: with_todos(record_of(row["built_from"]), [row["linked_todo_id"]] if row["linked_todo_id"] else [])
                 for row in rows}
        records.update(found)
        makers.update({row["id"]: row["made_by"] for row in rows})
        asked |= numbers
        numbers = set(union(*found.values()).get("research", ())) - asked
    return records, makers


async def reach_of(pool, tasks: list[dict[str, Any]], records=(), research_ids=()) -> Reach:
    """Look up everything these tasks and records point at, once per kind."""
    wanted: dict[str, set[int]] = {"meeting": set(), "document": set(), "research": set(research_ids),
                                   "todo": set()}
    for task in tasks:
        for field, kind in PICKS.items():
            wanted[kind].update(task.get(field) or [])
        wanted["todo"].update(todos_in(task))
        if task.get("linked_research_id"):
            wanted["research"].add(task["linked_research_id"])
    made_from = [*records, *(record_of(task.get("built_from")) for task in tasks)]
    research, makers = await _research_records(pool, wanted["research"].union(union(*made_from).get("research", ())))
    for kind, ids in union(*made_from, *research.values()).items():
        wanted.setdefault(kind, set()).update(ids)
    todos: dict[str, set[int]] = {}
    if wanted["todo"]:
        async with pool.acquire() as conn:
            todos = await meetings_of_todos(conn, wanted["todo"])
        wanted["meeting"].update(*todos.values())
    may = {kind: await readable(pool, kind, ids) for kind, ids in wanted.items() if kind in RULES}
    may["todo"] = {todo_id for todo_id, meetings in todos.items() if meetings <= may["meeting"]}
    maker_may = {**may, "research": set(may["research"]),
                 "todo": {todo_id for todo_id, meetings in todos.items() if meetings - {0} <= may["meeting"]}}
    exist = {**may, "research": set(research), "todo": {todo_id for todo_id, meetings in todos.items() if 0 not in meetings}}
    for kind in ("meeting", "document"):
        closed = wanted[kind] - may[kind]
        if closed:
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    f"SELECT id FROM {RULES[kind][0]} WHERE id = ANY($1::bigint[])", list(closed))
            exist[kind] = may[kind] | {row["id"] for row in rows}
    # Closing one research item can close another that was made from it.
    for view in (may, maker_may):
        while closed := {number for number in view["research"] if not _within(research.get(number), view)}:
            view["research"] -= closed
    return Reach(may, maker_may, exist, research, makers, todos)


async def allowed_research(pool, numbers) -> set[int]:
    """Those of these research items the person may read, together with all they were made from."""
    numbers = {int(number) for number in numbers if number}
    reach = await reach_of(pool, [], research_ids=numbers)
    return {number for number in numbers if reach.allows("research", number)}


def _sources(task: dict[str, Any], reach: Reach) -> dict[str, list[int]]:
    """What the picks still in this task stand for. Task-made research counts as what it was made from."""
    research = [*task["selected_research_ids"], *task["related_research_ids"], task.get("linked_research_id")]
    return union(
        reach.with_meetings({"meeting": task["selected_meeting_ids"], "document": task["selected_document_ids"],
                             "todo": todos_in(task)}),
        *(reach.origin(number) for number in research if number),
    )


async def sources_of(pool, task: dict[str, Any]) -> dict[str, list[int]]:
    return _sources(task, await reach_of(pool, [task]))


def _empty(part: Any) -> Any:
    """The same shape with nothing in it, as the page expects each part."""
    return {key: type(value)() for key, value in part.items()} if isinstance(part, dict) else []


def leave_out(task: dict[str, Any], reach: Reach) -> dict[str, Any]:
    """Take out of a loaded task what the person asking may not read.

    Adds left_out and sources. A document is open to the whole workspace, so for making one it also adds
    only_maker_sees, and closed_source: the task used something its maker can't open any more.
    """
    record = with_todos(record_of(task.pop("built_from", None)), todos_in(task))
    own = _made_by_person_asking(task.get("made_by")) and reach.covers_for_maker(record)

    def stays(kind: str, number: int | str) -> bool:
        return reach.allows(kind, number) or own and (
            kind == "todo" and number in record.get("todo", ()) or kind == "research" and reach.shows(number))

    if not own and not reach.allows("todo", task["todo_id"]):
        task["title"] = task["todo_task"] = HIDDEN_TASK_TITLE
    taken_out = False
    dropped: dict[str, set] = {"meeting": set(), "document": set(), "research": set(), "todo": set()}
    for field, kind in PICKS.items():
        closed = {number for number in task[field] if not stays(kind, number)}
        task[field] = [number for number in task[field] if number not in closed]
        dropped[kind] |= closed & reach.exist[kind]
        taken_out = taken_out or bool(closed)
    linked = task.get("linked_research_id")
    if linked and not stays("research", linked):
        dropped["research"] |= {linked} & reach.exist["research"]
        taken_out = True
        task["linked_research_id"] = None
        if "grounding_research_id" in task:
            task["grounding_research_id"] = None
    left_out: dict[str, Any] = {kind: len(numbers) for kind, numbers in dropped.items() if numbers}
    if own or reach.covers(record):
        task["sources"] = union(_sources(task, reach), record)
    else:
        left_out["notes"] = True
        task["sources"] = _sources(task, reach)
        typed = {key: meta for key, meta in task["answer_meta"].items() if meta.get("source") == "manual"}
        task["answer_meta"] = typed
        task["answers"] = {key: value for key, value in task["answers"].items() if key in typed}
        task["question_plan"] = []
        task["answer_evidence"] = {}
        for part in ("grounding_pack", "template_draft"):
            task[part] = _empty(task[part])
        task["question_research"] = _own_words(task["question_research"])
    task["left_out"] = left_out
    task["only_maker_sees"] = own and not reach.covers(record)
    task["closed_source"] = own and (
        taken_out or not all(reach.shows(number) for number in record.get("research", ())))
    return task


def _own_words(question_research: dict[str, Any]) -> dict[str, Any]:
    kept = {}
    for key, entry in question_research.items():
        entry = entry if isinstance(entry, dict) else {}
        own = {"guidance": entry["guidance"]} if entry.get("guidance") else {}
        messages = [line for line in entry.get("messages") or [] if isinstance(line, dict) and line.get("role") == "user"]
        if messages:
            own["messages"] = messages
        if own:
            kept[key] = own
    return kept


def chat_records(lines: list[dict[str, Any]]) -> list[dict[str, list[int]] | None]:
    return [record_of(line.get("built_from")) for line in lines]


def show_chat(task: dict[str, Any], lines: list[dict[str, Any]], reach: Reach, runs) -> None:
    """Put the outline chat in the task. A line without a record can come from any run of the task."""
    # leave_out marks the notes as left out when the run is not this person's own, or not all of it is open to them.
    own = _made_by_person_asking(task.get("made_by")) and not task["left_out"].get("notes")
    shown = []
    for line in lines:
        if line.get("role") != "user":
            made_from = [record_of(line.get("built_from"))] if "built_from" in line else runs
            if not (all(reach.covers(record) for record in made_from)
                    or own and all(reach.covers_for_maker(record) for record in made_from)):
                continue
            task["sources"] = union(task["sources"], *made_from)
        shown.append({key: value for key, value in line.items() if key != "built_from"})
    task["template_chat_history"] = shown


async def add_to_chat(pool, task_id: int, lines: list[dict[str, Any]]) -> None:
    """Add lines at the end: writing the whole list back would delete the lines this person does not see."""
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE generate_task_sessions SET template_chat_history = template_chat_history || $1::jsonb,"
            " updated_at = NOW() WHERE id = $2",
            json.dumps(lines),
            task_id,
        )


def picks_to_save(field: str, shown: dict[str, Any], saved: dict[str, Any], sent: list | None) -> list:
    """The picks in the message, and the saved ones this person was not shown and so could not mean to take out."""
    if sent is None:
        return saved[field]
    return [*sent, *(number for number in saved[field] if number not in shown[field] and number not in sent)]


def with_typed_answers(saved: dict[str, Any], sent: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Put typed answers among saved ones the person does not see. An outdated page may send hidden ones back."""
    answers, meta = dict(saved["answers"]), dict(saved["answer_meta"])
    for key, value in (sent or {}).items():
        key = str(key or "").strip()
        text = "" if value is None else str(value).strip()
        if not key or text == str(answers.get(key) or "").strip():
            continue
        if text:
            answers[key] = value
            meta[key] = {**meta.get(key, {}), "source": "manual", "updated_at": datetime.now(timezone.utc).isoformat()}
        elif meta.get(key, {}).get("source") == "manual":
            answers.pop(key)
            meta.pop(key)
    return answers, meta


def _without_names(lines: Any) -> list[Any]:
    return [{key: value for key, value in line.items() if key != "asked_by"} if isinstance(line, dict) else line
            for line in lines or []]


def without_who_typed(question_research: dict[str, Any]) -> dict[str, Any]:
    return {key: {**entry, "messages": _without_names(entry["messages"])}
            if isinstance(entry, dict) and "messages" in entry else entry
            for key, entry in question_research.items()}


def for_page(session: dict[str, Any]) -> dict[str, Any]:
    """A task as the page gets it: what only the server needs and who typed the chat lines stay here."""
    page = {key: value for key, value in session.items() if key not in NEVER_ON_A_PAGE}
    if "template_chat_history" in page:
        page["template_chat_history"] = _without_names(page["template_chat_history"])
    if "question_research" in page:
        page["question_research"] = without_who_typed(page["question_research"])
    return page
