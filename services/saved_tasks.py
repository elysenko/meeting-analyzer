"""What a saved Generate task may use, show and send for the person asking now.

A task keeps numbers of meetings, documents and research, and notes the AI made from them. Nobody checks those again
when the task is opened later, so everything that reads a saved task goes through leave_out here. Nothing saved is
changed by it: what is left out comes back when the person may read it again.

built_from, on a run, a research item and an assistant line, says what the AI-made text came from: kind -> numbers.
"""
import json
from datetime import datetime, timezone
from typing import Any

from access import RULES, readable

PICKS = {
    "selected_meeting_ids": "meeting",
    "selected_document_ids": "document",
    "selected_research_ids": "research",
    "related_research_ids": "research",
}
# Older research without a record. What it was made from is known only when none of these traces of a source is there.
# The first version in this repository, of 23 April 2026, already saved them; of older reports nobody knows.
_RESEARCH_RECORDS = """
    SELECT id, COALESCE(built_from, CASE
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


class Reach:
    """What the person asking may read, of the numbers looked up. research: number -> its record, None when not known."""

    def __init__(self, may: dict[str, set[int]], exist: dict[str, set[int]],
                 research: dict[int, dict[str, list[int]] | None]):
        self.may, self.exist, self.research = may, exist, research

    def covers(self, record: dict[str, list[int]] | None) -> bool:
        return record is not None and all(set(ids) <= self.may.get(kind, set()) for kind, ids in record.items())

    def allows(self, kind: str, number: int) -> bool:
        return number in self.may[kind]

    def origin(self, number: int) -> dict[str, list[int]]:
        """What this research was made from. When that is not known its own number stands for it, and closes the rest."""
        record = self.research.get(number, {})
        return {"research": [number]} if record is None else record

    def record(self, meetings, documents, research) -> dict[str, list[int]]:
        """What an answer made from these picks came from. A pick already deleted adds nothing to an answer."""
        return union(
            {"meeting": self.exist["meeting"].intersection(meetings),
             "document": self.exist["document"].intersection(documents)},
            *(self.origin(number) for number in research),
        )


async def _research_records(pool, numbers: set[int]) -> dict[int, dict[str, list[int]] | None]:
    """The records of these research items and of all research named in them, as far as they still exist."""
    records: dict[int, dict[str, list[int]] | None] = {}
    asked: set[int] = set()
    while numbers:
        async with pool.acquire() as conn:
            rows = await conn.fetch(_RESEARCH_RECORDS, list(numbers))
        found = {row["id"]: record_of(row["built_from"]) for row in rows}
        records.update(found)
        asked |= numbers
        numbers = set(union(*found.values()).get("research", ())) - asked
    return records


async def reach_of(pool, tasks: list[dict[str, Any]], records=(), research_ids=()) -> Reach:
    """Look up everything these tasks and records point at, once per kind."""
    wanted: dict[str, set[int]] = {"meeting": set(), "document": set(), "research": set(research_ids)}
    for task in tasks:
        for field, kind in PICKS.items():
            wanted[kind].update(task.get(field) or [])
        if task.get("linked_research_id"):
            wanted["research"].add(task["linked_research_id"])
    made_from = [*records, *(record_of(task.get("built_from")) for task in tasks)]
    research = await _research_records(pool, wanted["research"].union(union(*made_from).get("research", ())))
    for kind, ids in union(*made_from, *research.values()).items():
        wanted.setdefault(kind, set()).update(ids)
    may = {kind: await readable(pool, kind, ids) for kind, ids in wanted.items() if kind in RULES}
    exist = {**may, "research": set(research)}
    for kind in ("meeting", "document"):
        closed = wanted[kind] - may[kind]
        if closed:
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    f"SELECT id FROM {RULES[kind][0]} WHERE id = ANY($1::bigint[])", list(closed))
            exist[kind] = may[kind] | {row["id"] for row in rows}
    reach = Reach(may, exist, research)
    # Closing one research item can close another that was made from it.
    while closed := {number for number in may["research"] if not reach.covers(research.get(number))}:
        may["research"] -= closed
    return reach


async def allowed_research(pool, numbers) -> set[int]:
    """Those of these research items the person may read, together with all they were made from."""
    numbers = {int(number) for number in numbers if number}
    reach = await reach_of(pool, [], research_ids=numbers)
    return {number for number in numbers if reach.allows("research", number)}


def _sources(task: dict[str, Any], reach: Reach) -> dict[str, list[int]]:
    """What the picks still in this task stand for. Task-made research counts as what it was made from."""
    research = [*task["selected_research_ids"], *task["related_research_ids"], task.get("linked_research_id")]
    return union(
        {"meeting": task["selected_meeting_ids"], "document": task["selected_document_ids"]},
        *(reach.origin(number) for number in research if number),
    )


async def sources_of(pool, task: dict[str, Any]) -> dict[str, list[int]]:
    return _sources(task, await reach_of(pool, [task]))


def _empty(part: Any) -> Any:
    """The same shape with nothing in it, as the page expects each part."""
    return {key: type(value)() for key, value in part.items()} if isinstance(part, dict) else []


def leave_out(task: dict[str, Any], reach: Reach) -> dict[str, Any]:
    """Take out of a loaded task what the person asking may not read. Adds left_out and sources."""
    dropped: dict[str, set[int]] = {"meeting": set(), "document": set(), "research": set()}
    for field, kind in PICKS.items():
        closed = {number for number in task[field] if not reach.allows(kind, number)}
        task[field] = [number for number in task[field] if number not in closed]
        dropped[kind] |= closed & reach.exist[kind]
    linked = task.get("linked_research_id")
    if linked and not reach.allows("research", linked):
        dropped["research"] |= {linked} & reach.exist["research"]
        task["linked_research_id"] = None
        if "grounding_research_id" in task:
            task["grounding_research_id"] = None
    left_out: dict[str, Any] = {kind: len(numbers) for kind, numbers in dropped.items() if numbers}
    record = record_of(task.pop("built_from", None))
    if reach.covers(record):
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
    shown = []
    for line in lines:
        if line.get("role") != "user":
            made_from = [record_of(line.get("built_from"))] if "built_from" in line else runs
            if not all(reach.covers(record) for record in made_from):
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


def picks_to_save(field: str, shown: dict[str, Any], saved: dict[str, Any], sent: list[int] | None) -> list[int]:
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


def for_page(session: dict[str, Any]) -> dict[str, Any]:
    """A task as the page gets it: the numbers it was made from stay here."""
    return {key: value for key, value in session.items() if key != "sources"}
