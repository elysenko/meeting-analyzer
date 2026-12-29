"""Who may reach which item.

check_items runs before every route. It finds the item numbers a request carries by their names (meeting_id,
selected_document_ids, ...) and answers 404 when one of them belongs to somebody else. A new route is covered as long
as it uses such names; the route itself still answers for items that no longer exist.
"""
import re
from contextvars import ContextVar

from fastapi import HTTPException, Request
from fastapi.requests import HTTPConnection
from pydantic import TypeAdapter, ValidationError

from config import ADMIN_USER_IDS
from services.todos_svc import meeting_todos_payload, parse_workspace_todo_id

# In every rule, item is the row asked for and $1 is the person asking.
_WORKSPACE = ("({w}.user_id = $1 OR EXISTS (SELECT 1 FROM workspace_shares s"
              " WHERE s.workspace_id = {w}.id AND s.user_id = $1))")
_IN_WORKSPACE = f"EXISTS (SELECT 1 FROM workspaces w WHERE w.id = item.workspace_id AND {_WORKSPACE.format(w='w')})"
_OWN = "item.user_id = $1"
_SHARED = ("EXISTS (SELECT 1 FROM content_shares c WHERE c.content_type = '{kind}' AND c.content_id = item.id"
           " AND c.shared_with_user_id = $1)")

# kind: (table, who may reach it)
RULES = {
    "workspace": ("workspaces", _WORKSPACE.format(w="item")),
    "folder": ("workspace_folders", _OWN),
    "meeting": ("meetings", f"{_OWN} OR {_IN_WORKSPACE}"),
    "document": ("documents", f"{_OWN} OR {_IN_WORKSPACE}"),
    "research": ("research_sessions", _IN_WORKSPACE),
    "job": ("upload_jobs", f"{_OWN} OR {_IN_WORKSPACE}"),
    "chat_session": ("workspace_chat_sessions", _IN_WORKSPACE),
    "live_qa_session": ("live_qa_sessions", _IN_WORKSPACE),
}
SHAREABLE = ("document", "meeting", "research")  # one by one, for reading only

# Work a route starts, and an answer it streams, still know who asked. Nobody known: nothing may be read.
_asking: ContextVar[str | None] = ContextVar("person_asking", default=None)


def person_asking() -> str | None:
    """Who the work running now is for, to note down who typed something."""
    return _asking.get()


_NAMED = re.compile(r"(?:^|_)(workspace|folder|meeting|document|doc|research|job|chat_session|todo)_ids?$")
_FORMS = ("multipart/form-data", "application/x-www-form-urlencoded")
_whole_number = TypeAdapter(int)
_LARGEST_NUMBER = 2**31 - 1  # what an id column holds


def kind_of(name: str) -> str | None:
    """The kind of item a field with this name points at, or None."""
    if name == "include_transcripts":
        return "meeting"
    found = _NAMED.search(name)
    return found and {"doc": "document"}.get(found[1], found[1])


def _numbers(value) -> set[int]:
    """The numbers in a field, read the way the routes read them. A route refuses what is not a number."""
    numbers = set()
    for item in value if isinstance(value, list) else [value]:
        try:
            numbers.add(_whole_number.validate_python(item))
        except ValidationError:
            continue
    return numbers


def _rule(kind: str, change: bool = False) -> str:
    _, rule = RULES[kind]
    if kind in SHAREABLE and not change:
        rule = f"{rule} OR {_SHARED.format(kind=kind)}"
    return rule


async def readable(pool, kind: str, numbers) -> set[int]:
    """Those of these numbers that point at an item the person asking may read."""
    person, numbers = _asking.get(), {int(number) for number in numbers if number}
    if person is None or not numbers:
        return set()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            f"SELECT item.id FROM {RULES[kind][0]} item WHERE item.id = ANY($2::bigint[]) AND ({_rule(kind)})",
            person, list(numbers),
        )
    return {row["id"] for row in rows}


async def meetings_of_todos(conn, todo_ids) -> dict[str, set[int]]:
    """The meetings each of these to-dos is a sentence out of. Empty only for one that is there and was typed by hand.

    Number 0 is a meeting nobody may read. It stands for what cannot be worked out, so that this never counts as typed.
    """
    places: dict[str, tuple[str, int, int | None]] = {}
    found: dict[str, set[int]] = {}
    for todo_id in set(todo_ids):
        try:
            source, number, place = parse_workspace_todo_id(todo_id)
        except ValueError:
            number = 0
        if 0 < number <= _LARGEST_NUMBER:
            places[todo_id] = (source, number, place)
        else:
            found[todo_id] = {0}
    asked: dict[str, set[int]] = {"manual": set(), "meeting": set()}
    for source, number, _ in places.values():
        asked[source].add(number)
    typed = {row["id"]: row for row in await conn.fetch(
        "SELECT id, source_type, source_meeting_id FROM workspace_todos WHERE id = ANY($1::int[])",
        list(asked["manual"]),
    )} if asked["manual"] else {}
    listed = {row["id"]: len(meeting_todos_payload(dict(row))) for row in await conn.fetch(
        "SELECT id, date, action_items, todos FROM meetings WHERE id = ANY($1::int[])",
        list(asked["meeting"]),
    )} if asked["meeting"] else {}
    for todo_id, (source, number, place) in places.items():
        if source == "meeting":
            found[todo_id] = {number} if 0 <= place < listed.get(number, 0) else {number, 0}
            continue
        row = typed.get(number)
        if row and row["source_meeting_id"]:
            found[todo_id] = {row["source_meeting_id"]}
        else:
            found[todo_id] = set() if row and row["source_type"] == "manual" else {0}
    return found


async def _must_reach(pool, user_id: str | None, kind: str, numbers: set[int], change: bool = False) -> None:
    table, rule = RULES[kind][0], _rule(kind, change)
    places = ", ".join(f"${place}" for place in range(2, len(numbers) + 2))
    async with pool.acquire() as conn:
        # A number not given out yet could be stored now and point at somebody's item later.
        newest = await conn.fetchval(f"SELECT last_value FROM {table}_id_seq")
        refused = min(numbers) < 1 or max(numbers) > newest or await conn.fetchval(
            f"SELECT 1 FROM {table} item WHERE item.id IN ({places}) AND ({rule}) IS NOT TRUE LIMIT 1",
            user_id, *numbers,
        )
    if refused:
        raise HTTPException(status_code=404, detail=f"{kind.replace('_', ' ').capitalize()} not found")


async def check_sent(connection: HTTPConnection, sent) -> None:
    """Refuse a message whose numbers point at somebody else's items."""
    if not isinstance(sent, dict):
        return
    fields = [(kind_of(name), value) for name, value in sent.items()]
    if sent.get("content_type") in SHAREABLE:
        fields.append((sent["content_type"], sent.get("content_id")))
    fields.append(("live_qa_session", sent.get("session_id")))
    await _check(connection, fields)


async def _check(connection: HTTPConnection, fields, change: bool = False) -> None:
    for kind, value in fields:
        if kind == "todo":
            named = [item for item in (value if isinstance(value, list) else [value]) if isinstance(item, str)]
            if not named:
                continue
            async with connection.app.state.db_pool.acquire() as conn:
                meetings = await meetings_of_todos(conn, named)
            # Without a known meeting there is nobody to refuse for here: the route answers for such a to-do.
            kind, numbers = "meeting", set().union(*meetings.values()) - {0}
        else:
            numbers = _numbers(value) if kind else None
        if numbers:
            await _must_reach(connection.app.state.db_pool, connection.state.user_id, kind, numbers, change)


async def check_items(connection: HTTPConnection) -> None:
    """Runs before every route: the numbers in the address, after the question mark and in the message."""
    _asking.set(getattr(connection.state, "user_id", None))
    change = connection.scope.get("method", "GET") not in ("GET", "HEAD")
    await _check(connection, [(kind_of(name), value) for name, value in connection.path_params.items()], change)
    await _check(connection, [(kind_of(name), value) for name, value in connection.query_params.multi_items()])
    if isinstance(connection, Request) and not connection.headers.get("content-type", "").lower().startswith(_FORMS):
        try:
            sent = await connection.json()
        except ValueError:  # nothing sent, or not JSON
            return
        await check_sent(connection, sent)


def administrator_only(request: Request) -> None:
    """For what the whole app shares. ADMIN_USER_IDS names the administrators; without it, nobody is one."""
    if request.state.user_id not in ADMIN_USER_IDS:
        raise HTTPException(status_code=403, detail="Only an administrator can do this.")
