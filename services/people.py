"""Find a person who uses this app, for sharing."""
from typing import Any


async def find_person_by_email(conn: Any, email: str | None) -> Any | None:
    """Return the id, email and name of the person who signs in with exactly this address, or None."""
    address = (email or "").strip().lower()
    if "@" not in address:
        return None
    return await conn.fetchrow(
        "SELECT id, email, name FROM users WHERE LOWER(email) = $1 ORDER BY last_login_at DESC NULLS LAST LIMIT 1",
        address,
    )
