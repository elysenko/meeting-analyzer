"""Find a person who uses this app, for sharing."""
from typing import Any


async def find_person_by_email(conn: Any, email: str | None) -> Any | None:
    """Return the id, email and name of the person who signs in with exactly this address, or None.

    Sharing used to add a person from whatever the caller typed. Such a row carries one time in both columns, while
    signing in and then opening the page always moves last_login_at past created_at.
    """
    address = (email or "").strip().lower()
    if "@" not in address:
        return None
    return await conn.fetchrow(
        "SELECT id, email, name FROM users WHERE LOWER(email) = $1 AND last_login_at > created_at "
        "ORDER BY last_login_at DESC LIMIT 1",
        address,
    )
