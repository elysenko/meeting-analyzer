"""Name the settings that are missing, for features that cannot work without them."""

import logging

from fastapi import HTTPException

logger = logging.getLogger("meeting-analyzer")


def missing_message(**settings) -> str:
    """Return "Missing setting: A, B" for blank values, or "" when all are set."""
    missing = [name for name, value in settings.items() if not (value or "").strip()]
    return f"Missing setting: {', '.join(missing)}" if missing else ""


def require_settings(user_message, **settings) -> None:
    """Refuse with a 503 showing user_message; setting names go to the log only."""
    message = missing_message(**settings)
    if message:
        logger.warning("%s %s", user_message, message)
        raise HTTPException(status_code=503, detail=user_message)
