"""Name the settings that are missing, for features that cannot work without them."""

from fastapi import HTTPException


def missing_message(**settings) -> str:
    """Return "Missing setting: A, B" for blank values, or "" when all are set."""
    missing = [name for name, value in settings.items() if not (value or "").strip()]
    return f"Missing setting: {', '.join(missing)}" if missing else ""


def require_settings(feature, **settings) -> None:
    """Refuse the request with a 503 naming any missing setting."""
    message = missing_message(**settings)
    if message:
        raise HTTPException(status_code=503, detail=f"{feature} is not available. {message}")
