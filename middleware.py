"""
ASGI middleware and request-signing utilities.

Extracted from main_live.py (Phase 2). Imported back by main_live.py.
No imports from the rest of the app besides config.
"""

import hashlib
import hmac
import json
from urllib.parse import parse_qs

from config import SESSION_SECRET_KEY


# ---------------------------------------------------------------------------
# Path-prefix stripping middleware
# ---------------------------------------------------------------------------

class _StripPrefixMiddleware:
    """Strip APP_PATH_PREFIX from request paths when the reverse proxy hasn't done it.

    Nginx rewrites /meeting-analyzer/foo → /foo before forwarding, so the pod
    normally sees only the stripped path. When the app is accessed directly
    (e.g. via a Tailscale port that tunnels straight to the pod), the full
    prefixed path arrives and this middleware strips it so routing works the
    same either way.
    """

    def __init__(self, asgi_app, prefix: str):
        self.app = asgi_app
        self.prefix = prefix.rstrip("/").encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket") and self.prefix:
            raw = scope.get("raw_path", b"")
            if raw == self.prefix or raw.startswith(self.prefix + b"/"):
                stripped = raw[len(self.prefix):] or b"/"
                scope = dict(scope)
                scope["raw_path"] = stripped
                scope["path"] = stripped.decode("latin-1")
        await self.app(scope, receive, send)


# ---------------------------------------------------------------------------
# User-ID signing (prevents X-User-Id header forgery)
# ---------------------------------------------------------------------------

def _sign_user_id(user_id: str) -> str:
    """Sign a user_id with the session secret to prevent header forgery."""
    secret = SESSION_SECRET_KEY or ""
    return hashlib.sha256(f"{user_id}:{secret}".encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Sign-in
# ---------------------------------------------------------------------------

# Open to everyone. The page itself ("/") sends a signed-out person to the sign-in page.
AUTH_EXEMPT_PREFIXES = ("/health", "/auth/", "/docs", "/openapi.json")


def _verified_user_id(user_id: str, signature: str) -> str | None:
    """The user id if the app signed it, else None."""
    if not (SESSION_SECRET_KEY and user_id):
        return None
    genuine = hmac.compare_digest(signature.encode(), _sign_user_id(user_id).encode())
    return user_id if genuine else None


def _who_is_asking(scope) -> str | None:
    """The signed-in user's id, or None.

    The page signs its own requests. Links, pictures and PDF frames cannot, so plain reading also
    accepts the session cookie. Anything that changes data needs the signature.
    """
    if scope["type"] == "websocket":
        query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
        return _verified_user_id(query.get("_uid", [""])[0], query.get("_usig", [""])[0])
    headers = {name.decode("latin-1").lower(): value.decode("latin-1") for name, value in scope["headers"]}
    user_id = _verified_user_id(headers.get("x-user-id", ""), headers.get("x-user-sig", ""))
    if not user_id and scope["method"] in ("GET", "HEAD"):
        user = scope.get("session", {}).get("user") or {}
        user_id = user.get("sub") or user.get("id")
    return user_id or None


class SignInRequired:
    """Turn away everyone who is not signed in; routes read the user from request.state.user_id."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        user_id = _who_is_asking(scope)
        path = scope["path"]
        if user_id or path == "/" or path.startswith(AUTH_EXEMPT_PREFIXES):
            scope["state"] = {**scope.get("state", {}), "user_id": user_id}
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008, "reason": "Please sign in."})
        else:
            body = json.dumps({"detail": "Please sign in again."}).encode()
            await send({
                "type": "http.response.start",
                "status": 401,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
            })
            await send({"type": "http.response.body", "body": body})
