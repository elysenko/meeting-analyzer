"""Turn storage server failures into one plain sentence; the real error goes to the log."""
import asyncio
import logging
from contextlib import asynccontextmanager

from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import HTTPException
from starlette.responses import JSONResponse, PlainTextResponse

logger = logging.getLogger("meeting-analyzer")

# Give up in seconds when storage never answers. Reads keep the normal limit so large files still arrive.
STORAGE_LIMITS = Config(connect_timeout=3, retries={"total_max_attempts": 3})
# The library limits only the wait for an answer after a whole file is sent. If storage falls silent before that, an
# upload would never end, so it gets this long plus time for its size.
UPLOAD_SECONDS = 180
UPLOAD_BYTES_PER_SECOND = 1024 * 1024


class StorageProblem(HTTPException):
    """A storage failure whose text is safe to show to people."""

    def __str__(self):
        return self.detail


def with_time_limit(put_object):
    """Return the client's put_object, ending with a StorageProblem when storage stops taking the file."""
    async def put(**file):
        seconds = UPLOAD_SECONDS + len(file["Body"]) / UPLOAD_BYTES_PER_SECOND
        try:
            return await asyncio.wait_for(put_object(**file), seconds)
        except asyncio.TimeoutError as exc:
            logger.warning("Storage did not take %s within %d seconds", file["Key"], seconds)
            raise StorageProblem(status_code=503, detail="Document storage is off for now.") from exc
    return put


@asynccontextmanager
async def plain_storage_errors(client_context):
    """Yield the storage client, replacing its errors with a StorageProblem."""
    try:
        async with client_context as client:
            client.put_object = with_time_limit(client.put_object)
            yield client
    except (BotoCoreError, ClientError) as exc:
        logger.warning("Storage request failed: %s", exc)
        code = exc.response.get("Error", {}).get("Code") if isinstance(exc, ClientError) else None
        if code in ("NoSuchKey", "NotFound", "404"):
            raise StorageProblem(status_code=404, detail="This file is missing from storage.") from exc
        raise StorageProblem(status_code=503, detail="Document storage is off for now.") from exc


async def show_storage_problem(request, exc):
    """Answer a browser window with text and the page's own calls with JSON."""
    if "text/html" in request.headers.get("accept", ""):
        return PlainTextResponse(exc.detail, status_code=exc.status_code)
    return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
