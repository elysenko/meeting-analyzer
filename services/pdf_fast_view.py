"""Store the rebuilt "fast view" copy of a PDF beside the user's original, never over it."""
import logging
import os
import uuid
from typing import Any, AsyncContextManager, Callable

logger = logging.getLogger("meeting-analyzer")


async def store_fast_view_copy(
    pool: Any,
    open_storage: Callable[[], AsyncContextManager[Any]],
    bucket: str,
    doc_id: int,
    workspace_id: int,
    filename: str,
    pdf_bytes: bytes,
) -> str | None:
    """Save the copy under a new key as the document's preview and return that key, or None if nothing was written."""
    row = await pool.fetchrow("SELECT preview_pdf_key FROM documents WHERE id = $1", doc_id)
    if not row or row["preview_pdf_key"]:
        return None
    key = f"workspaces/{workspace_id}/previews/{uuid.uuid4()}_{os.path.splitext(filename)[0]}.pdf"
    async with open_storage() as client:
        await client.put_object(Bucket=bucket, Key=key, Body=pdf_bytes, ContentType="application/pdf")
    await pool.execute("UPDATE documents SET preview_pdf_key = $1 WHERE id = $2", key, doc_id)
    logger.info("Stored fast view copy for doc %d (%d bytes)", doc_id, len(pdf_bytes))
    return key
