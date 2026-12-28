"""Store the copy of a document that people view beside the user's original, never over it."""
import logging
import os
import uuid
from typing import Any, AsyncContextManager, Callable

logger = logging.getLogger("meeting-analyzer")


def _new_copy_key(workspace_id: int, filename: str) -> str:
    """Return an address no stored file has yet."""
    return f"workspaces/{workspace_id}/previews/{uuid.uuid4()}_{os.path.splitext(filename)[0]}.pdf"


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
    key = _new_copy_key(workspace_id, filename)
    async with open_storage() as client:
        await client.put_object(Bucket=bucket, Key=key, Body=pdf_bytes, ContentType="application/pdf")
    await pool.execute("UPDATE documents SET preview_pdf_key = $1 WHERE id = $2", key, doc_id)
    logger.info("Stored fast view copy for doc %d (%d bytes)", doc_id, len(pdf_bytes))
    return key


async def save_rotated_copy(
    pool: Any, open_storage: Callable[[], AsyncContextManager[Any]], bucket: str, document: Any, pdf_bytes: bytes,
) -> None:
    """Make these rotated pages the document's viewing copy and remove the copy they replace."""
    replaced = document["preview_pdf_key"]
    key = _new_copy_key(document["workspace_id"], document["filename"])
    async with open_storage() as client:
        await client.put_object(Bucket=bucket, Key=key, Body=pdf_bytes, ContentType="application/pdf")
        await pool.execute("UPDATE documents SET preview_pdf_key = $1 WHERE id = $2", key, document["id"])
        if replaced and replaced != document["object_key"]:
            try:
                await client.delete_object(Bucket=bucket, Key=replaced)
            except Exception as exc:
                logger.warning("Could not remove the replaced viewing copy %s: %s", replaced, exc)
