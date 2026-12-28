"""Store files from a Canvas course so a changed file never replaces the version people already have."""
import os
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, AsyncContextManager, Callable

from core.storage_errors import StorageProblem


@dataclass(frozen=True)
class CanvasFile:
    """One file as it is in the Canvas course now."""

    workspace_id: int
    canvas_file_id: str
    filename: str
    mime_type: str
    content: bytes
    modified_at: datetime | None = None


async def store_canvas_file(
    pool: Any, open_storage: Callable[[], AsyncContextManager[Any]], bucket: str, file: CanvasFile,
) -> int | None:
    """Store a new or changed file and return its document id, or None if the stored file is the same."""
    current = await pool.fetchrow(
        "SELECT id, object_key, filename, uploaded_at FROM documents WHERE workspace_id = $1 AND canvas_file_id = $2",
        file.workspace_id, file.canvas_file_id,
    )
    if current and await _stored_content(open_storage, bucket, current["object_key"]) == file.content:
        await pool.execute(
            "UPDATE documents SET canvas_modified_at = $1 WHERE id = $2", file.modified_at, current["id"],
        )
        return None
    key = f"canvas/{file.workspace_id}/{file.canvas_file_id}/{uuid.uuid4()}/{file.filename}"
    async with open_storage() as client:
        await client.put_object(Bucket=bucket, Key=key, Body=file.content, ContentType=file.mime_type)
    async with pool.acquire() as conn, conn.transaction():
        if current:
            await _keep_earlier_version(conn, current, key)
            await _describe_new_version(conn, current["id"], file)
            return current["id"]
        return await conn.fetchval(
            """INSERT INTO documents (workspace_id, filename, object_key, file_size, mime_type, canvas_file_id, canvas_modified_at)
               VALUES ($1, $2, $3, $4, $5, $6, $7)
               RETURNING id""",
            file.workspace_id, file.filename, key, len(file.content), file.mime_type,
            file.canvas_file_id, file.modified_at,
        )


async def _stored_content(
    open_storage: Callable[[], AsyncContextManager[Any]], bucket: str, key: str,
) -> bytes | None:
    """Return the stored file, or None if it is missing from storage."""
    try:
        async with open_storage() as client:
            response = await client.get_object(Bucket=bucket, Key=key)
            return await response["Body"].read()
    except StorageProblem as problem:
        if problem.status_code != 404:
            raise
        return None


async def _keep_earlier_version(conn: Any, current: Any, new_key: str) -> None:
    """Point the document at the new file and move its earlier file, text and search entries to their own document.

    The mark on that document keeps outdated facts out of AI answers: search and the start-up catch-up skip it.
    """
    name, extension = os.path.splitext(current["filename"])
    earlier_name = f"{name} (earlier version from {current['uploaded_at']:%Y-%m-%d}){extension}"
    # First, because no two documents may point at the same stored file.
    await conn.execute("UPDATE documents SET object_key = $1 WHERE id = $2", new_key, current["id"])
    earlier_id = await conn.fetchval(
        """INSERT INTO documents (filename, object_key, workspace_id, user_id, folder_path, file_size, mime_type, uploaded_at,
                                  extracted_text, executive_summary, key_takeaways, analyzed_at, analysis_provider,
                                  analysis_model, tables_json, preview_pdf_key, is_earlier_version)
           SELECT $1, $2, workspace_id, user_id, folder_path, file_size, mime_type, uploaded_at,
                  extracted_text, executive_summary, key_takeaways, analyzed_at, analysis_provider,
                  analysis_model, tables_json, preview_pdf_key, TRUE
           FROM documents WHERE id = $3
           RETURNING id""",
        earlier_name, current["object_key"], current["id"],
    )
    await conn.execute(
        "UPDATE document_chunks SET document_id = $1 WHERE document_id = $2", earlier_id, current["id"],
    )


async def _describe_new_version(conn: Any, document_id: int, file: CanvasFile) -> None:
    """Record the new file's details and clear what was read from the earlier one."""
    await conn.execute(
        """UPDATE documents
           SET filename = $1, file_size = $2, mime_type = $3, canvas_modified_at = $4, uploaded_at = NOW(),
               extracted_text = NULL, executive_summary = NULL, key_takeaways = '[]', analyzed_at = NULL,
               analysis_provider = NULL, analysis_model = NULL, tables_json = '[]', preview_pdf_key = NULL
           WHERE id = $5""",
        file.filename, len(file.content), file.mime_type, file.modified_at, document_id,
    )
