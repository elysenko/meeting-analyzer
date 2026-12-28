"""Which recordings and uploads a running process is working on, so that only abandoned ones are picked up again.

The site runs as two processes. Each one marks what it holds every 30 seconds. Work that nobody has marked for
3 minutes was left behind: gunicorn stops a process that is silent for 2 minutes (--timeout in the Dockerfile).
"""
import asyncio
import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any

logger = logging.getLogger("meeting-analyzer")

MARK_EVERY_SECONDS = 30


@contextmanager
def holding(pool: Any, job_id: int) -> Iterator[None]:
    """Keep this job marked as being worked on while the block runs."""
    marking = asyncio.create_task(_keep_marking(pool, job_id))
    try:
        yield
    finally:
        marking.cancel()


async def _keep_marking(pool: Any, job_id: int) -> None:
    """Mark the job every 30 seconds, even after a failed attempt, until cancelled."""
    while True:
        await asyncio.sleep(MARK_EVERY_SECONDS)
        try:
            async with pool.acquire() as conn:
                await conn.execute("UPDATE upload_jobs SET updated_at=NOW() WHERE id=$1", job_id)
        except Exception as problem:
            logger.warning("Job %d: could not mark it as being worked on: %s", job_id, problem)


async def pick_up_abandoned(pool: Any) -> None:
    """Keep looking for work left behind by a process that stopped."""
    while True:
        try:
            async with pool.acquire() as conn:
                # The file never reached storage, so only the person can send it again.
                lost = await conn.fetch(
                    "UPDATE upload_jobs SET status='failed', updated_at=NOW(), "
                    "error='The upload did not finish. Please upload the file again.' "
                    "WHERE status='uploading' AND updated_at < NOW() - INTERVAL '3 minutes' RETURNING id"
                )
                resumed = await conn.fetch(
                    "UPDATE upload_jobs SET status='queued', updated_at=NOW() "
                    "WHERE status IN ('extracting', 'transcribing', 'analyzing') "
                    "AND updated_at < NOW() - INTERVAL '3 minutes' RETURNING id"
                )
            if lost or resumed:
                logger.info("Abandoned jobs: uploads marked failed %s, recordings queued again %s",
                            [row["id"] for row in lost], [row["id"] for row in resumed])
        except Exception as problem:
            logger.warning("Could not look for abandoned jobs: %s", problem)
        await asyncio.sleep(MARK_EVERY_SECONDS)


@asynccontextmanager
async def one_process_at_a_time(pool: Any, work: str) -> AsyncIterator[None]:
    """Wait until no other process is doing this work. The database ends the wait if that process stops."""
    async with pool.acquire() as conn:
        await conn.execute("SELECT pg_advisory_lock(hashtext($1))", work)
        try:
            yield
        finally:
            await conn.execute("SELECT pg_advisory_unlock(hashtext($1))", work)
