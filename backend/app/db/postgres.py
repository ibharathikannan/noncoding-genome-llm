from __future__ import annotations

import uuid
from pathlib import Path

import asyncpg

from app.core.config import Settings

# The schema lives in backend/schema.sql so the database can also be created by
# hand (`psql -f schema.sql`). It is read from disk and applied at every
# startup; every statement is CREATE ... IF NOT EXISTS, and changes there must
# stay additive, because there is no migration tool.
SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schema.sql"

# Arbitrary constant: serialises schema creation when several processes start
# at once. Concurrent CREATE ... IF NOT EXISTS can otherwise fail with a
# unique violation.
_SCHEMA_LOCK_KEY = 0x5038_4442


async def create_pool(settings: Settings) -> asyncpg.Pool:
    return await asyncpg.create_pool(
        host=settings.postgres_host,
        port=settings.postgres_port,
        database=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password or None,
        ssl=settings.postgres_sslmode,
        timeout=10,
    )


async def ensure_schema(pool: asyncpg.Pool) -> None:
    schema = SCHEMA_PATH.read_text(encoding="utf-8")
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock($1)", _SCHEMA_LOCK_KEY)
        await conn.execute(schema)


def like_pattern(text: str) -> str:
    """Build an (I)LIKE substring pattern and escape user wildcards."""
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def to_uuid(value: object) -> uuid.UUID | None:
    """Parse an ID, returning None when it is not a valid UUID."""
    if isinstance(value, uuid.UUID):
        return value

    try:
        return uuid.UUID(str(value))
    except ValueError:
        return None
