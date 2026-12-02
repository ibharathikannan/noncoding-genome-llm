from __future__ import annotations

import uuid
from typing import Any

import asyncpg


class ProfilesRepository:
    """User profiles: at most one row per user (``user_id`` is the primary key).

    Profiles are removed with their user by the ``ON DELETE CASCADE`` foreign key.
    """

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def get(self, user_id: uuid.UUID) -> dict[str, Any] | None:
        row = await self._pool.fetchrow("SELECT * FROM profiles WHERE user_id = $1", user_id)
        return dict(row) if row else None

    async def upsert(self, user_id: uuid.UUID, data: dict[str, Any]) -> dict[str, Any]:
        """Create the profile, or replace its fields. ``created_at`` is set once, on first save."""
        row = await self._pool.fetchrow(
            """
            INSERT INTO profiles (user_id, affiliation, job_title, about, created_at, updated_at)
            VALUES ($1, $2, $3, $4, now(), now())
            ON CONFLICT (user_id) DO UPDATE SET
                affiliation = EXCLUDED.affiliation,
                job_title = EXCLUDED.job_title,
                about = EXCLUDED.about,
                updated_at = EXCLUDED.updated_at
            RETURNING *
            """,
            user_id,
            data["affiliation"],
            data["job_title"],
            data["about"],
        )
        return dict(row)
