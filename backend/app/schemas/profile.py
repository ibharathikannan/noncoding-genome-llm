from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ProfileIn(BaseModel):
    """What the profile page submits. Display-only detail: nothing here affects authorization.

    ``full_name`` lives on the user row, not the profile, but it is the one
    thing people expect to edit on this page, so the route writes both.
    """

    full_name: str = Field(min_length=1, max_length=100)
    affiliation: str = Field(default="", max_length=200)
    job_title: str = Field(default="", max_length=200)
    about: str = Field(default="", max_length=2000)


class ProfileOut(BaseModel):
    full_name: str
    affiliation: str
    job_title: str
    about: str
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_doc(cls, doc: dict[str, Any], full_name: str) -> "ProfileOut":
        return cls(
            full_name=full_name,
            affiliation=doc.get("affiliation", ""),
            job_title=doc.get("job_title", ""),
            about=doc.get("about", ""),
            created_at=doc["created_at"],
            updated_at=doc["updated_at"],
        )
