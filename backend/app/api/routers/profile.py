from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import Principal, get_current_principal, get_profiles_repo, get_users_repo
from app.repositories.profiles import ProfilesRepository
from app.repositories.users import UsersRepository
from app.schemas.profile import ProfileIn, ProfileOut

# Self-service: every signed-in user manages their own profile, so no admin
# permission is needed. Nothing written here is read by the authorization layer.
router = APIRouter(prefix="/api/profile", tags=["profile"])


@router.get("", response_model=ProfileOut | None)
async def get_profile(
    principal: Principal = Depends(get_current_principal),
    profiles: ProfilesRepository = Depends(get_profiles_repo),
) -> ProfileOut | None:
    """The caller's profile, or null if they haven't filled one in yet."""
    doc = await profiles.get(principal.user["id"])
    return ProfileOut.from_doc(doc, principal.user.get("full_name", "")) if doc else None


@router.put("", response_model=ProfileOut)
async def save_profile(
    payload: ProfileIn,
    principal: Principal = Depends(get_current_principal),
    profiles: ProfilesRepository = Depends(get_profiles_repo),
    users: UsersRepository = Depends(get_users_repo),
) -> ProfileOut:
    """Create or replace the caller's own profile, and their display name with it."""
    full_name = payload.full_name.strip()
    if full_name != principal.user.get("full_name"):
        await users.update(principal.user["id"], {"full_name": full_name})

    doc = await profiles.upsert(
        principal.user["id"],
        {
            "affiliation": payload.affiliation.strip(),
            "job_title": payload.job_title.strip(),
            "about": payload.about.strip(),
        },
    )
    return ProfileOut.from_doc(doc, full_name)
