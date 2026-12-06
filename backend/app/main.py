from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routers import auth, p8, predict, profile, roles, users
from app.core.config import Settings, get_settings
from app.db.postgres import create_pool, ensure_schema
from app.ml import model_service
from app.seed import seed_defaults
from app.services.errors import ServiceError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pool = await create_pool(settings)
        try:
            await ensure_schema(pool)
            await seed_defaults(pool, settings)
            app.state.db = pool
            # The API answers immediately; the classifier loads behind it, so a
            # slow or unreachable Hugging Face never delays or blocks start-up.
            model_service.load_in_background(settings)
            if not settings.p8_runs_dir.is_dir():
                # Not fatal: the research pages render their empty state, and a
                # mounted volume may appear later. Worth one loud line at boot.
                logger.warning("P8_RUNS_DIR does not exist: %s", settings.p8_runs_dir)
            yield
        finally:
            await pool.close()

    app = FastAPI(
        title=settings.app_name,
        lifespan=lifespan,
        # Interactive API docs are handy in development, noise in production.
        docs_url=None if settings.is_production else "/docs",
        redoc_url=None,
        openapi_url=None if settings.is_production else "/openapi.json",
    )

    # Routes read settings through Depends(get_settings); make them see the same
    # instance this app was built with (matters when create_app(custom_settings) is used, e.g. in tests).
    app.dependency_overrides[get_settings] = lambda: settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Services raise domain errors (NotFound, Conflict, ...);
    # render them as FastAPI-style JSON.
    @app.exception_handler(ServiceError)
    async def service_error_handler(_: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    @app.get("/api/health", tags=["health"])
    async def health(request: Request) -> dict[str, str]:
        try:
            await request.app.state.db.fetchval("SELECT 1")
        except Exception:
            raise HTTPException(503, detail="Database unavailable") from None

        return {"status": "ok"}

    @app.get("/api/meta", tags=["health"])
    async def meta() -> dict[str, object]:
        """Public, unauthenticated: what the signed-out pages need to render.

        The sign-in page offers a "create an account" link, which is a dead end
        when self-registration is off -- POST /api/auth/register answers 403.
        The frontend cannot know that without asking, so it asks here.
        """
        return {
            "app_name": settings.app_name,
            "allow_registration": settings.allow_registration,
        }

    # Register new modules here.
    app.include_router(auth.router)
    app.include_router(users.router)
    app.include_router(roles.router)
    app.include_router(profile.router)
    app.include_router(p8.router)
    app.include_router(predict.router)

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    s = get_settings()
    uvicorn.run("app.main:app", host=s.api_host, port=s.api_port, reload=not s.is_production)
