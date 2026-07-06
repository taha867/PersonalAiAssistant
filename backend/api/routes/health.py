"""Health check route."""
from fastapi import APIRouter, Depends, Query

from backend.api.schemas.health import HealthResponse
from backend.core.config import Settings, getSettings
from backend.database.vector_store import loadExisting, postgresPing

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def getHealth(
    deep: bool = Query(default=False, description="When true, run deep vector probe (embedding + similarity search)."),
    settings: Settings = Depends(getSettings),
) -> HealthResponse:
    """Check app health quickly by default; optional deep vector probe."""
    postgres_ok = await postgresPing(settings)
    vectorStoreLoaded = await loadExisting(settings) if deep else postgres_ok
    return HealthResponse(
        status="ok",
        app="personal-ai-assistant",
        vector_store_loaded=vectorStoreLoaded,
        postgres_ok=postgres_ok,
    )
