from fastapi import APIRouter

from app.services.model_service import vision_language_service


router = APIRouter()


@router.get("")
def health() -> dict:
    return {"status": "ok", "service": "VisionVault Agent API"}


@router.get("/models")
def model_health() -> dict:
    return vision_language_service.readiness()

