from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import ImageSearchRequest, TextSearchRequest
from app.services.retrieval_service import retrieval_service


router = APIRouter()


@router.post("/text")
def text_search(request: TextSearchRequest, db: Session = Depends(get_db)) -> dict:
    try:
        return retrieval_service.text_search(
            db,
            request.query,
            top_k=request.top_k,
            weights=request.weights,
            clip_model=request.clip_model,
            clip_model_dir=request.clip_model_dir,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/image")
def image_search(request: ImageSearchRequest, db: Session = Depends(get_db)) -> dict:
    try:
        return retrieval_service.image_search(
            db,
            request.image_id,
            top_k=request.top_k,
            clip_model=request.clip_model,
            clip_model_dir=request.clip_model_dir,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
