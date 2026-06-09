from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session
from types import SimpleNamespace

from app.database import get_db
from app.models import ImageAsset
from app.schemas import IndexResponse, UploadResponse
from app.services.image_deletion import delete_asset_files
from app.services.image_ingestion import ingest_upload
from app.services.retrieval_service import asset_to_dict, retrieval_service


router = APIRouter()


@router.get("")
def list_images(limit: int = 50, offset: int = 0, db: Session = Depends(get_db)) -> dict:
    query = db.query(ImageAsset).order_by(ImageAsset.created_at.desc())
    total = query.count()
    assets = query.offset(offset).limit(limit).all()
    return {"total": total, "items": [asset_to_dict(asset) for asset in assets]}


@router.post("/upload", response_model=UploadResponse)
async def upload_images(files: list[UploadFile] = File(...), db: Session = Depends(get_db)) -> UploadResponse:
    image_ids = []
    for file in files:
        try:
            asset = await ingest_upload(db, file)
            image_ids.append(asset.id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return UploadResponse(success=True, image_ids=image_ids, message=f"uploaded {len(image_ids)} images")


@router.post("/index", response_model=IndexResponse)
def build_index(
    force_clip: bool = False,
    clip_model: str | None = None,
    clip_model_dir: str | None = None,
    db: Session = Depends(get_db),
) -> IndexResponse:
    result = retrieval_service.rebuild_index(
        db,
        force_clip=force_clip,
        clip_model=clip_model,
        clip_model_dir=clip_model_dir,
    )
    return IndexResponse(success=True, **result)


@router.get("/{image_id}")
def get_image(image_id: int, db: Session = Depends(get_db)) -> dict:
    asset = db.query(ImageAsset).filter(ImageAsset.id == image_id).first()
    if asset is None:
        raise HTTPException(status_code=404, detail="Image not found")
    return asset_to_dict(asset)


@router.delete("/{image_id}")
def delete_image(image_id: int, db: Session = Depends(get_db)) -> dict:
    asset = db.query(ImageAsset).filter(ImageAsset.id == image_id).first()
    if asset is None:
        raise HTTPException(status_code=404, detail="Image not found")
    file_paths = SimpleNamespace(
        original_path=asset.original_path,
        thumbnail_path=asset.thumbnail_path,
        hsv_hist_path=asset.hsv_hist_path,
        lbp_hist_path=asset.lbp_hist_path,
        edge_path=asset.edge_path,
        clip_vector_path=asset.clip_vector_path,
    )
    db.delete(asset)
    db.commit()
    deleted_files = delete_asset_files(file_paths)
    return {"success": True, "deleted_files": deleted_files, "reindex_required": True}
