from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.services.clustering_service import cluster_albums
from app.services.experiment_service import evaluate_text_queries, export_experiment


router = APIRouter()


@router.get("/summary")
def latest_summary() -> dict:
    json_path = settings.export_dir / "coco_caption_retrieval.json"
    if not json_path.exists():
        return {"available": False, "message": "No experiment export found."}
    import json

    return {"available": True, "result": json.loads(json_path.read_text(encoding="utf-8"))}


@router.post("/run")
def run_experiment(
    limit: int = 5000,
    workers: int = 5,
    clip_model: str | None = None,
    clip_model_dir: str | None = None,
    db: Session = Depends(get_db),
) -> dict:
    try:
        result = evaluate_text_queries(
            db,
            limit=limit,
            workers=workers,
            clip_model=clip_model,
            clip_model_dir=clip_model_dir,
        )
        exports = export_experiment(result)
        return {"result": result, "exports": exports}
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/exports")
def list_exports() -> dict:
    settings.export_dir.mkdir(parents=True, exist_ok=True)
    files = [str(Path(path).name) for path in settings.export_dir.glob("*") if path.is_file()]
    return {"files": files}


@router.get("/clusters")
def clusters(n_clusters: int = 4, items_per_cluster: int = 48, db: Session = Depends(get_db)) -> dict:
    return {"albums": cluster_albums(db, n_clusters=n_clusters, items_per_cluster=items_per_cluster)}
