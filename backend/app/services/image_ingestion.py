from __future__ import annotations

import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np
from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.config import settings
from app.models import ImageAsset
from app.services.image_processing import (
    dominant_colors,
    hsv_histogram,
    lbp_histogram,
    load_rgb_image,
    orb_summary,
    save_edge_image,
    save_thumbnail,
)
from app.utils.json_utils import dumps_json
from app.utils.paths import safe_filename


ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _target_path(filename: str) -> Path:
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise ValueError(f"Unsupported image type: {suffix}")
    return settings.upload_dir / f"{uuid4().hex}_{safe_filename(filename)}"


def ingest_local_image(
    db: Session,
    source_path: Path,
    source_dataset: str | None = None,
    source_id: str | None = None,
) -> ImageAsset:
    target = _target_path(source_path.name)
    shutil.copy2(source_path, target)
    return create_asset_from_file(db, target, source_path.name, source_dataset=source_dataset, source_id=source_id)


async def ingest_upload(db: Session, upload: UploadFile) -> ImageAsset:
    target = _target_path(upload.filename or "image.jpg")
    with target.open("wb") as output:
        while chunk := await upload.read(1024 * 1024):
            output.write(chunk)
    return create_asset_from_file(db, target, upload.filename or target.name)


def create_asset_from_file(
    db: Session,
    path: Path,
    original_name: str,
    source_dataset: str | None = None,
    source_id: str | None = None,
) -> ImageAsset:
    image = load_rgb_image(path)
    thumbnail_path = settings.thumbnail_dir / f"{path.stem}.jpg"
    edge_path = settings.index_dir / "edges" / f"{path.stem}.png"
    feature_dir = settings.index_dir / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)

    save_thumbnail(image, thumbnail_path, size=settings.thumbnail_size)
    save_edge_image(image, edge_path)
    hsv_path = feature_dir / f"{path.stem}_hsv.npy"
    lbp_path = feature_dir / f"{path.stem}_lbp.npy"
    np.save(hsv_path, hsv_histogram(image))
    np.save(lbp_path, lbp_histogram(image))

    asset = ImageAsset(
        filename=original_name,
        source_dataset=source_dataset,
        source_id=source_id,
        original_path=str(path),
        thumbnail_path=str(thumbnail_path),
        width=image.width,
        height=image.height,
        file_size=path.stat().st_size,
        tags=dumps_json([]),
        dominant_colors=dumps_json(dominant_colors(image)),
        hsv_hist_path=str(hsv_path),
        lbp_hist_path=str(lbp_path),
        edge_path=str(edge_path),
        orb_stats=dumps_json(orb_summary(image)),
    )
    db.add(asset)
    db.commit()
    db.refresh(asset)
    return asset
