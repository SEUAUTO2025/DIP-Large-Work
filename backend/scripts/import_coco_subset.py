import argparse
import json
import random
from pathlib import Path

import _bootstrap  # noqa: F401
from app.config import settings
from app.database import SessionLocal, init_db
from app.models import ImageAsset
from app.services.image_ingestion import ingest_local_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import a reproducible subset of COCO 2017 val images.")
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20260601)
    parser.add_argument("--coco-dir", type=Path, default=settings.coco_dir)
    return parser.parse_args()


def sample_images(images: list[dict], limit: int, seed: int) -> list[dict]:
    ordered = sorted(images, key=lambda item: item["id"])
    if limit <= 0:
        return []
    if limit >= len(ordered):
        return ordered
    rng = random.Random(seed)
    return sorted(rng.sample(ordered, limit), key=lambda item: item["id"])


def main() -> None:
    args = parse_args()
    init_db()
    val_dir = args.coco_dir / "val2017"
    captions_path = args.coco_dir / "annotations" / "captions_val2017.json"
    if not val_dir.exists() or not captions_path.exists():
        raise SystemExit(
            "Missing COCO files. Expected backend/data/coco/val2017 and "
            "backend/data/coco/annotations/captions_val2017.json"
        )

    captions = json.loads(captions_path.read_text(encoding="utf-8"))
    images = sample_images(captions["images"], args.limit, args.seed)
    db = SessionLocal()
    imported = 0
    try:
        for image in images:
            source_path = val_dir / image["file_name"]
            if not source_path.exists():
                continue
            existing = db.query(ImageAsset).filter_by(source_dataset="coco2017_val", source_id=str(image["id"])).first()
            if existing:
                continue
            ingest_local_image(db, source_path, source_dataset="coco2017_val", source_id=str(image["id"]))
            imported += 1
    finally:
        db.close()
    print({"imported": imported, "limit": args.limit, "seed": args.seed})


if __name__ == "__main__":
    main()
