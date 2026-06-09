import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from app.database import SessionLocal, init_db
from app.services.image_ingestion import ALLOWED_SUFFIXES, ingest_local_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import local demo images into VisionVault Agent.")
    parser.add_argument("image_dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    init_db()
    if not args.image_dir.exists():
        raise SystemExit(f"Directory not found: {args.image_dir}")
    files = [path for path in sorted(args.image_dir.iterdir()) if path.suffix.lower() in ALLOWED_SUFFIXES]
    db = SessionLocal()
    imported = 0
    try:
        for path in files:
            ingest_local_image(db, path)
            imported += 1
    finally:
        db.close()
    print({"imported": imported})


if __name__ == "__main__":
    main()
