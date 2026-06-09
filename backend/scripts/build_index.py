import argparse

import _bootstrap  # noqa: F401
from app.database import SessionLocal, init_db
from app.services.retrieval_service import retrieval_service


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build VisionVault CLIP/BLIP index.")
    parser.add_argument("--clip-model", default=None, help="Named CLIP model, e.g. openai-vit-b-32 or laion-vit-h-14.")
    parser.add_argument("--clip-model-dir", default=None, help="Explicit local CLIP model directory.")
    parser.add_argument("--force-clip", action="store_true", help="Recompute CLIP vectors even if existing vectors are present.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    init_db()
    db = SessionLocal()
    try:
        result = retrieval_service.rebuild_index(
            db,
            force_clip=args.force_clip,
            clip_model=args.clip_model,
            clip_model_dir=args.clip_model_dir,
        )
        print(result)
    finally:
        db.close()


if __name__ == "__main__":
    main()
