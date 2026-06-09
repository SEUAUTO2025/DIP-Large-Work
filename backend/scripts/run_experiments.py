import argparse

import _bootstrap  # noqa: F401
from app.database import SessionLocal, init_db
from app.services.experiment_service import evaluate_text_queries, export_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run COCO caption-to-image retrieval experiments.")
    parser.add_argument("--limit", type=int, default=5000, help="Maximum number of indexed COCO val images to evaluate.")
    parser.add_argument("--workers", type=int, default=5, help="Parallel caption rounds to run.")
    parser.add_argument("--clip-model", default=None, help="Named CLIP model, e.g. openai-vit-b-32 or laion-vit-h-14.")
    parser.add_argument("--clip-model-dir", default=None, help="Explicit local CLIP model directory.")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    init_db()
    db = SessionLocal()
    try:
        result = evaluate_text_queries(
            db,
            limit=args.limit,
            workers=args.workers,
            clip_model=args.clip_model,
            clip_model_dir=args.clip_model_dir,
        )
        exports = export_experiment(result)
        print({"summary": result["summary"], "exports": exports})
    finally:
        db.close()


if __name__ == "__main__":
    main()
