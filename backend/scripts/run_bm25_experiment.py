import argparse
import json
import statistics
from time import perf_counter

import numpy as np

import _bootstrap  # noqa: F401
from app.database import SessionLocal, init_db
from app.services.experiment_service import (
    CocoPaths,
    caption_rounds_from_annotations,
    ensure_coco_experiment_ready,
    summarize_rank_metrics,
    _load_coco_candidates,
)
from app.services.retrieval_service import tokenize_caption


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run COCO caption-to-image retrieval with BM25 only.")
    parser.add_argument("--limit", type=int, default=5000, help="Maximum number of indexed COCO val images to evaluate.")
    return parser.parse_args()


def rank_with_stable_ties(scores: np.ndarray, target_index: int) -> int:
    target_score = scores[target_index]
    indices = np.arange(scores.shape[0])
    return int(
        np.count_nonzero(scores > target_score)
        + np.count_nonzero((scores == target_score) & (indices < target_index))
        + 1
    )


def summarize_rounds(rounds: list[dict]) -> dict:
    metrics = [item["metrics"] for item in rounds if item["metrics"]["query_count"] > 0]
    if not metrics:
        return summarize_rank_metrics([])
    return {
        "round_count": len(metrics),
        "query_count": sum(metric["query_count"] for metric in metrics),
        "r_at_1": statistics.mean(metric["r_at_1"] for metric in metrics),
        "r_at_5": statistics.mean(metric["r_at_5"] for metric in metrics),
        "r_at_10": statistics.mean(metric["r_at_10"] for metric in metrics),
        "mrr": statistics.mean(metric["mrr"] for metric in metrics),
        "rank_mean_avg": statistics.mean(metric["rank_mean"] for metric in metrics),
        "rank_median_avg": statistics.mean(metric["rank_median"] for metric in metrics),
        "rank_std_avg": statistics.mean(metric["rank_std"] for metric in metrics),
    }


def run_bm25_only(limit: int) -> dict:
    from rank_bm25 import BM25Okapi

    start = perf_counter()
    init_db()
    paths = CocoPaths()
    paths.validate()

    db = SessionLocal()
    try:
        ensure_coco_experiment_ready(db)
        candidates = _load_coco_candidates(db, limit=limit)
        if not candidates:
            raise RuntimeError("No indexed COCO candidates found for BM25 retrieval.")

        asset_ids = [asset.id for asset in candidates]
        asset_id_to_index = {asset_id: index for index, asset_id in enumerate(asset_ids)}
        caption_tokens = [tokenize_caption(asset.caption or "") for asset in candidates]
        bm25 = BM25Okapi(caption_tokens)

        captions_payload = json.loads(paths.captions_path.read_text(encoding="utf-8"))
        image_id_to_asset_id = {int(asset.source_id): asset.id for asset in candidates if asset.source_id is not None}
        caption_rounds = caption_rounds_from_annotations(captions_payload["annotations"], image_id_to_asset_id)

        round_results = []
        for round_index, queries in enumerate(caption_rounds, start=1):
            round_start = perf_counter()
            ranks = []
            for query in queries:
                target_index = asset_id_to_index[query["target_asset_id"]]
                scores = np.asarray(bm25.get_scores(tokenize_caption(query["caption"])), dtype="float32")
                ranks.append(rank_with_stable_ties(scores, target_index))
            round_results.append(
                {
                    "caption_round": round_index,
                    "latency_ms": (perf_counter() - round_start) * 1000,
                    "metrics": summarize_rank_metrics(ranks),
                }
            )

        return {
            "experiment": "coco_caption_retrieval_bm25_only",
            "candidate_count": len(candidates),
            "image_limit": limit,
            "caption_round_count": len(caption_rounds),
            "total_latency_ms": (perf_counter() - start) * 1000,
            "summary": summarize_rounds(round_results),
            "rounds": round_results,
        }
    finally:
        db.close()


def main() -> None:
    args = parse_args()
    result = run_bm25_only(limit=args.limit)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
