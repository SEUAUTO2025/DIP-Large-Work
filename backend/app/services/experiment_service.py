from __future__ import annotations

import csv
import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from sqlalchemy.orm import Session

from app.config import settings
from app.models import ImageAsset
from app.services.retrieval_service import color_match_score, detect_color_intent, normalize_scores, tokenize_caption
from app.services.model_service import vision_language_service


MAX_CAPTIONS_PER_IMAGE = 5
ABLATION_WEIGHTS = {
    "clip_only": {"clip": 1.0, "caption": 0.0, "color": 0.0, "texture": 0.0},
    "clip_bm25": {"clip": 0.818182, "caption": 0.181818, "color": 0.0, "texture": 0.0},
    "clip_aux": {"clip": 0.857143, "caption": 0.0, "color": 0.095238, "texture": 0.047619},
    "clip_bm25_aux": {"clip": 0.72, "caption": 0.16, "color": 0.08, "texture": 0.04},
}


@dataclass
class CocoPaths:
    root: Path = settings.coco_dir

    @property
    def val_dir(self) -> Path:
        return self.root / "val2017"

    @property
    def captions_path(self) -> Path:
        return self.root / "annotations" / "captions_val2017.json"

    @property
    def instances_path(self) -> Path:
        return self.root / "annotations" / "instances_val2017.json"

    def validate(self) -> None:
        missing = [path for path in [self.val_dir, self.captions_path, self.instances_path] if not path.exists()]
        if missing:
            raise FileNotFoundError("Missing COCO files: " + ", ".join(str(path) for path in missing))


def rank_position(ranked_ids: list[int], target_id: int) -> int:
    try:
        return ranked_ids.index(target_id) + 1
    except ValueError:
        return len(ranked_ids) + 1


def summarize_rank_metrics(ranks: list[int]) -> dict:
    if not ranks:
        return {
            "query_count": 0,
            "r_at_1": 0.0,
            "r_at_5": 0.0,
            "r_at_10": 0.0,
            "mrr": 0.0,
            "rank_mean": 0.0,
            "rank_median": 0.0,
            "rank_std": 0.0,
        }
    return {
        "query_count": len(ranks),
        "r_at_1": sum(rank <= 1 for rank in ranks) / len(ranks),
        "r_at_5": sum(rank <= 5 for rank in ranks) / len(ranks),
        "r_at_10": sum(rank <= 10 for rank in ranks) / len(ranks),
        "mrr": sum(1 / rank for rank in ranks) / len(ranks),
        "rank_mean": statistics.mean(ranks),
        "rank_median": statistics.median(ranks),
        "rank_std": statistics.pstdev(ranks) if len(ranks) > 1 else 0.0,
    }


def caption_rounds_from_annotations(
    annotations: list[dict],
    image_id_to_asset_id: dict[int, int],
    max_captions_per_image: int = MAX_CAPTIONS_PER_IMAGE,
) -> list[list[dict]]:
    grouped: dict[int, list[str]] = {}
    for annotation in annotations:
        image_id = int(annotation["image_id"])
        if image_id not in image_id_to_asset_id:
            continue
        grouped.setdefault(image_id, [])
        if len(grouped[image_id]) < max_captions_per_image:
            grouped[image_id].append(str(annotation["caption"]))

    rounds: list[list[dict]] = [[] for _ in range(max_captions_per_image)]
    for image_id, captions in grouped.items():
        asset_id = image_id_to_asset_id[image_id]
        for index, caption in enumerate(captions[:max_captions_per_image]):
            rounds[index].append({"caption": caption, "target_asset_id": asset_id, "coco_image_id": image_id})
    return rounds


def evaluate_text_queries(
    db: Session,
    limit: int = 5000,
    top_k: int = 10,
    workers: int = 5,
    clip_model: str | None = None,
    clip_model_dir: str | Path | None = None,
) -> dict:
    return evaluate_caption_retrieval(
        db=db,
        limit=limit,
        workers=workers,
        clip_model=clip_model,
        clip_model_dir=clip_model_dir,
    )


def evaluate_caption_retrieval(
    db: Session,
    limit: int = 5000,
    workers: int = 5,
    clip_model: str | None = None,
    clip_model_dir: str | Path | None = None,
) -> dict:
    vision_language_service.configure_clip_model(clip_model=clip_model, clip_model_dir=clip_model_dir)
    ensure_coco_experiment_ready(db)
    paths = CocoPaths()
    paths.validate()
    start = perf_counter()

    candidates = _load_coco_candidates(db, limit=limit)
    if not candidates:
        raise RuntimeError("No indexed COCO candidates found for caption retrieval.")

    captions_payload = json.loads(paths.captions_path.read_text(encoding="utf-8"))
    image_id_to_asset_id = {int(asset.source_id): asset.id for asset in candidates if asset.source_id is not None}
    caption_rounds = caption_rounds_from_annotations(captions_payload["annotations"], image_id_to_asset_id)

    ranker = CaptionRetrievalRanker(candidates)
    max_workers = max(1, min(workers, len(caption_rounds)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        round_results = list(
            executor.map(
                lambda payload: _evaluate_caption_round(ranker, payload[0], payload[1]),
                enumerate(caption_rounds, start=1),
            )
        )

    summary = _summarize_ablation_rounds(round_results)
    summary["candidate_count"] = len(candidates)
    summary["image_limit"] = limit
    summary["caption_round_count"] = len(caption_rounds)
    summary["total_latency_ms"] = (perf_counter() - start) * 1000
    summary["clip_model_key"] = vision_language_service.clip_model_storage_key()
    summary["clip_model_dir"] = str(vision_language_service.clip_model_dir)
    summary["clip_embedding_dim"] = vision_language_service.expected_clip_dimension()
    return {
        "experiment": "coco_caption_retrieval",
        "summary": summary,
        "rounds": round_results,
        "ablation_weights": ABLATION_WEIGHTS,
    }


class CaptionRetrievalRanker:
    def __init__(self, assets: list[ImageAsset]) -> None:
        self.assets = assets
        self.asset_ids = [asset.id for asset in assets]
        vectors = []
        expected_dimension = vision_language_service.expected_clip_dimension()
        for asset in assets:
            if not asset.clip_vector_path:
                raise RuntimeError(f"Missing CLIP vector for image asset {asset.id}")
            vector = np.load(asset.clip_vector_path).astype("float32")
            if expected_dimension is not None and vector.shape != (expected_dimension,):
                raise RuntimeError(
                    f"Image asset {asset.id} has CLIP vector shape {vector.shape}, "
                    f"but selected model expects ({expected_dimension},). "
                    "Re-run: python scripts/build_index.py --force-clip"
                )
            vectors.append(vector)
        self.matrix = np.vstack(vectors).astype("float32")
        self.caption_tokens = [tokenize_caption(asset.caption or "") for asset in assets]
        self._bm25 = None
        if any(self.caption_tokens):
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi(self.caption_tokens)
        # Warm-load CLIP text encoder before optional parallel rounds start.
        vision_language_service.encode_text("a photo")

    def rank_all_ablations(self, query: str, target_asset_id: int) -> dict[str, int]:
        query_vector = vision_language_service.encode_text(query)
        clip_scores = normalize_scores([float(score) for score in self.matrix @ query_vector])
        if self._bm25 is None:
            bm25_scores = [0.0 for _ in self.assets]
        else:
            bm25_scores = normalize_scores([float(score) for score in self._bm25.get_scores(tokenize_caption(query))])
        color = detect_color_intent(query)
        color_scores = [color_match_score(asset, color) for asset in self.assets]
        texture_scores = [0.0 for _ in self.assets]

        ranks = {}
        for name, weights in ABLATION_WEIGHTS.items():
            scores = (
                np.array(clip_scores) * weights["clip"]
                + np.array(bm25_scores) * weights["caption"]
                + np.array(color_scores) * weights["color"]
                + np.array(texture_scores) * weights["texture"]
            )
            ranked_indices = np.argsort(-scores, kind="mergesort")
            ranked_ids = [self.asset_ids[index] for index in ranked_indices]
            ranks[name] = rank_position(ranked_ids, target_asset_id)
        return ranks


def _load_coco_candidates(db: Session, limit: int) -> list[ImageAsset]:
    assets = (
        db.query(ImageAsset)
        .filter(ImageAsset.source_dataset == "coco2017_val")
        .filter(ImageAsset.clip_vector_path.isnot(None))
        .all()
    )
    assets = sorted(assets, key=lambda asset: int(asset.source_id or 0))
    if limit and limit > 0:
        return assets[:limit]
    return assets


def _evaluate_caption_round(ranker: CaptionRetrievalRanker, round_index: int, queries: list[dict]) -> dict:
    start = perf_counter()
    ranks_by_ablation = {name: [] for name in ABLATION_WEIGHTS}
    for query in queries:
        ranks = ranker.rank_all_ablations(query["caption"], query["target_asset_id"])
        for ablation, rank in ranks.items():
            ranks_by_ablation[ablation].append(rank)

    return {
        "caption_round": round_index,
        "query_count": len(queries),
        "latency_ms": (perf_counter() - start) * 1000,
        "ablations": {
            name: summarize_rank_metrics(ranks)
            for name, ranks in ranks_by_ablation.items()
        },
    }


def _summarize_ablation_rounds(round_results: list[dict]) -> dict:
    by_ablation = {}
    for ablation in ABLATION_WEIGHTS:
        metrics = [round_result["ablations"][ablation] for round_result in round_results if round_result["ablations"][ablation]["query_count"] > 0]
        if not metrics:
            by_ablation[ablation] = summarize_rank_metrics([])
            continue
        by_ablation[ablation] = {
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
    return {"ablations": by_ablation}


def ensure_coco_experiment_ready(db: Session) -> None:
    coco_count = db.query(ImageAsset).filter(ImageAsset.source_dataset == "coco2017_val").count()
    if coco_count == 0:
        raise RuntimeError("No COCO images imported. Run: python scripts/import_coco_subset.py --limit 5000 --seed 20260601")
    indexed_count = (
        db.query(ImageAsset)
        .filter(ImageAsset.source_dataset == "coco2017_val")
        .filter(ImageAsset.clip_vector_path.isnot(None))
        .count()
    )
    if indexed_count == 0:
        raise RuntimeError("COCO images are imported but not indexed. Run: python scripts/build_index.py")
    if indexed_count < coco_count:
        raise RuntimeError(f"Only {indexed_count}/{coco_count} COCO images are indexed. Re-run: python scripts/build_index.py")


def export_experiment(result: dict, name: str = "coco_caption_retrieval") -> dict:
    settings.export_dir.mkdir(parents=True, exist_ok=True)
    json_path = settings.export_dir / f"{name}.json"
    csv_path = settings.export_dir / f"{name}.csv"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as output:
        fieldnames = [
            "ablation",
            "caption_round",
            "query_count",
            "r_at_1",
            "r_at_5",
            "r_at_10",
            "mrr",
            "rank_mean",
            "rank_median",
            "rank_std",
            "latency_ms",
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for round_result in result.get("rounds", []):
            for ablation, metrics in round_result.get("ablations", {}).items():
                writer.writerow(
                    {
                        "ablation": ablation,
                        "caption_round": round_result["caption_round"],
                        "query_count": metrics["query_count"],
                        "r_at_1": metrics["r_at_1"],
                        "r_at_5": metrics["r_at_5"],
                        "r_at_10": metrics["r_at_10"],
                        "mrr": metrics["mrr"],
                        "rank_mean": metrics["rank_mean"],
                        "rank_median": metrics["rank_median"],
                        "rank_std": metrics["rank_std"],
                        "latency_ms": round_result["latency_ms"],
                    }
                )
        for ablation, metrics in result.get("summary", {}).get("ablations", {}).items():
            writer.writerow(
                {
                    "ablation": ablation,
                    "caption_round": "average",
                    "query_count": metrics["query_count"],
                    "r_at_1": metrics["r_at_1"],
                    "r_at_5": metrics["r_at_5"],
                    "r_at_10": metrics["r_at_10"],
                    "mrr": metrics["mrr"],
                    "rank_mean": metrics["rank_mean_avg"],
                    "rank_median": metrics["rank_median_avg"],
                    "rank_std": metrics["rank_std_avg"],
                    "latency_ms": "",
                }
            )
    return {"json": str(json_path), "csv": str(csv_path)}
