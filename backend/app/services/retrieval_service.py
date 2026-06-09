from __future__ import annotations

import math
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from app.config import settings
from app.models import ImageAsset, SearchLog
from app.services.agent_service import COLOR_ALIASES, parse_intent
from app.services.image_processing import load_rgb_image
from app.services.model_service import vision_language_service
from app.utils.json_utils import dumps_json, loads_json
from app.utils.paths import public_data_url


def normalize_scores(values: list[float]) -> list[float]:
    if not values:
        return []
    minimum = min(values)
    maximum = max(values)
    if math.isclose(minimum, maximum):
        return [0.0 for _ in values]
    return [(value - minimum) / (maximum - minimum) for value in values]


def combine_scores(rows: list[dict[str, float]], weights: dict[str, float]) -> list[float]:
    return [round(sum(row.get(key, 0.0) * weight for key, weight in weights.items()), 6) for row in rows]


def detect_color_intent(query: str) -> str | None:
    lowered = query.lower()
    for color, aliases in COLOR_ALIASES.items():
        if any(alias in lowered for alias in aliases):
            return color
    return None


def tokenize_caption(text: str) -> list[str]:
    return [token.strip(".,;:!?()[]{}\"'").lower() for token in text.split() if token.strip()]


def color_match_score(asset: ImageAsset, color: str | None) -> float:
    if not color:
        return 0.0
    colors = loads_json(asset.dominant_colors, [])
    if not colors:
        return 0.0
    target = {
        "blue": (40, 80, 200),
        "red": (210, 45, 45),
        "green": (40, 160, 80),
        "yellow": (220, 180, 40),
        "black": (20, 20, 20),
        "white": (235, 235, 235),
    }.get(color)
    if not target:
        return 0.0
    best = 0.0
    for hex_color in colors:
        hex_value = hex_color.lstrip("#")
        if len(hex_value) != 6:
            continue
        rgb = tuple(int(hex_value[index : index + 2], 16) for index in (0, 2, 4))
        distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(rgb, target)))
        best = max(best, 1.0 - min(distance / 441.7, 1.0))
    return best


def asset_to_dict(asset: ImageAsset, score: float | None = None, explain: str | None = None) -> dict[str, Any]:
    return {
        "id": asset.id,
        "filename": asset.filename,
        "source_dataset": asset.source_dataset,
        "source_id": asset.source_id,
        "thumbnail_url": public_data_url(asset.thumbnail_path),
        "image_url": public_data_url(asset.original_path),
        "width": asset.width,
        "height": asset.height,
        "caption": asset.caption,
        "tags": loads_json(asset.tags, []),
        "dominant_colors": loads_json(asset.dominant_colors, []),
        "score": score,
        "explain": explain,
        "created_at": asset.created_at.isoformat() if asset.created_at else None,
    }


class RetrievalService:
    def _load_vector(self, path: str | None) -> np.ndarray | None:
        if not path:
            return None
        vector_path = Path(path)
        if not vector_path.exists():
            return None
        return np.load(vector_path).astype("float32")

    def _clip_vector_path(self, asset_id: int, model_key: str) -> Path:
        return settings.index_dir / "clip_vectors" / model_key / f"clip_{asset_id}.npy"

    def _vector_matches_model(self, vector: np.ndarray | None, expected_dimension: int | None) -> bool:
        if vector is None:
            return False
        if expected_dimension is None:
            return True
        return vector.shape == (expected_dimension,)

    def rebuild_index(
        self,
        db: Session,
        force_clip: bool = False,
        clip_model: str | None = None,
        clip_model_dir: str | Path | None = None,
    ) -> dict[str, int]:
        from datetime import datetime

        import faiss

        vision_language_service.configure_clip_model(clip_model=clip_model, clip_model_dir=clip_model_dir)
        vision_language_service.ensure_ready()
        model_key = vision_language_service.clip_model_storage_key()
        expected_dimension = vision_language_service.expected_clip_dimension()
        assets = db.query(ImageAsset).order_by(ImageAsset.id.asc()).all()
        vectors: list[np.ndarray] = []
        ids: list[int] = []
        processed = 0
        skipped = 0
        failed = 0
        for asset in assets:
            existing_vector = self._load_vector(asset.clip_vector_path)
            if not force_clip and self._vector_matches_model(existing_vector, expected_dimension):
                vectors.append(existing_vector)
                ids.append(asset.id)
                skipped += 1
                continue

            try:
                image = load_rgb_image(asset.original_path)
                vector = vision_language_service.encode_image(image)
                caption = asset.caption or vision_language_service.caption_image(image)
                vector_path = self._clip_vector_path(asset.id, model_key)
                vector_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(vector_path, vector)
                asset.clip_vector_path = str(vector_path)
                asset.caption = caption
                asset.tags = dumps_json(tokenize_caption(caption)[:8])
                asset.indexed_at = datetime.utcnow()
                vectors.append(vector)
                ids.append(asset.id)
                processed += 1
            except Exception:
                failed += 1
        if vectors:
            matrix = np.vstack(vectors).astype("float32")
            index = faiss.IndexFlatIP(matrix.shape[1])
            index.add(matrix)
            faiss.write_index(index, str(settings.index_dir / f"{model_key}_image.index"))
            (settings.index_dir / f"{model_key}_image_ids.json").write_text(dumps_json(ids), encoding="utf-8")
        db.commit()
        return {
            "indexed": len(vectors),
            "processed": processed,
            "skipped": skipped,
            "failed": failed,
            "clip_model_key": model_key,
            "clip_model_dir": str(vision_language_service.clip_model_dir),
            "clip_embedding_dim": expected_dimension,
            "force_clip": force_clip,
        }

    def text_search(
        self,
        db: Session,
        query: str,
        top_k: int = 12,
        weights: dict[str, float] | None = None,
        source_dataset: str | None = None,
        clip_model: str | None = None,
        clip_model_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        start = perf_counter()
        vision_language_service.configure_clip_model(clip_model=clip_model, clip_model_dir=clip_model_dir)
        vision_language_service.ensure_ready()
        weights = weights or {"clip": 0.72, "caption": 0.16, "color": 0.08, "texture": 0.04}
        asset_query = db.query(ImageAsset)
        if source_dataset:
            asset_query = asset_query.filter(ImageAsset.source_dataset == source_dataset)
        assets = asset_query.order_by(ImageAsset.id.asc()).all()
        query_vector = vision_language_service.encode_text(query)
        clip_scores = []
        captions = []
        usable_assets = []
        for asset in assets:
            vector = self._load_vector(asset.clip_vector_path)
            if vector is None:
                continue
            if vector.shape != query_vector.shape:
                continue
            clip_scores.append(float(np.dot(query_vector, vector)))
            captions.append(tokenize_caption(asset.caption or ""))
            usable_assets.append(asset)
        if not usable_assets:
            raise RuntimeError(
                "No indexed image vectors match the selected CLIP model. "
                "Re-run: python scripts/build_index.py --force-clip"
            )

        bm25_scores = [0.0 for _ in usable_assets]
        if any(captions):
            from rank_bm25 import BM25Okapi

            bm25 = BM25Okapi(captions)
            bm25_scores = [float(value) for value in bm25.get_scores(tokenize_caption(query))]

        color = detect_color_intent(query)
        color_scores = [color_match_score(asset, color) for asset in usable_assets]
        rows = [
            {"clip": clip, "caption": caption, "color": color_score, "texture": 0.0}
            for clip, caption, color_score in zip(
                normalize_scores(clip_scores),
                normalize_scores(bm25_scores),
                color_scores,
            )
        ]
        final_scores = combine_scores(rows, weights)
        ranked = sorted(zip(usable_assets, final_scores, rows), key=lambda item: item[1], reverse=True)[:top_k]
        results = [
            asset_to_dict(
                asset,
                score=score,
                explain=self._explain_text_result(asset, query, score, detail, color),
            )
            for asset, score, detail in ranked
        ]
        latency_ms = (perf_counter() - start) * 1000
        self._log_search(db, "text", query, None, top_k, latency_ms, [result["id"] for result in results])
        return {"query": query, "latency_ms": latency_ms, "results": results}

    def image_search(
        self,
        db: Session,
        image_id: int,
        top_k: int = 12,
        clip_model: str | None = None,
        clip_model_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        start = perf_counter()
        vision_language_service.configure_clip_model(clip_model=clip_model, clip_model_dir=clip_model_dir)
        asset = db.query(ImageAsset).filter(ImageAsset.id == image_id).first()
        if asset is None:
            raise ValueError(f"Image {image_id} not found")
        query_vector = self._load_vector(asset.clip_vector_path)
        expected_dimension = vision_language_service.expected_clip_dimension()
        if query_vector is None or (expected_dimension is not None and query_vector.shape != (expected_dimension,)):
            vision_language_service.ensure_ready()
            query_vector = vision_language_service.encode_image(load_rgb_image(asset.original_path))
        candidates = db.query(ImageAsset).filter(ImageAsset.id != image_id).all()
        scored = []
        for candidate in candidates:
            vector = self._load_vector(candidate.clip_vector_path)
            if vector is not None and vector.shape == query_vector.shape:
                scored.append((candidate, float(np.dot(query_vector, vector))))
        if not scored:
            raise RuntimeError(
                "No indexed image vectors match the selected CLIP model. "
                "Re-run: python scripts/build_index.py --force-clip"
            )
        ranked = sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]
        results = [
            asset_to_dict(candidate, score=score, explain="CLIP image embedding similarity is high.")
            for candidate, score in ranked
        ]
        latency_ms = (perf_counter() - start) * 1000
        self._log_search(db, "image", None, image_id, top_k, latency_ms, [result["id"] for result in results])
        return {"image_id": image_id, "latency_ms": latency_ms, "results": results}

    def agent_chat(
        self,
        db: Session,
        message: str,
        top_k: int = 12,
        clip_model: str | None = None,
        clip_model_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        intent = parse_intent(message)
        if intent.mode == "album_cluster":
            from app.services.clustering_service import cluster_albums

            clusters = cluster_albums(db, n_clusters=4, clip_model=clip_model, clip_model_dir=str(clip_model_dir) if clip_model_dir else None)
            return {
                "answer": "我调用 album_cluster 将图库按 CLIP 语义向量自动分组。",
                "tool_calls": [{"tool": "album_cluster", "arguments": {"n_clusters": 4}}],
                "results": [],
                "albums": clusters,
            }
        search = self.text_search(
            db,
            intent.query,
            top_k=top_k,
            weights=intent.weights,
            clip_model=clip_model,
            clip_model_dir=clip_model_dir,
        )
        return {
            "answer": self._agent_answer(intent),
            "tool_calls": [{"tool": tool, "arguments": {"query": intent.query, "color": intent.color}} for tool in intent.tool_names],
            "results": search["results"],
            "latency_ms": search["latency_ms"],
        }

    def _agent_answer(self, intent) -> str:
        parts = ["我先使用 text_search 做语义检索"]
        if intent.color:
            parts.append(f"再按 {intent.color} 色彩偏好重排")
        if intent.cover_preference:
            parts.append("并提高封面图相关权重")
        if intent.texture_preference:
            parts.append("同时提高纹理相似度权重")
        return "，".join(parts) + "。"

    def _explain_text_result(self, asset: ImageAsset, query: str, score: float, detail: dict[str, float], color: str | None) -> str:
        reasons = [f"综合得分 {score:.3f}", f"CLIP={detail.get('clip', 0):.2f}"]
        if asset.caption:
            reasons.append(f"caption: {asset.caption}")
        if color:
            reasons.append(f"检测到 {color} 色彩意图，颜色匹配={detail.get('color', 0):.2f}")
        return "；".join(reasons)

    def _log_search(
        self,
        db: Session,
        query_type: str,
        query_text: str | None,
        query_image_id: int | None,
        top_k: int,
        latency_ms: float,
        result_ids: list[int],
    ) -> None:
        db.add(
            SearchLog(
                query_type=query_type,
                query_text=query_text,
                query_image_id=query_image_id,
                top_k=top_k,
                latency_ms=latency_ms,
                result_ids=dumps_json(result_ids),
            )
        )
        db.commit()


retrieval_service = RetrievalService()
