from __future__ import annotations

import os
from collections import defaultdict

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sqlalchemy.orm import Session

from app.models import ImageAsset
from app.services.model_service import vision_language_service
from app.services.retrieval_service import asset_to_dict


def cluster_albums(
    db: Session,
    n_clusters: int = 4,
    items_per_cluster: int = 48,
    clip_model: str | None = None,
    clip_model_dir: str | None = None,
) -> list[dict]:
    vision_language_service.configure_clip_model(clip_model=clip_model, clip_model_dir=clip_model_dir)
    expected_dimension = vision_language_service.expected_clip_dimension()
    assets = db.query(ImageAsset).filter(ImageAsset.clip_vector_path.isnot(None)).all()
    vectors = []
    usable = []
    for asset in assets:
        try:
            vector = np.load(asset.clip_vector_path).astype("float32")
            if expected_dimension is not None and vector.shape != (expected_dimension,):
                continue
            vectors.append(vector)
            usable.append(asset)
        except Exception:
            continue
    if not usable:
        return []
    cluster_count = max(1, min(n_clusters, len(usable)))
    if cluster_count == 1:
        labels = [0 for _ in usable]
    else:
        matrix = np.vstack(vectors)
        labels = MiniBatchKMeans(
            n_clusters=cluster_count,
            random_state=42,
            n_init=1,
            batch_size=max(4096, min(len(usable), 8192)),
            max_iter=40,
            reassignment_ratio=0.0,
        ).fit_predict(matrix)
    grouped = defaultdict(list)
    for label, asset in zip(labels, usable):
        grouped[int(label)].append(asset)
    return [
        {
            "cluster_id": cluster_id,
            "title": f"相册 {cluster_id + 1}",
            "count": len(items),
            "items": [asset_to_dict(asset) for asset in items[:items_per_cluster]],
        }
        for cluster_id, items in sorted(grouped.items())
    ]
