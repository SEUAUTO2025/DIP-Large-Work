from __future__ import annotations

from pathlib import Path

import numpy as np

from app.utils.json_utils import dumps_json, loads_json


class FaissIndexStore:
    def __init__(self, index_path: Path, ids_path: Path) -> None:
        self.index_path = index_path
        self.ids_path = ids_path

    def exists(self) -> bool:
        return self.index_path.exists() and self.ids_path.exists()

    def save(self, vectors: np.ndarray, image_ids: list[int]) -> None:
        import faiss

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        matrix = vectors.astype("float32")
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        faiss.write_index(index, str(self.index_path))
        self.ids_path.write_text(dumps_json(image_ids), encoding="utf-8")

    def search(self, query_vector: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        import faiss

        index = faiss.read_index(str(self.index_path))
        ids = loads_json(self.ids_path.read_text(encoding="utf-8"), [])
        scores, positions = index.search(query_vector.reshape(1, -1).astype("float32"), top_k)
        results = []
        for position, score in zip(positions[0], scores[0]):
            if position < 0 or position >= len(ids):
                continue
            results.append((int(ids[position]), float(score)))
        return results

