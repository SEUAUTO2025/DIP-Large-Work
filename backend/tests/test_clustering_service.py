import numpy as np

from app.models import ImageAsset
from app.services import clustering_service as clustering_module
from app.services.clustering_service import cluster_albums


class QueryStub:
    def __init__(self, assets):
        self.assets = assets

    def filter(self, *_args, **_kwargs):
        return self

    def all(self):
        return self.assets


class DbStub:
    def __init__(self, assets):
        self.assets = assets

    def query(self, _model):
        return QueryStub(self.assets)


class FakeVisionLanguageService:
    def configure_clip_model(self, clip_model=None, clip_model_dir=None):
        return None

    def expected_clip_dimension(self):
        return 2


def test_cluster_albums_keeps_full_count_but_limits_returned_items(monkeypatch, tmp_path):
    monkeypatch.setattr(clustering_module, "vision_language_service", FakeVisionLanguageService())
    assets = []
    for idx in range(6):
        vector_path = tmp_path / f"clip_{idx}.npy"
        np.save(vector_path, np.array([float(idx), 1.0], dtype="float32"))
        assets.append(
            ImageAsset(
                id=idx + 1,
                filename=f"image_{idx}.jpg",
                original_path=f"image_{idx}.jpg",
                clip_vector_path=str(vector_path),
            )
        )

    albums = cluster_albums(DbStub(assets), n_clusters=2, items_per_cluster=1)

    assert sum(album["count"] for album in albums) == 6
    assert all(len(album["items"]) <= 1 for album in albums)


def test_cluster_albums_skips_vectors_from_other_clip_models(monkeypatch, tmp_path):
    valid_vector_path = tmp_path / "clip_valid.npy"
    stale_vector_path = tmp_path / "clip_stale.npy"
    np.save(valid_vector_path, np.array([1.0, 0.0], dtype="float32"))
    np.save(stale_vector_path, np.array([1.0, 0.0, 0.0], dtype="float32"))
    assets = [
        ImageAsset(id=1, filename="valid.jpg", original_path="valid.jpg", clip_vector_path=str(valid_vector_path)),
        ImageAsset(id=2, filename="stale.jpg", original_path="stale.jpg", clip_vector_path=str(stale_vector_path)),
    ]

    monkeypatch.setattr(clustering_module, "vision_language_service", FakeVisionLanguageService())

    albums = cluster_albums(DbStub(assets), n_clusters=2, items_per_cluster=4)

    assert sum(album["count"] for album in albums) == 1
    assert albums[0]["items"][0]["id"] == 1
