import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from app.models import ImageAsset
from app.services import retrieval_service as retrieval_module
from app.services.retrieval_service import RetrievalService
from app.utils.json_utils import loads_json


class QueryStub:
    def __init__(self, assets):
        self.assets = assets

    def order_by(self, *_args, **_kwargs):
        return self

    def all(self):
        return self.assets


class DbStub:
    def __init__(self, assets):
        self.assets = assets
        self.committed = False

    def query(self, _model):
        return QueryStub(self.assets)

    def commit(self):
        self.committed = True


class FakeVisionLanguageService:
    def __init__(self):
        self.encoded_asset_ids = []
        self.clip_model_dir = Path("fake-clip")

    def configure_clip_model(self, clip_model=None, clip_model_dir=None):
        return None

    def ensure_ready(self):
        return None

    def expected_clip_dimension(self):
        return 2

    def clip_model_storage_key(self):
        return "fake-clip"

    def encode_image(self, image):
        self.encoded_asset_ids.append(image["asset_id"])
        return np.array([0.0, 1.0], dtype="float32")

    def caption_image(self, image):
        return f"caption for {image['asset_id']}"


class FakeFaissIndex:
    def __init__(self, dimension):
        self.dimension = dimension
        self.matrix = None

    def add(self, matrix):
        self.matrix = matrix


class FakeFaissModule:
    def __init__(self):
        self.written_path = None

    def IndexFlatIP(self, dimension):
        return FakeFaissIndex(dimension)

    def write_index(self, _index, path):
        self.written_path = path


def test_rebuild_index_resumes_without_reencoding_existing_assets(monkeypatch, tmp_path):
    existing_vector_path = tmp_path / "clip_1.npy"
    np.save(existing_vector_path, np.array([1.0, 0.0], dtype="float32"))
    existing_asset = ImageAsset(
        id=1,
        filename="existing.jpg",
        original_path="existing.jpg",
        clip_vector_path=str(existing_vector_path),
        caption="existing caption",
        indexed_at=datetime.utcnow(),
    )
    missing_asset = ImageAsset(id=2, filename="missing.jpg", original_path="missing.jpg")
    db = DbStub([existing_asset, missing_asset])
    fake_vlm = FakeVisionLanguageService()
    fake_faiss = FakeFaissModule()

    monkeypatch.setattr(retrieval_module.settings, "index_dir", tmp_path)
    monkeypatch.setattr(retrieval_module, "vision_language_service", fake_vlm)
    monkeypatch.setattr(retrieval_module, "load_rgb_image", lambda path: {"asset_id": int(path.split(".")[0]) if path[0].isdigit() else 2})
    monkeypatch.setitem(sys.modules, "faiss", fake_faiss)

    result = RetrievalService().rebuild_index(db)

    assert result["indexed"] == 2
    assert result["processed"] == 1
    assert result["skipped"] == 1
    assert fake_vlm.encoded_asset_ids == [2]
    assert missing_asset.clip_vector_path == str(tmp_path / "clip_vectors" / "fake-clip" / "clip_2.npy")
    assert missing_asset.caption == "caption for 2"
    assert loads_json(missing_asset.tags, []) == ["caption", "for", "2"]
    assert loads_json((tmp_path / "fake-clip_image_ids.json").read_text(encoding="utf-8"), []) == [1, 2]
    assert db.committed


def test_rebuild_index_force_clip_reencodes_existing_vectors(monkeypatch, tmp_path):
    existing_vector_path = tmp_path / "old_clip_1.npy"
    np.save(existing_vector_path, np.array([1.0, 0.0], dtype="float32"))
    first_asset = ImageAsset(
        id=1,
        filename="first.jpg",
        original_path="1.jpg",
        clip_vector_path=str(existing_vector_path),
        caption="old caption",
        indexed_at=datetime.utcnow(),
    )
    second_asset = ImageAsset(
        id=2,
        filename="second.jpg",
        original_path="2.jpg",
        clip_vector_path=str(tmp_path / "missing_old_clip_2.npy"),
        caption="old caption",
        indexed_at=datetime.utcnow(),
    )
    db = DbStub([first_asset, second_asset])
    fake_vlm = FakeVisionLanguageService()
    fake_faiss = FakeFaissModule()

    monkeypatch.setattr(retrieval_module.settings, "index_dir", tmp_path)
    monkeypatch.setattr(retrieval_module, "vision_language_service", fake_vlm)
    monkeypatch.setattr(retrieval_module, "load_rgb_image", lambda path: {"asset_id": int(path.split(".")[0])})
    monkeypatch.setitem(sys.modules, "faiss", fake_faiss)

    result = RetrievalService().rebuild_index(db, force_clip=True)

    assert result["indexed"] == 2
    assert result["processed"] == 2
    assert result["skipped"] == 0
    assert fake_vlm.encoded_asset_ids == [1, 2]
    assert first_asset.clip_vector_path == str(tmp_path / "clip_vectors" / "fake-clip" / "clip_1.npy")
    assert second_asset.clip_vector_path == str(tmp_path / "clip_vectors" / "fake-clip" / "clip_2.npy")
    assert first_asset.caption == "old caption"
    assert second_asset.caption == "old caption"
    assert db.committed
