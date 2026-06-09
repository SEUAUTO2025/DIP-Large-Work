import pytest

from app.models import ImageAsset
from app.services.experiment_service import ensure_coco_experiment_ready


class QueryStub:
    def __init__(self, count_value: int):
        self.count_value = count_value

    def filter(self, *_args, **_kwargs):
        return self

    def count(self):
        return self.count_value


class DbStub:
    def __init__(self, counts: list[int]):
        self.counts = counts

    def query(self, _model):
        return QueryStub(self.counts.pop(0))


def test_coco_experiment_requires_imported_images():
    db = DbStub([0])

    with pytest.raises(RuntimeError, match="No COCO images imported"):
        ensure_coco_experiment_ready(db)


def test_coco_experiment_requires_indexed_images():
    db = DbStub([300, 0])

    with pytest.raises(RuntimeError, match="not indexed"):
        ensure_coco_experiment_ready(db)


def test_coco_experiment_ready_when_imported_and_indexed():
    db = DbStub([300, 300])

    ensure_coco_experiment_ready(db)
