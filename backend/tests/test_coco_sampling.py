import importlib.util
import sys
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "import_coco_subset.py"
sys.path.insert(0, str(SCRIPT_PATH.parent))
spec = importlib.util.spec_from_file_location("import_coco_subset", SCRIPT_PATH)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)


def test_sample_images_is_reproducible_for_same_seed():
    images = [{"id": item_id, "file_name": f"{item_id}.jpg"} for item_id in range(100)]

    first = module.sample_images(images, limit=10, seed=20260601)
    second = module.sample_images(images, limit=10, seed=20260601)

    assert first == second


def test_sample_images_changes_with_different_seed():
    images = [{"id": item_id, "file_name": f"{item_id}.jpg"} for item_id in range(100)]

    first = module.sample_images(images, limit=10, seed=20260601)
    second = module.sample_images(images, limit=10, seed=7)

    assert first != second


def test_sample_images_returns_sorted_sample():
    images = [{"id": item_id, "file_name": f"{item_id}.jpg"} for item_id in reversed(range(100))]

    sample = module.sample_images(images, limit=10, seed=20260601)

    ids = [item["id"] for item in sample]
    assert ids == sorted(ids)
