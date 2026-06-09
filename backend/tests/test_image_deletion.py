from pathlib import Path
from types import SimpleNamespace

from app.services.image_deletion import delete_asset_files


def test_delete_asset_files_removes_known_file_paths(tmp_path: Path):
    paths = {
        "original_path": tmp_path / "uploads" / "image.jpg",
        "thumbnail_path": tmp_path / "thumbnails" / "image.jpg",
        "hsv_hist_path": tmp_path / "index" / "image_hsv.npy",
        "lbp_hist_path": tmp_path / "index" / "image_lbp.npy",
        "edge_path": tmp_path / "index" / "image_edge.png",
        "clip_vector_path": tmp_path / "index" / "clip_1.npy",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("data", encoding="utf-8")
    asset = SimpleNamespace(**{name: str(path) for name, path in paths.items()})

    deleted = delete_asset_files(asset, allowed_root=tmp_path)

    assert sorted(deleted) == sorted(str(path) for path in paths.values())
    assert all(not path.exists() for path in paths.values())


def test_delete_asset_files_ignores_paths_outside_allowed_root(tmp_path: Path):
    outside = tmp_path.parent / "outside-file.txt"
    outside.write_text("keep", encoding="utf-8")
    asset = SimpleNamespace(
        original_path=str(outside),
        thumbnail_path=None,
        hsv_hist_path=None,
        lbp_hist_path=None,
        edge_path=None,
        clip_vector_path=None,
    )

    deleted = delete_asset_files(asset, allowed_root=tmp_path)

    assert deleted == []
    assert outside.exists()
    outside.unlink()

