from __future__ import annotations

from pathlib import Path
from typing import Any

from app.config import settings


DELETABLE_PATH_FIELDS = [
    "original_path",
    "thumbnail_path",
    "hsv_hist_path",
    "lbp_hist_path",
    "edge_path",
    "clip_vector_path",
]


def _is_inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def delete_asset_files(asset: Any, allowed_root: Path | None = None) -> list[str]:
    root = allowed_root or settings.data_dir
    deleted: list[str] = []
    for field in DELETABLE_PATH_FIELDS:
        raw_path = getattr(asset, field, None)
        if not raw_path:
            continue
        path = Path(raw_path)
        if not _is_inside(path, root):
            continue
        if path.is_file():
            path.unlink()
            deleted.append(str(path))
    return deleted

