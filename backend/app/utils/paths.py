from pathlib import Path

from app.config import settings


def relative_to_data(path: str | Path) -> str:
    resolved = Path(path).resolve()
    return resolved.relative_to(settings.data_dir.resolve()).as_posix()


def public_data_url(path: str | Path | None) -> str | None:
    if not path:
        return None
    try:
        return f"/data/{relative_to_data(path)}"
    except ValueError:
        return None


def safe_filename(name: str) -> str:
    keep = []
    for char in name:
        if char.isalnum() or char in {".", "-", "_"}:
            keep.append(char)
        else:
            keep.append("_")
    result = "".join(keep).strip("._")
    return result or "image"

