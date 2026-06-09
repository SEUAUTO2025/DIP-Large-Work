from pathlib import Path

import pytest

from app.services.model_service import ModelReadinessError, assert_required_model_dirs, collect_missing_model_dirs


def test_collect_missing_model_dirs_returns_absent_paths(tmp_path: Path):
    present = tmp_path / "present"
    present.mkdir()
    missing = tmp_path / "missing"

    assert collect_missing_model_dirs([present, missing]) == [missing]


def test_assert_required_model_dirs_raises_readiness_error(tmp_path: Path):
    missing = tmp_path / "clip"

    with pytest.raises(ModelReadinessError) as exc:
        assert_required_model_dirs([missing])

    assert "clip" in exc.value.message
    assert exc.value.missing_paths == [missing]

