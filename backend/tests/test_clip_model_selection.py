from pathlib import Path

from app.config import Settings


def test_resolve_clip_model_dir_accepts_named_laion_model():
    settings = Settings()

    resolved = settings.resolve_clip_model_dir(clip_model="laion-vit-h-14")

    assert resolved.name == "CLIP-ViT-H-14-laion2B-s32B-b79K"
    assert resolved.parent.name == "laion"


def test_resolve_clip_model_dir_prefers_explicit_path(tmp_path: Path):
    settings = Settings()
    explicit = tmp_path / "custom-clip"

    assert settings.resolve_clip_model_dir(clip_model="laion-vit-h-14", clip_model_dir=explicit) == explicit

