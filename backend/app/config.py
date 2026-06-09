from pathlib import Path

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict
except ModuleNotFoundError:
    class BaseSettings:
        pass

    def SettingsConfigDict(**kwargs):
        return kwargs


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    backend_dir: Path = Path(__file__).resolve().parents[1]
    data_dir: Path = backend_dir / "data"
    upload_dir: Path = data_dir / "uploads"
    thumbnail_dir: Path = data_dir / "thumbnails"
    index_dir: Path = data_dir / "index"
    export_dir: Path = data_dir / "exports"
    coco_dir: Path = data_dir / "coco"
    model_dir: Path = backend_dir / "models"
    clip_model: str = "openai-vit-b-32"
    clip_model_dir: Path | None = None
    blip_model_dir: Path = model_dir / "Salesforce" / "blip-image-captioning-base"
    database_path: Path = backend_dir / "visionvault.db"

    cors_origins: str = "*"
    max_image_size: int = 1024
    thumbnail_size: int = 384
    default_top_k: int = 12

    @property
    def sqlite_url(self) -> str:
        return f"sqlite:///{self.database_path.as_posix()}"

    @property
    def known_clip_models(self) -> dict[str, Path]:
        return {
            "openai-vit-b-32": self.model_dir / "openai" / "clip-vit-base-patch32",
            "clip-vit-base-patch32": self.model_dir / "openai" / "clip-vit-base-patch32",
            "openai/clip-vit-base-patch32": self.model_dir / "openai" / "clip-vit-base-patch32",
            "laion-vit-h-14": self.model_dir / "laion" / "CLIP-ViT-H-14-laion2B-s32B-b79K",
            "clip-vit-h-14-laion2b": self.model_dir / "laion" / "CLIP-ViT-H-14-laion2B-s32B-b79K",
            "laion/CLIP-ViT-H-14-laion2B-s32B-b79K": self.model_dir / "laion" / "CLIP-ViT-H-14-laion2B-s32B-b79K",
            "CLIP-ViT-H-14-laion2B-s32B-b79K": self.model_dir / "laion" / "CLIP-ViT-H-14-laion2B-s32B-b79K",
        }

    def resolve_local_path(self, path: str | Path) -> Path:
        candidate = Path(path)
        if candidate.is_absolute():
            return candidate
        if candidate.parts and candidate.parts[0] == "backend":
            return self.backend_dir.parent / candidate
        return self.backend_dir / candidate

    def resolve_clip_model_dir(
        self,
        clip_model: str | None = None,
        clip_model_dir: str | Path | None = None,
    ) -> Path:
        if clip_model_dir is not None:
            return self.resolve_local_path(clip_model_dir)
        if self.clip_model_dir is not None and clip_model is None:
            return self.resolve_local_path(self.clip_model_dir)
        selected = clip_model or self.clip_model
        if selected in self.known_clip_models:
            return self.known_clip_models[selected]
        selected_path = Path(selected)
        if selected_path.is_absolute() or len(selected_path.parts) > 1:
            return self.resolve_local_path(selected_path)
        raise ValueError(f"Unknown CLIP model: {selected}")

    @property
    def active_clip_model_dir(self) -> Path:
        return self.resolve_clip_model_dir()

    @property
    def active_blip_model_dir(self) -> Path:
        return self.resolve_local_path(self.blip_model_dir)

    @property
    def required_model_dirs(self) -> list[Path]:
        return [self.active_clip_model_dir, self.active_blip_model_dir]

    def ensure_directories(self) -> None:
        for directory in [
            self.data_dir,
            self.upload_dir,
            self.thumbnail_dir,
            self.index_dir,
            self.export_dir,
            self.coco_dir,
            self.model_dir,
        ]:
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
