from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from app.config import settings


@dataclass
class ModelReadinessError(Exception):
    missing_paths: list[Path]

    @property
    def message(self) -> str:
        joined = ", ".join(str(path) for path in self.missing_paths)
        return f"Missing local model weights: {joined}"

    def to_payload(self) -> dict:
        return {
            "code": "MODEL_WEIGHTS_MISSING",
            "message": self.message,
            "missing_paths": [str(path) for path in self.missing_paths],
        }


def collect_missing_model_dirs(paths: Iterable[Path]) -> list[Path]:
    return [Path(path) for path in paths if not Path(path).exists()]


def assert_required_model_dirs(paths: Iterable[Path]) -> None:
    missing = collect_missing_model_dirs(paths)
    if missing:
        raise ModelReadinessError(missing)


class VisionLanguageService:
    def __init__(self) -> None:
        self._clip_model = None
        self._clip_processor = None
        self._clip_model_dir: Path | None = None
        self._blip_model = None
        self._blip_processor = None
        self._device = None

    @property
    def clip_model_dir(self) -> Path:
        return self._clip_model_dir or settings.active_clip_model_dir

    def configure_clip_model(self, clip_model: str | None = None, clip_model_dir: str | Path | None = None) -> Path:
        resolved = settings.resolve_clip_model_dir(clip_model=clip_model, clip_model_dir=clip_model_dir)
        if self._clip_model_dir != resolved:
            self._clip_model = None
            self._clip_processor = None
            self._clip_model_dir = resolved
        return resolved

    def readiness(self) -> dict:
        missing = collect_missing_model_dirs([self.clip_model_dir, settings.active_blip_model_dir])
        return {
            "ready": not missing,
            "clip_model_dir": str(self.clip_model_dir),
            "clip_model_key": self.clip_model_storage_key(),
            "clip_embedding_dim": self.expected_clip_dimension(),
            "blip_model_dir": str(settings.active_blip_model_dir),
            "missing_paths": [str(path) for path in missing],
        }

    def ensure_ready(self) -> None:
        assert_required_model_dirs([self.clip_model_dir, settings.active_blip_model_dir])

    def expected_clip_dimension(self) -> int | None:
        config_path = self.clip_model_dir / "config.json"
        if not config_path.exists():
            return None
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        projection_dim = payload.get("projection_dim")
        return int(projection_dim) if projection_dim is not None else None

    def clip_model_storage_key(self) -> str:
        name = self.clip_model_dir.name
        return re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-") or "clip"

    def _load_clip(self) -> None:
        self.ensure_ready()
        if self._clip_model is not None:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._clip_processor = CLIPProcessor.from_pretrained(str(self.clip_model_dir), local_files_only=True)
        self._clip_model = CLIPModel.from_pretrained(str(self.clip_model_dir), local_files_only=True)
        self._clip_model.to(self._device)
        self._clip_model.eval()

    def _load_blip(self) -> None:
        self.ensure_ready()
        if self._blip_model is not None:
            return
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor

        if self._device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._blip_processor = BlipProcessor.from_pretrained(str(settings.active_blip_model_dir), local_files_only=True)
        self._blip_model = BlipForConditionalGeneration.from_pretrained(str(settings.active_blip_model_dir), local_files_only=True)
        self._blip_model.to(self._device)
        self._blip_model.eval()

    def encode_image(self, image: Image.Image) -> np.ndarray:
        import torch

        self._load_clip()
        rgb = image.convert("RGB")
        inputs = self._clip_processor(images=rgb, return_tensors="pt").to(self._device)
        with torch.no_grad():
            features = self._clip_model.get_image_features(**inputs)
        vector = features.detach().cpu().numpy()[0].astype("float32")
        return vector / max(float(np.linalg.norm(vector)), 1e-12)

    def encode_text(self, text: str) -> np.ndarray:
        import torch

        self._load_clip()
        inputs = self._clip_processor(text=[text], return_tensors="pt", padding=True, truncation=True).to(self._device)
        with torch.no_grad():
            features = self._clip_model.get_text_features(**inputs)
        vector = features.detach().cpu().numpy()[0].astype("float32")
        return vector / max(float(np.linalg.norm(vector)), 1e-12)

    def caption_image(self, image: Image.Image) -> str:
        import torch

        self._load_blip()
        inputs = self._blip_processor(images=image.convert("RGB"), return_tensors="pt").to(self._device)
        with torch.no_grad():
            output = self._blip_model.generate(**inputs, max_new_tokens=32)
        return self._blip_processor.decode(output[0], skip_special_tokens=True).strip()


vision_language_service = VisionLanguageService()
