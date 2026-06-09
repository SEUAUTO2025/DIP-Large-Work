from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def load_rgb_image(path: str | Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def resize_for_processing(image: Image.Image, max_size: int) -> Image.Image:
    copy = image.copy()
    copy.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return copy


def save_thumbnail(image: Image.Image, output_path: str | Path, size: int = 384) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    thumb = image.copy()
    thumb.thumbnail((size, size), Image.Resampling.LANCZOS)
    thumb.save(output, format="JPEG", quality=88)
    return output


def hsv_histogram(image: Image.Image, bins: tuple[int, int, int] = (8, 8, 8)) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256]).astype("float32").flatten()
    total = float(hist.sum())
    if total > 0:
        hist /= total
    return hist


def lbp_histogram(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L"))
    center = gray[1:-1, 1:-1]
    lbp = np.zeros_like(center, dtype=np.uint8)
    offsets = [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (1, 0),
        (1, -1),
        (0, -1),
    ]
    for bit, (dy, dx) in enumerate(offsets):
        neighbor = gray[1 + dy : 1 + dy + center.shape[0], 1 + dx : 1 + dx + center.shape[1]]
        lbp |= ((neighbor >= center).astype(np.uint8) << bit)
    hist = np.bincount(lbp.flatten(), minlength=256).astype("float32")
    total = float(hist.sum())
    if total > 0:
        hist /= total
    return hist


def canny_edges(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L"))
    return cv2.Canny(gray, 100, 200)


def save_edge_image(image: Image.Image, output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    edges = canny_edges(image)
    Image.fromarray(edges).save(output)
    return output


def dominant_colors(image: Image.Image, count: int = 5) -> list[str]:
    small = image.convert("RGB").resize((32, 32))
    pixels = np.asarray(small).reshape(-1, 3)
    unique, counts = np.unique(pixels, axis=0, return_counts=True)
    order = np.argsort(counts)[::-1][:count]
    colors = []
    for rgb in unique[order]:
        r, g, b = [int(channel) for channel in rgb]
        colors.append(f"#{r:02x}{g:02x}{b:02x}")
    return colors


def orb_summary(image: Image.Image) -> dict:
    gray = np.asarray(image.convert("L"))
    orb = cv2.ORB_create(nfeatures=256)
    keypoints = orb.detect(gray, None)
    responses = [kp.response for kp in keypoints]
    return {
        "keypoint_count": len(keypoints),
        "mean_response": float(np.mean(responses)) if responses else 0.0,
    }
