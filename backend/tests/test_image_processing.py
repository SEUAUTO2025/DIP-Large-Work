from pathlib import Path

from PIL import Image

from app.services.image_processing import canny_edges, dominant_colors, hsv_histogram, lbp_histogram, save_thumbnail


def test_hsv_histogram_is_normalized():
    image = Image.new("RGB", (32, 32), (0, 0, 255))

    hist = hsv_histogram(image)

    assert hist.shape == (512,)
    assert abs(float(hist.sum()) - 1.0) < 1e-6


def test_lbp_histogram_is_normalized():
    image = Image.new("RGB", (32, 32), (127, 127, 127))

    hist = lbp_histogram(image)

    assert hist.shape == (256,)
    assert abs(float(hist.sum()) - 1.0) < 1e-6


def test_save_thumbnail_writes_bounded_image(tmp_path: Path):
    source = Image.new("RGB", (1600, 800), (255, 0, 0))
    output = tmp_path / "thumb.jpg"

    save_thumbnail(source, output, size=256)

    thumb = Image.open(output)
    assert max(thumb.size) == 256


def test_dominant_colors_returns_hex_values():
    image = Image.new("RGB", (16, 16), (10, 20, 30))

    colors = dominant_colors(image, count=3)

    assert colors[0] == "#0a141e"


def test_canny_edges_returns_2d_array():
    image = Image.new("RGB", (32, 32), (255, 255, 255))

    edges = canny_edges(image)

    assert edges.shape == (32, 32)

