from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import textwrap
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


PALETTE = {
    "blue_dark": "#484878",
    "blue_mid": "#7884B4",
    "blue_soft": "#B4C0E4",
    "pink": "#E4CCD8",
    "rose": "#F0C0CC",
    "neutral_light": "#D8D8D8",
    "neutral_mid": "#A8A8A8",
    "neutral_dark": "#606060",
    "black": "#272727",
    "green": "#2E9E44",
    "red": "#E53935",
    "teal": "#42949E",
}
METHOD_COLORS = [PALETTE["blue_dark"], PALETTE["blue_mid"], PALETTE["blue_soft"], PALETTE["pink"]]
RANK_BINS = [
    ("1", 1, 1),
    ("2-5", 2, 5),
    ("6-10", 6, 10),
    ("11-50", 11, 50),
    ("51-100", 51, 100),
    ("101-500", 101, 500),
    ("501-1000", 501, 1000),
    (">1000", 1001, math.inf),
]


@dataclass
class GraphPaths:
    root: Path
    graph_dir: Path
    cache_dir: Path
    report_dir: Path
    coco_dir: Path
    captions_path: Path
    instances_path: Path


def build_paths(graph_dir: Path) -> GraphPaths:
    coco_dir = BACKEND_DIR / "data" / "coco"
    return GraphPaths(
        root=PROJECT_ROOT,
        graph_dir=graph_dir,
        cache_dir=graph_dir / "cache",
        report_dir=graph_dir / "reports",
        coco_dir=coco_dir,
        captions_path=coco_dir / "annotations" / "captions_val2017.json",
        instances_path=coco_dir / "annotations" / "instances_val2017.json",
    )


def ensure_dirs(paths: GraphPaths) -> None:
    paths.graph_dir.mkdir(parents=True, exist_ok=True)
    paths.cache_dir.mkdir(parents=True, exist_ok=True)
    paths.report_dir.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def apply_publication_style(font_size: float = 7.0) -> None:
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.size"] = font_size
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.linewidth"] = 0.7
    plt.rcParams["legend.frameon"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"


def save_figure(fig: Any, base_path: Path, formats: list[str], dpi: int = 450) -> list[str]:
    import matplotlib.pyplot as plt

    base_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.7)
    saved = []
    for fmt in formats:
        output = base_path.with_suffix(f".{fmt}")
        kwargs = {"bbox_inches": "tight"}
        if fmt.lower() in {"png", "tif", "tiff", "jpg", "jpeg"}:
            kwargs["dpi"] = dpi
        fig.savefig(output, **kwargs)
        saved.append(str(output))
    plt.close(fig)
    return saved


def add_panel_label(ax: Any, label: str) -> None:
    ax.text(
        -0.08,
        1.03,
        label,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
        color=PALETTE["black"],
    )


def assign_caption_length_group(length: int) -> str:
    if length <= 6:
        return "short"
    if length <= 12:
        return "medium"
    return "long"


def assign_complexity_group(num_categories: int) -> str:
    if num_categories <= 2:
        return "simple"
    if num_categories <= 5:
        return "medium"
    return "complex"


def compute_recall_at_k_values(ranks: list[int] | np.ndarray, k_values: list[int]) -> dict[str, float]:
    rank_array = np.asarray(ranks, dtype=np.int64)
    if rank_array.size == 0:
        return {f"R@{k}": 0.0 for k in k_values}
    return {f"R@{k}": float(np.mean(rank_array <= k)) for k in k_values}


def suggest_failure_type(caption: str) -> str:
    text = caption.lower()
    count_terms = {"two", "three", "four", "five", "several", "many", "multiple", "couple"}
    relation_terms = {"behind", "next to", "under", "on top of", "beside", "between", "near", "above", "below"}
    color_terms = {"red", "blue", "green", "black", "white", "yellow", "brown", "orange", "purple", "pink"}
    tokens = set(text.replace(",", " ").replace(".", " ").split())
    if tokens & count_terms:
        return "counting_failure"
    if any(term in text for term in relation_terms):
        return "relation_failure"
    if tokens & color_terms:
        return "attribute_failure"
    if len(tokens) <= 5:
        return "overly_generic_caption"
    return "similar_scene_wrong_instance"


def load_instance_meta(instances_path: Path) -> dict[int, dict[str, Any]]:
    payload = load_json(instances_path)
    category_names = {int(cat["id"]): cat["name"] for cat in payload.get("categories", [])}
    categories_by_image: dict[int, set[str]] = defaultdict(set)
    instances_by_image: dict[int, int] = defaultdict(int)
    for ann in payload.get("annotations", []):
        image_id = int(ann["image_id"])
        category = category_names.get(int(ann["category_id"]))
        if category:
            categories_by_image[image_id].add(category)
        instances_by_image[image_id] += 1
    return {
        image_id: {
            "categories": sorted(categories),
            "num_instances": int(instances_by_image.get(image_id, 0)),
            "num_categories": len(categories),
        }
        for image_id, categories in categories_by_image.items()
    }


def load_indexed_image_meta(instance_meta: dict[int, dict[str, Any]], limit: int = 0) -> tuple[list[dict], np.ndarray]:
    from app.database import SessionLocal
    from app.models import ImageAsset

    db = SessionLocal()
    try:
        assets = (
            db.query(ImageAsset)
            .filter(ImageAsset.source_dataset == "coco2017_val")
            .filter(ImageAsset.clip_vector_path.isnot(None))
            .all()
        )
        assets = sorted(assets, key=lambda asset: int(asset.source_id or 0))
        if limit and limit > 0:
            assets = assets[:limit]
        image_meta = []
        vectors = []
        for column_index, asset in enumerate(assets):
            vector_path = Path(asset.clip_vector_path or "")
            if not vector_path.exists():
                continue
            image_id = int(asset.source_id)
            vector = np.load(vector_path).astype("float32")
            norm = float(np.linalg.norm(vector))
            if norm > 0:
                vector = vector / norm
            meta = instance_meta.get(image_id, {"categories": [], "num_instances": 0, "num_categories": 0})
            image_meta.append(
                {
                    "image_index": len(image_meta),
                    "asset_id": int(asset.id),
                    "image_id": image_id,
                    "file_name": asset.filename,
                    "image_path": asset.original_path,
                    "width": asset.width,
                    "height": asset.height,
                    "categories": meta["categories"],
                    "num_instances": int(meta["num_instances"]),
                    "num_categories": int(meta["num_categories"]),
                    "clip_vector_path": str(vector_path),
                }
            )
            vectors.append(vector)
        if not vectors:
            raise RuntimeError("No indexed COCO image vectors found. Run: cd backend; python scripts/build_index.py")
        return image_meta, np.vstack(vectors).astype("float32")
    finally:
        db.close()


def load_caption_meta(captions_path: Path, image_meta: list[dict], max_captions_per_image: int) -> list[dict]:
    payload = load_json(captions_path)
    image_by_id = {int(item["image_id"]): item for item in image_meta}
    grouped: dict[int, list[dict]] = defaultdict(list)
    for ann in payload.get("annotations", []):
        image_id = int(ann["image_id"])
        if image_id not in image_by_id:
            continue
        if len(grouped[image_id]) >= max_captions_per_image:
            continue
        grouped[image_id].append(ann)

    caption_meta = []
    for item in image_meta:
        image_id = int(item["image_id"])
        for caption_index, ann in enumerate(grouped.get(image_id, [])):
            caption_meta.append(
                {
                    "caption_row": len(caption_meta),
                    "caption_id": int(ann["id"]),
                    "image_id": image_id,
                    "file_name": item["file_name"],
                    "caption": str(ann["caption"]),
                    "caption_index_in_image": caption_index,
                }
            )
    if not caption_meta:
        raise RuntimeError("No COCO captions matched the indexed image set.")
    return caption_meta


def load_or_encode_text_embeddings(
    caption_meta: list[dict],
    cache_path: Path,
    batch_size: int,
    rebuild_cache: bool,
) -> np.ndarray:
    if cache_path.exists() and not rebuild_cache:
        embeddings = np.load(cache_path)
        if embeddings.shape[0] == len(caption_meta):
            return embeddings.astype("float32")

    import torch
    from app.services.model_service import vision_language_service

    vision_language_service._load_clip()
    processor = vision_language_service._clip_processor
    model = vision_language_service._clip_model
    device = vision_language_service._device
    captions = [item["caption"] for item in caption_meta]
    batches = []
    for start in range(0, len(captions), batch_size):
        batch = captions[start : start + batch_size]
        inputs = processor(text=batch, return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            features = model.get_text_features(**inputs)
        array = features.detach().cpu().numpy().astype("float32")
        norms = np.linalg.norm(array, axis=1, keepdims=True)
        array = array / np.maximum(norms, 1e-12)
        batches.append(array)
        print(f"encoded captions {min(start + batch_size, len(captions))}/{len(captions)}")
    embeddings = np.vstack(batches).astype("float32")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, embeddings)
    return embeddings


def load_or_compute_similarity(
    text_embeddings: np.ndarray,
    image_embeddings: np.ndarray,
    cache_path: Path,
    chunk_size: int,
    rebuild_cache: bool,
) -> np.ndarray:
    expected_shape = (text_embeddings.shape[0], image_embeddings.shape[0])
    if cache_path.exists() and not rebuild_cache:
        existing = np.load(cache_path, mmap_mode="r")
        if existing.shape == expected_shape:
            return existing

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    similarity = np.lib.format.open_memmap(cache_path, mode="w+", dtype="float32", shape=expected_shape)
    for start in range(0, text_embeddings.shape[0], chunk_size):
        end = min(start + chunk_size, text_embeddings.shape[0])
        similarity[start:end] = text_embeddings[start:end] @ image_embeddings.T
        similarity.flush()
        print(f"computed similarity rows {end}/{text_embeddings.shape[0]}")
    return np.load(cache_path, mmap_mode="r")


def compute_retrieval_ranks(
    similarity: np.ndarray,
    caption_meta: list[dict],
    image_meta: list[dict],
    output_csv: Path,
    chunk_size: int,
    rebuild_cache: bool,
):
    import pandas as pd

    if output_csv.exists() and not rebuild_cache:
        df = pd.read_csv(output_csv)
        if len(df) == len(caption_meta):
            return df

    image_id_to_index = {int(item["image_id"]): int(item["image_index"]) for item in image_meta}
    rows = []
    for start in range(0, len(caption_meta), chunk_size):
        end = min(start + chunk_size, len(caption_meta))
        scores = np.asarray(similarity[start:end])
        top1_indices = np.argmax(scores, axis=1)
        for offset, top1_index in enumerate(top1_indices):
            row_index = start + offset
            caption = caption_meta[row_index]
            gt_index = image_id_to_index[int(caption["image_id"])]
            row_scores = scores[offset]
            gt_score = float(row_scores[gt_index])
            rank = int(np.sum(row_scores > gt_score) + 1)
            top1 = image_meta[int(top1_index)]
            rows.append(
                {
                    "caption_row": row_index,
                    "caption_id": int(caption["caption_id"]),
                    "image_id": int(caption["image_id"]),
                    "file_name": caption["file_name"],
                    "caption": caption["caption"],
                    "caption_index_in_image": int(caption["caption_index_in_image"]),
                    "rank": rank,
                    "top1_image_id": int(top1["image_id"]),
                    "top1_file_name": top1["file_name"],
                    "top1_score": float(row_scores[int(top1_index)]),
                    "gt_score": gt_score,
                    "caption_length": len(caption["caption"].lower().split()),
                }
            )
        print(f"computed ranks {end}/{len(caption_meta)}")

    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8")
    return df


def choose_cases(rank_df: Any, mode: str, n_cases: int, seed: int) -> Any:
    if mode == "best":
        candidates = rank_df[rank_df["rank"] <= 3].sort_values(["rank", "caption_length"])
    elif mode == "medium":
        candidates = rank_df[(rank_df["rank"] >= 10) & (rank_df["rank"] <= 50)].sort_values("rank")
    elif mode == "failure":
        candidates = rank_df[rank_df["rank"] > 500].sort_values("rank", ascending=False)
    else:
        candidates = rank_df
    if len(candidates) < n_cases:
        candidates = rank_df.sort_values("rank", ascending=(mode != "failure"))
    return candidates.sample(n=min(n_cases, len(candidates)), random_state=seed) if len(candidates) else candidates


def export_topk_cases(
    similarity: np.ndarray,
    cases_df: Any,
    image_meta: list[dict],
    output_csv: Path,
    k: int,
) -> None:
    rows = []
    for _, case in cases_df.iterrows():
        scores = np.asarray(similarity[int(case["caption_row"])])
        top_indices = np.argsort(-scores, kind="mergesort")[:k]
        for rank_position, image_index in enumerate(top_indices, start=1):
            image = image_meta[int(image_index)]
            rows.append(
                {
                    "caption_id": int(case["caption_id"]),
                    "caption": case["caption"],
                    "gt_image_id": int(case["image_id"]),
                    "gt_rank": int(case["rank"]),
                    "topk_position": rank_position,
                    "retrieved_image_id": int(image["image_id"]),
                    "retrieved_file_name": image["file_name"],
                    "score": float(scores[int(image_index)]),
                    "is_gt": int(int(image["image_id"]) == int(case["image_id"])),
                }
            )
    write_csv(output_csv, rows)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def open_image(path: str, size: tuple[int, int] = (260, 260)) -> Any:
    from PIL import Image, ImageOps

    image = Image.open(path).convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "white")
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return ImageOps.expand(canvas, border=1, fill="#D8D8D8")


def plot_topk_retrieval_grid(
    similarity: np.ndarray,
    rank_df: Any,
    image_meta: list[dict],
    output_base: Path,
    report_csv: Path,
    mode: str,
    k: int,
    n_cases: int,
    seed: int,
    formats: list[str],
) -> None:
    import matplotlib.pyplot as plt

    cases = choose_cases(rank_df, mode=mode, n_cases=n_cases, seed=seed)
    if len(cases) == 0:
        return
    export_topk_cases(similarity, cases, image_meta, report_csv, k)
    fig, axes = plt.subplots(
        len(cases),
        k + 1,
        figsize=(7.2, max(1.25, 1.25 * len(cases))),
        gridspec_kw={"width_ratios": [2.5] + [1] * k},
    )
    if len(cases) == 1:
        axes = np.expand_dims(axes, axis=0)
    for row_idx, (_, case) in enumerate(cases.iterrows()):
        text_ax = axes[row_idx, 0]
        text_ax.axis("off")
        caption = textwrap.fill(str(case["caption"]), width=44)
        text_ax.text(
            0,
            0.5,
            f"caption_id={int(case['caption_id'])}\nrank={int(case['rank'])}\n{caption}",
            ha="left",
            va="center",
            fontsize=6.3,
            color=PALETTE["black"],
        )
        scores = np.asarray(similarity[int(case["caption_row"])])
        top_indices = np.argsort(-scores, kind="mergesort")[:k]
        for col_idx, image_index in enumerate(top_indices, start=1):
            ax = axes[row_idx, col_idx]
            image = image_meta[int(image_index)]
            ax.imshow(open_image(image["image_path"]))
            ax.set_xticks([])
            ax.set_yticks([])
            is_gt = int(image["image_id"]) == int(case["image_id"])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(1.4 if is_gt else 0.6)
                spine.set_edgecolor(PALETTE["green"] if is_gt else PALETTE["neutral_light"])
            title = f"#{col_idx} {'GT' if is_gt else ''}\n{image['image_id']}\n{scores[int(image_index)]:.3f}"
            ax.set_title(title, fontsize=5.5, color=PALETTE["green"] if is_gt else PALETTE["black"])
    fig.suptitle(f"Top-{k} retrieval examples ({mode})", fontsize=8, y=1.0)
    save_figure(fig, output_base, formats=formats, dpi=450)


def compute_five_caption_rank_stats(rank_df: Any) -> Any:
    grouped = rank_df.groupby("image_id")["rank"].agg(["count", "mean", "std", "min", "max", "median"]).reset_index()
    grouped = grouped.rename(
        columns={
            "count": "caption_count",
            "mean": "mean_rank",
            "std": "rank_std",
            "min": "min_rank",
            "max": "max_rank",
            "median": "median_rank",
        }
    )
    grouped["rank_std"] = grouped["rank_std"].fillna(0.0)
    return grouped


def plot_five_caption_figures(stats_df: Any, graph_dir: Path, report_dir: Path, model_tag: str, formats: list[str]) -> None:
    import matplotlib.pyplot as plt

    stats_path = report_dir / f"fig2_5caption_stats_{model_tag}.csv"
    stats_df.to_csv(stats_path, index=False, encoding="utf-8")
    selected = stats_df.sort_values("rank_std", ascending=False).head(min(30, len(stats_df)))
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    x = np.arange(len(selected))
    ax.errorbar(x, selected["mean_rank"], yerr=selected["rank_std"], fmt="o", ms=3, lw=0.8, color=PALETTE["blue_dark"], ecolor=PALETTE["blue_soft"])
    ax.set_yscale("log")
    ax.set_xlabel("Image sample")
    ax.set_ylabel("Mean rank (log)")
    ax.set_title("Five-caption retrieval consistency")
    save_figure(fig, graph_dir / f"fig2_5caption_rank_errorbar_{model_tag}", formats=formats)

    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ax.scatter(stats_df["mean_rank"], stats_df["rank_std"], s=8, alpha=0.45, color=PALETTE["blue_mid"], edgecolors="none")
    ax.set_xscale("log")
    if float(stats_df["rank_std"].max()) > 0:
        ax.set_yscale("log")
    ax.set_xlabel("Mean rank across captions")
    ax.set_ylabel("Rank std across captions")
    ax.set_title("Caption sensitivity per image")
    save_figure(fig, graph_dir / f"fig2_5caption_mean_std_scatter_{model_tag}", formats=formats)


def compute_rank_bins(rank_df: Any) -> list[dict]:
    total = max(len(rank_df), 1)
    rows = []
    for label, low, high in RANK_BINS:
        if math.isinf(high):
            mask = rank_df["rank"] >= low
        else:
            mask = (rank_df["rank"] >= low) & (rank_df["rank"] <= high)
        count = int(mask.sum())
        rows.append({"rank_bin": label, "count": count, "ratio": count / total})
    return rows


def plot_rank_distribution(rank_df: Any, graph_dir: Path, report_dir: Path, model_tag: str, formats: list[str]) -> None:
    import matplotlib.pyplot as plt

    rows = compute_rank_bins(rank_df)
    write_csv(report_dir / f"fig3_rank_distribution_{model_tag}.csv", rows)
    labels = [row["rank_bin"] for row in rows]
    ratios = [row["ratio"] for row in rows]
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    ax.bar(labels, ratios, color=PALETTE["blue_mid"], edgecolor=PALETTE["black"], linewidth=0.45)
    ax.set_ylabel("Fraction of captions")
    ax.set_xlabel("Ground-truth rank bin")
    ax.set_title("Rank distribution")
    ax.tick_params(axis="x", rotation=30)
    save_figure(fig, graph_dir / f"fig3_rank_hist_{model_tag}", formats=formats)


def plot_rank_cdf(rank_dfs_by_model: dict[str, Any], graph_dir: Path, formats: list[str]) -> None:
    import matplotlib.pyplot as plt

    k_values = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for idx, (model, df) in enumerate(rank_dfs_by_model.items()):
        recall = [float((df["rank"] <= k).mean()) for k in k_values]
        ax.plot(k_values, recall, marker="o", ms=3, lw=1.2, color=METHOD_COLORS[idx % len(METHOD_COLORS)], label=model)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("K")
    ax.set_ylabel("P(rank <= K)")
    ax.set_title("Rank CDF")
    ax.legend(loc="lower right")
    save_figure(fig, graph_dir / "fig3_rank_cdf_compare", formats=formats)


def compute_retrieval_metrics(rank_df: Any, model_tag: str) -> dict:
    ranks = rank_df["rank"].to_numpy(dtype=np.int64)
    metrics = {"model": model_tag}
    metrics.update(compute_recall_at_k_values(ranks, [1, 2, 5, 10, 20, 50, 100]))
    metrics["MeanRank"] = float(np.mean(ranks)) if ranks.size else 0.0
    metrics["MedianRank"] = float(np.median(ranks)) if ranks.size else 0.0
    metrics["MRR"] = float(np.mean(1.0 / ranks)) if ranks.size else 0.0
    metrics["num_captions"] = int(ranks.size)
    return metrics


def plot_recall_at_k(rank_dfs_by_model: dict[str, Any], graph_dir: Path, report_dir: Path, formats: list[str]) -> None:
    import matplotlib.pyplot as plt

    k_values = [1, 2, 5, 10, 20, 50, 100]
    metric_rows = [compute_retrieval_metrics(df, model) for model, df in rank_dfs_by_model.items()]
    write_csv(report_dir / "fig4_retrieval_metrics.csv", metric_rows)
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for idx, (model, df) in enumerate(rank_dfs_by_model.items()):
        recall = [float((df["rank"] <= k).mean()) for k in k_values]
        ax.plot(k_values, recall, marker="o", ms=3, lw=1.25, color=METHOD_COLORS[idx % len(METHOD_COLORS)], label=model)
    ax.set_xscale("log")
    ax.set_xticks(k_values)
    ax.get_xaxis().set_major_formatter(lambda value, _pos: f"{int(value)}")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("K")
    ax.set_ylabel("Recall@K")
    ax.set_title("Caption-to-image retrieval")
    ax.legend(loc="lower right")
    save_figure(fig, graph_dir / "fig4_recall_at_k_curve", formats=formats)


def add_caption_length_columns(rank_df: Any) -> Any:
    df = rank_df.copy()
    df["caption_length"] = df["caption"].fillna("").map(lambda text: len(str(text).lower().split()))
    df["caption_length_group"] = df["caption_length"].map(assign_caption_length_group)
    df["log10_rank"] = np.log10(df["rank"].astype(float))
    return df


def compute_group_metrics(df: Any, group_col: str) -> Any:
    import pandas as pd

    rows = []
    for group, group_df in df.groupby(group_col):
        metrics = compute_retrieval_metrics(group_df, str(group))
        rows.append(
            {
                group_col: group,
                "num_captions": metrics["num_captions"],
                "R@1": metrics["R@1"],
                "R@5": metrics["R@5"],
                "R@10": metrics["R@10"],
                "MeanRank": metrics["MeanRank"],
                "MedianRank": metrics["MedianRank"],
                "MRR": metrics["MRR"],
            }
        )
    return pd.DataFrame(rows)


def plot_caption_length_figures(rank_df: Any, graph_dir: Path, report_dir: Path, model_tag: str, formats: list[str], seed: int) -> Any:
    import matplotlib.pyplot as plt

    df = add_caption_length_columns(rank_df)
    group_metrics = compute_group_metrics(df, "caption_length_group")
    group_metrics.to_csv(report_dir / f"fig5_caption_length_group_metrics_{model_tag}.csv", index=False, encoding="utf-8")

    order = ["short", "medium", "long"]
    data = [df[df["caption_length_group"] == group]["log10_rank"].to_numpy() for group in order]
    fig, ax = plt.subplots(figsize=(3.8, 3.0))
    boxplot_kwargs = {
        "patch_artist": True,
        "boxprops": {"facecolor": PALETTE["blue_soft"], "linewidth": 0.7},
        "medianprops": {"color": PALETTE["red"], "linewidth": 1.0},
    }
    try:
        ax.boxplot(data, tick_labels=order, **boxplot_kwargs)
    except TypeError:
        ax.boxplot(data, labels=order, **boxplot_kwargs)
    ax.set_xlabel("Caption length group")
    ax.set_ylabel("log10(rank)")
    ax.set_title("Caption length vs difficulty")
    save_figure(fig, graph_dir / f"fig5_caption_length_boxplot_{model_tag}", formats=formats)

    sample = df.sample(n=min(5000, len(df)), random_state=seed) if len(df) > 5000 else df
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.scatter(sample["caption_length"], sample["log10_rank"], s=5, alpha=0.25, color=PALETTE["blue_mid"], edgecolors="none")
    line = df.groupby("caption_length")["log10_rank"].mean().reset_index()
    ax.plot(line["caption_length"], line["log10_rank"], color=PALETTE["red"], lw=1.2)
    ax.set_xlabel("Caption length (words)")
    ax.set_ylabel("log10(rank)")
    ax.set_title("Caption length trend")
    save_figure(fig, graph_dir / f"fig5_caption_length_scatter_{model_tag}", formats=formats)
    return df


def merge_image_complexity(rank_df: Any, image_meta: list[dict]) -> Any:
    import pandas as pd

    meta_df = pd.DataFrame(
        [
            {
                "image_id": int(item["image_id"]),
                "num_instances": int(item["num_instances"]),
                "num_categories": int(item["num_categories"]),
            }
            for item in image_meta
        ]
    )
    df = rank_df.merge(meta_df, on="image_id", how="left")
    df["num_instances"] = df["num_instances"].fillna(0).astype(int)
    df["num_categories"] = df["num_categories"].fillna(0).astype(int)
    df["complexity_group"] = df["num_categories"].map(assign_complexity_group)
    return df


def plot_complexity_figures(rank_df: Any, image_meta: list[dict], graph_dir: Path, report_dir: Path, model_tag: str, formats: list[str]) -> Any:
    import matplotlib.pyplot as plt

    df = merge_image_complexity(rank_df, image_meta)
    metrics_df = compute_group_metrics(df, "complexity_group")
    order = ["simple", "medium", "complex"]
    metrics_df["complexity_group"] = metrics_df["complexity_group"].astype(str)
    metrics_df = metrics_df.set_index("complexity_group").reindex(order).dropna().reset_index()
    metrics_df.to_csv(report_dir / f"fig6_complexity_group_metrics_{model_tag}.csv", index=False, encoding="utf-8")

    x = np.arange(len(metrics_df))
    width = 0.24
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for offset, metric, color in [(-width, "R@1", PALETTE["blue_dark"]), (0, "R@5", PALETTE["blue_mid"]), (width, "R@10", PALETTE["blue_soft"])]:
        ax.bar(x + offset, metrics_df[metric], width=width, label=metric, color=color, edgecolor=PALETTE["black"], linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df["complexity_group"])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Recall")
    ax.set_title("Recall by image complexity")
    ax.legend()
    save_figure(fig, graph_dir / f"fig6_complexity_recall_{model_tag}", formats=formats)

    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ax.bar(x - width / 2, metrics_df["MeanRank"], width=width, color=PALETTE["pink"], edgecolor=PALETTE["black"], linewidth=0.4, label="Mean")
    ax.bar(x + width / 2, metrics_df["MedianRank"], width=width, color=PALETTE["rose"], edgecolor=PALETTE["black"], linewidth=0.4, label="Median")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df["complexity_group"])
    ax.set_yscale("log")
    ax.set_ylabel("Rank (log)")
    ax.set_title("Rank by image complexity")
    ax.legend()
    save_figure(fig, graph_dir / f"fig6_complexity_rank_{model_tag}", formats=formats)
    return df


def explode_rank_df_by_category(rank_df: Any, image_meta: list[dict]) -> Any:
    import pandas as pd

    categories_by_image = {int(item["image_id"]): list(item["categories"]) for item in image_meta}
    rows = []
    for _, row in rank_df.iterrows():
        categories = categories_by_image.get(int(row["image_id"]), [])
        for category in categories:
            record = row.to_dict()
            record["category"] = category
            rows.append(record)
    return pd.DataFrame(rows)


def compute_category_metrics(exploded_df: Any, min_images: int) -> Any:
    import pandas as pd

    rows = []
    if len(exploded_df) == 0:
        return pd.DataFrame(rows)
    for category, group_df in exploded_df.groupby("category"):
        num_images = int(group_df["image_id"].nunique())
        if num_images < min_images:
            continue
        metrics = compute_retrieval_metrics(group_df, category)
        rows.append(
            {
                "category": category,
                "num_images": num_images,
                "num_captions": metrics["num_captions"],
                "R@1": metrics["R@1"],
                "R@5": metrics["R@5"],
                "R@10": metrics["R@10"],
                "MeanRank": metrics["MeanRank"],
                "MedianRank": metrics["MedianRank"],
                "MRR": metrics["MRR"],
            }
        )
    return pd.DataFrame(rows).sort_values("R@1", ascending=False) if rows else pd.DataFrame(rows)


def plot_category_figures(rank_df: Any, image_meta: list[dict], graph_dir: Path, report_dir: Path, model_tag: str, formats: list[str], min_images: int) -> None:
    import matplotlib.pyplot as plt

    exploded = explode_rank_df_by_category(rank_df, image_meta)
    metrics_df = compute_category_metrics(exploded, min_images=min_images)
    metrics_df.to_csv(report_dir / f"fig7_category_metrics_{model_tag}.csv", index=False, encoding="utf-8")
    if len(metrics_df) == 0:
        return

    top = metrics_df.head(10)
    bottom = metrics_df.tail(10).sort_values("R@1")
    combined = top.copy()
    combined["group"] = "Top"
    bottom_copy = bottom.copy()
    bottom_copy["group"] = "Bottom"
    combined = __import__("pandas").concat([combined, bottom_copy], ignore_index=True)
    colors = [PALETTE["blue_mid"] if group == "Top" else PALETTE["pink"] for group in combined["group"]]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    y = np.arange(len(combined))
    ax.barh(y, combined["R@1"], color=colors, edgecolor=PALETTE["black"], linewidth=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(combined["category"])
    ax.set_xlabel("R@1")
    ax.set_title("Best and hardest categories")
    save_figure(fig, graph_dir / f"fig7_category_top_bottom_r1_{model_tag}", formats=formats)

    selected = __import__("pandas").concat([top, bottom], ignore_index=True).drop_duplicates("category")
    metric_cols = ["R@1", "R@5", "R@10", "MRR"]
    matrix = selected[metric_cols].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(4.8, max(2.6, 0.18 * len(selected))))
    im = ax.imshow(matrix, aspect="auto", cmap="magma", vmin=0, vmax=max(1e-6, float(np.nanmax(matrix))))
    ax.set_xticks(np.arange(len(metric_cols)))
    ax.set_xticklabels(metric_cols)
    ax.set_yticks(np.arange(len(selected)))
    ax.set_yticklabels(selected["category"])
    ax.set_title("Category metric heatmap")
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cbar.set_label("Metric value")
    save_figure(fig, graph_dir / f"fig7_category_metric_heatmap_{model_tag}", formats=formats)


def select_failure_cases(rank_df: Any, threshold: int, n_cases: int, seed: int) -> Any:
    failures = rank_df[rank_df["rank"] > threshold].sort_values("rank", ascending=False)
    if len(failures) == 0:
        failures = rank_df.sort_values("rank", ascending=False)
    return failures.sample(n=min(n_cases, len(failures)), random_state=seed) if len(failures) else failures


def export_failure_cases(
    similarity: np.ndarray,
    failures: Any,
    image_meta: list[dict],
    raw_csv: Path,
    labeled_csv: Path,
    k: int,
) -> None:
    rows = []
    for _, case in failures.iterrows():
        scores = np.asarray(similarity[int(case["caption_row"])])
        top_indices = np.argsort(-scores, kind="mergesort")[:k]
        top_images = [image_meta[int(index)] for index in top_indices]
        rows.append(
            {
                "caption_id": int(case["caption_id"]),
                "image_id": int(case["image_id"]),
                "caption": case["caption"],
                "rank": int(case["rank"]),
                "gt_score": float(case["gt_score"]),
                "top1_image_id": int(top_images[0]["image_id"]),
                "top1_score": float(scores[int(top_indices[0])]),
                "top_retrieved_image_ids": "|".join(str(int(item["image_id"])) for item in top_images),
                "suggested_failure_type": suggest_failure_type(str(case["caption"])),
            }
        )
    write_csv(raw_csv, rows)
    write_csv(labeled_csv, rows)


def plot_failure_case_grid(
    similarity: np.ndarray,
    failures: Any,
    image_meta: list[dict],
    graph_dir: Path,
    model_tag: str,
    formats: list[str],
) -> None:
    import matplotlib.pyplot as plt

    if len(failures) == 0:
        return
    image_by_id = {int(item["image_id"]): item for item in image_meta}
    n_cases = min(6, len(failures))
    failures = failures.head(n_cases)
    fig, axes = plt.subplots(n_cases, 4, figsize=(7.2, max(1.35, 1.35 * n_cases)), gridspec_kw={"width_ratios": [2.2, 1, 1, 1]})
    if n_cases == 1:
        axes = np.expand_dims(axes, axis=0)
    for row_idx, (_, case) in enumerate(failures.iterrows()):
        text_ax = axes[row_idx, 0]
        text_ax.axis("off")
        failure_type = suggest_failure_type(str(case["caption"]))
        text_ax.text(
            0,
            0.5,
            f"{failure_type}\nrank={int(case['rank'])}\n{textwrap.fill(str(case['caption']), width=42)}",
            ha="left",
            va="center",
            fontsize=6.1,
        )
        gt = image_by_id.get(int(case["image_id"]))
        scores = np.asarray(similarity[int(case["caption_row"])])
        top_indices = np.argsort(-scores, kind="mergesort")[:2]
        panels = [("GT", gt, float(case["gt_score"]))] + [(f"Top-{i+1}", image_meta[int(index)], float(scores[int(index)])) for i, index in enumerate(top_indices)]
        for col_idx, (label, image, score) in enumerate(panels, start=1):
            ax = axes[row_idx, col_idx]
            if image is None:
                ax.axis("off")
                continue
            ax.imshow(open_image(image["image_path"]))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{label}\n{image['image_id']}\n{score:.3f}", fontsize=5.5)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.7)
                spine.set_edgecolor(PALETTE["green"] if label == "GT" else PALETTE["neutral_light"])
    fig.suptitle("Representative failure cases", fontsize=8, y=1.0)
    save_figure(fig, graph_dir / f"fig8_failure_cases_{model_tag}", formats=formats)


def select_pairs_for_similarity_matrix(
    rank_df: Any,
    image_meta: list[dict],
    n: int,
    seed: int,
) -> tuple[list[int], list[int], list[dict]]:
    image_id_to_index = {int(item["image_id"]): int(item["image_index"]) for item in image_meta}
    first_caption = rank_df.sort_values(["image_id", "caption_index_in_image"]).groupby("image_id").head(1)
    sampled = first_caption.sample(n=min(n, len(first_caption)), random_state=seed).sort_values("image_id")
    caption_indices = [int(row["caption_row"]) for _, row in sampled.iterrows()]
    image_indices = [image_id_to_index[int(row["image_id"])] for _, row in sampled.iterrows()]
    rows = [
        {
            "caption_row": int(row["caption_row"]),
            "caption_id": int(row["caption_id"]),
            "image_id": int(row["image_id"]),
            "file_name": row["file_name"],
            "rank": int(row["rank"]),
        }
        for _, row in sampled.iterrows()
    ]
    return caption_indices, image_indices, rows


def plot_similarity_matrix(
    similarity: np.ndarray,
    rank_df: Any,
    image_meta: list[dict],
    graph_dir: Path,
    report_dir: Path,
    model_tag: str,
    formats: list[str],
    n: int,
    seed: int,
) -> None:
    import matplotlib.pyplot as plt

    caption_indices, image_indices, rows = select_pairs_for_similarity_matrix(rank_df, image_meta, n=n, seed=seed)
    if not caption_indices:
        return
    submatrix = np.asarray(similarity[np.ix_(caption_indices, image_indices)])
    write_csv(report_dir / "fig9_selected_pairs.csv", rows)
    diag = np.diag(submatrix)
    offdiag = submatrix[~np.eye(submatrix.shape[0], dtype=bool)]
    stats = [
        {
            "model": model_tag,
            "n_pairs": int(submatrix.shape[0]),
            "diag_mean": float(np.mean(diag)),
            "offdiag_mean": float(np.mean(offdiag)) if offdiag.size else 0.0,
            "diag_margin": float(np.mean(diag) - np.mean(offdiag)) if offdiag.size else 0.0,
        }
    ]
    write_csv(report_dir / "fig9_similarity_matrix_stats.csv", stats)

    fig, ax = plt.subplots(figsize=(4.0, 3.6))
    im = ax.imshow(submatrix, aspect="auto", cmap="magma")
    ax.plot(np.arange(submatrix.shape[0]), np.arange(submatrix.shape[0]), color="white", lw=0.7, alpha=0.9)
    ax.set_xlabel("Image index")
    ax.set_ylabel("Caption index")
    ax.set_title("Caption-image similarity submatrix")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("CLIP cosine similarity")
    save_figure(fig, graph_dir / f"fig9_similarity_matrix_{model_tag}", formats=formats)


def make_all_figures(
    similarity: np.ndarray,
    rank_df: Any,
    image_meta: list[dict],
    graph_dir: Path,
    report_dir: Path,
    model_tag: str,
    formats: list[str],
    args: argparse.Namespace,
) -> None:
    plot_topk_retrieval_grid(
        similarity,
        rank_df,
        image_meta,
        graph_dir / f"fig1_topk_grid_{model_tag}_best",
        report_dir / f"fig1_topk_cases_{model_tag}_best.csv",
        mode="best",
        k=args.top_k,
        n_cases=args.grid_cases,
        seed=args.seed,
        formats=formats,
    )
    plot_topk_retrieval_grid(
        similarity,
        rank_df,
        image_meta,
        graph_dir / f"fig1_topk_grid_{model_tag}_failure",
        report_dir / f"fig1_topk_cases_{model_tag}_failure.csv",
        mode="failure",
        k=args.top_k,
        n_cases=args.grid_cases,
        seed=args.seed,
        formats=formats,
    )
    stats_df = compute_five_caption_rank_stats(rank_df)
    plot_five_caption_figures(stats_df, graph_dir, report_dir, model_tag, formats)
    plot_rank_distribution(rank_df, graph_dir, report_dir, model_tag, formats)
    plot_rank_cdf({model_tag: rank_df}, graph_dir, formats)
    plot_recall_at_k({model_tag: rank_df}, graph_dir, report_dir, formats)
    plot_caption_length_figures(rank_df, graph_dir, report_dir, model_tag, formats, seed=args.seed)
    plot_complexity_figures(rank_df, image_meta, graph_dir, report_dir, model_tag, formats)
    plot_category_figures(rank_df, image_meta, graph_dir, report_dir, model_tag, formats, min_images=args.min_category_images)
    failures = select_failure_cases(rank_df, threshold=args.failure_threshold, n_cases=args.failure_cases, seed=args.seed)
    export_failure_cases(
        similarity,
        failures,
        image_meta,
        report_dir / f"fig8_failure_cases_raw_{model_tag}.csv",
        report_dir / f"fig8_failure_cases_labeled_{model_tag}.csv",
        k=max(3, args.top_k),
    )
    plot_failure_case_grid(similarity, failures, image_meta, graph_dir, model_tag, formats)
    plot_similarity_matrix(similarity, rank_df, image_meta, graph_dir, report_dir, model_tag, formats, n=args.matrix_n, seed=args.seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate COCO caption retrieval figures under Graph/.")
    parser.add_argument("--graph-dir", type=Path, default=PROJECT_ROOT / "Graph")
    parser.add_argument("--model-tag", default="zero_shot")
    parser.add_argument("--limit", type=int, default=0, help="Limit indexed COCO images used for plotting. 0 means all indexed images.")
    parser.add_argument("--max-captions-per-image", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--grid-cases", type=int, default=4)
    parser.add_argument("--failure-cases", type=int, default=50)
    parser.add_argument("--failure-threshold", type=int, default=500)
    parser.add_argument("--matrix-n", type=int, default=50)
    parser.add_argument("--min-category-images", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260601)
    parser.add_argument("--formats", default="svg,pdf,png", help="Comma-separated export formats.")
    parser.add_argument("--rebuild-cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import pandas as pd  # noqa: F401

    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    formats = [item.strip().lstrip(".") for item in args.formats.split(",") if item.strip()]
    paths = build_paths(args.graph_dir)
    ensure_dirs(paths)
    apply_publication_style(font_size=7.0)

    if not paths.captions_path.exists() or not paths.instances_path.exists():
        raise FileNotFoundError(f"Missing COCO annotations under {paths.coco_dir / 'annotations'}")

    instance_meta = load_instance_meta(paths.instances_path)
    image_meta, image_embeddings = load_indexed_image_meta(instance_meta, limit=args.limit)
    caption_meta = load_caption_meta(paths.captions_path, image_meta, max_captions_per_image=args.max_captions_per_image)

    write_json(paths.cache_dir / "image_meta_val2017.json", image_meta)
    write_json(paths.cache_dir / "caption_meta_val2017.json", caption_meta)
    image_embedding_path = paths.cache_dir / f"image_embeddings_{args.model_tag}.npy"
    np.save(image_embedding_path, image_embeddings)

    if len(image_meta) < 5000:
        print(f"warning: plotting with {len(image_meta)} indexed images; run backend/scripts/build_index.py for full 5000-image val set.")
    print(f"loaded {len(image_meta)} indexed images and {len(caption_meta)} captions")

    text_embedding_path = paths.cache_dir / f"text_embeddings_{args.model_tag}.npy"
    text_embeddings = load_or_encode_text_embeddings(
        caption_meta,
        text_embedding_path,
        batch_size=args.batch_size,
        rebuild_cache=args.rebuild_cache,
    )
    similarity_path = paths.cache_dir / f"similarity_{args.model_tag}.npy"
    similarity = load_or_compute_similarity(
        text_embeddings,
        image_embeddings,
        similarity_path,
        chunk_size=args.chunk_size,
        rebuild_cache=args.rebuild_cache,
    )
    rank_csv = paths.cache_dir / f"retrieval_ranks_{args.model_tag}.csv"
    rank_df = compute_retrieval_ranks(
        similarity,
        caption_meta,
        image_meta,
        rank_csv,
        chunk_size=args.chunk_size,
        rebuild_cache=args.rebuild_cache,
    )
    make_all_figures(similarity, rank_df, image_meta, paths.graph_dir, paths.report_dir, args.model_tag, formats, args)
    summary = compute_retrieval_metrics(rank_df, args.model_tag)
    print({"summary": summary, "graph_dir": str(paths.graph_dir), "reports": str(paths.report_dir), "cache": str(paths.cache_dir)})


if __name__ == "__main__":
    main()
