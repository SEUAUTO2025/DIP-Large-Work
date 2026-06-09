# VisionVault Agent Design

## Confirmed Scope

VisionVault Agent is a local, complete Web system for personal image-library retrieval. It runs from the repository root with Docker Compose or separate development servers. The final repository keeps only project source, docs, configuration, tests, and placeholder directories; runtime images, indexes, model weights, databases, and build output are ignored.

The system includes:

- React + Vite responsive Web frontend with Chinese UI labels and preserved English technical terms.
- FastAPI backend with SQLite metadata storage and static file serving for thumbnails and uploaded images.
- Local CLIP and BLIP model loading from project-local model directories.
- FAISS CPU vector search over normalized CLIP embeddings.
- Traditional image features: HSV color histogram, LBP texture histogram, Canny edge visualization, ORB summary statistics.
- Text search, image search, hybrid reranking, deterministic rule-based Agent, album clustering, result explanations.
- COCO 2017 val experiment workflow using official captions and instances annotations as ground truth.
- Docker Compose local deployment and normal local development commands.

The system does not include external LLM APIs, online hosting, Electron, PWA packaging, OCR, or YOLO.

## Selected Architecture

The repository stays rooted at `d:\Study_Data\DIP\Large-Work`.

Backend modules are split by responsibility:

- `app/api/`: FastAPI route modules.
- `app/services/`: image ingestion, feature extraction, model inference, FAISS index, retrieval, Agent, clustering, experiments.
- `app/utils/`: path, image, metric, and JSON helpers.
- `tests/`: focused unit and API tests for core behavior that can run without model weights by testing readiness checks and pure functions.
- `scripts/`: index building, COCO import, experiments, and demo import helpers.

Frontend modules are split by user workflow:

- upload and image library browsing,
- search and explainable results,
- Agent conversation and tool-call display,
- album clustering,
- experiment dashboard.

## Model Readiness

The complete dependency set is installed by default. Runtime model downloads are not used during normal startup. The backend expects:

```text
backend/models/openai/clip-vit-base-patch32/
backend/models/Salesforce/blip-image-captioning-base/
```

If these directories are missing, the backend still starts. Non-model endpoints such as health checks, configuration checks, static files, and thumbnail generation remain available. Model-dependent operations return a structured readiness error that names the missing model path.

## Data Layout

Runtime data lives under `backend/data/` and is ignored by git except `.gitkeep` and small example files.

```text
backend/data/uploads/
backend/data/thumbnails/
backend/data/index/
backend/data/exports/
backend/data/coco/
  val2017/
  annotations/
```

SQLite lives at `backend/visionvault.db` and is ignored.

## Retrieval Flow

1. User uploads images.
2. Backend validates and stores files.
3. Backend creates thumbnails and extracts image dimensions.
4. Index build loads local CLIP and BLIP weights.
5. For each image, backend computes CLIP embedding, BLIP caption, tags, HSV, LBP, edge map, ORB stats.
6. FAISS stores normalized CLIP vectors and an ID map.
7. Text queries encode CLIP text embeddings and combine CLIP, BM25 caption, and color intent signals.
8. Image queries use stored image CLIP vectors and optional traditional-feature similarity.
9. Agent parses deterministic intent rules, calls retrieval tools, applies reranking, and returns tool-call traces plus explanations.

## Experiment Flow

COCO experiments only support the standard COCO 2017 val layout. The script samples a reproducible subset, imports image metadata, builds the index, derives query relevance from official captions and categories, and exports:

- Recall@1, Recall@5, Recall@10
- mAP
- MRR
- latency statistics
- ablation rows for CLIP, caption/BM25, traditional color, hybrid, and Agent reranking where applicable

If COCO data or model weights are missing, scripts fail with actionable path messages rather than fabricating metrics.

## Frontend Design

The first screen is the actual tool, not a marketing page. Layout is a dense work-focused application:

- left navigation for Gallery, Search, Agent, Album, Experiments,
- top status strip for model readiness, image count, index state,
- upload panel and gallery grid,
- result cards with thumbnail, score, caption, tags, and explain action,
- Agent panel with messages and tool-call trace,
- experiment dashboard with metric cards, charts, and export controls.

Cards are used for repeated image/result items and focused panels only. The interface uses restrained color, stable grids, responsive constraints, and Chinese labels with English algorithm names.

## Validation

Validation includes:

- backend unit tests for metric math, intent parsing, path serialization, readiness errors, and pure feature helpers,
- FastAPI smoke tests for health, config, and model-readiness behavior,
- frontend TypeScript build,
- Docker Compose configuration validation,
- local backend and frontend startup where environment allows.

