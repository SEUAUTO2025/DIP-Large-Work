# VisionVault Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a complete local VisionVault Agent image retrieval Web system with backend, frontend, experiments, Docker deployment, and reproducible COCO-based evaluation materials.

**Architecture:** FastAPI owns ingestion, model inference, indexing, retrieval, Agent orchestration, and experiments. React + Vite owns the responsive Chinese Web interface. Runtime model weights and image data stay local and ignored; missing model weights produce explicit readiness errors.

**Tech Stack:** Python 3.10+, FastAPI, SQLAlchemy, SQLite, Pillow, OpenCV, NumPy, scikit-learn, FAISS CPU, transformers, torch, rank-bm25, React, Vite, TypeScript, Recharts, Docker Compose.

---

### Task 1: Repository Foundation

**Files:**
- Create: `.gitignore`
- Create: `.env.example`
- Create: `README.md`
- Create: `docker-compose.yml`
- Create: `backend/.gitkeep`
- Create: `frontend/.gitkeep`
- Modify: `CONTEXT.md`

- [ ] **Step 1: Initialize git repository**

Run: `git init`

Expected: repository initialized without commits.

- [ ] **Step 2: Add source-control hygiene**

Create `.gitignore` excluding Python caches, virtualenvs, Node build output, SQLite DB, runtime data, model weights, COCO files, and logs while keeping `.gitkeep` placeholders.

- [ ] **Step 3: Add environment template**

Create `.env.example` with backend URL, model paths, database URL, and frontend API base.

- [ ] **Step 4: Add deployment skeleton**

Create `docker-compose.yml` with backend and frontend services, local bind mounts for runtime data and local models, and ports `8000` and `5173`.

### Task 2: Backend Test Harness

**Files:**
- Create: `backend/requirements.txt`
- Create: `backend/pytest.ini`
- Create: `backend/tests/test_metrics.py`
- Create: `backend/tests/test_agent_intent.py`
- Create: `backend/tests/test_model_readiness.py`

- [ ] **Step 1: Define full backend dependencies**

Add FastAPI, SQLAlchemy, pydantic-settings, Pillow, OpenCV, NumPy, scikit-learn, faiss-cpu, torch, transformers, rank-bm25, pytest, and httpx.

- [ ] **Step 2: Write failing tests first**

Add tests for metric calculations, deterministic Agent intent parsing, and missing-model readiness errors before production modules exist.

- [ ] **Step 3: Run backend tests and observe failures**

Run: `pytest`

Expected: failures due to missing modules.

### Task 3: Backend Core App

**Files:**
- Create: `backend/app/main.py`
- Create: `backend/app/config.py`
- Create: `backend/app/database.py`
- Create: `backend/app/models.py`
- Create: `backend/app/schemas.py`
- Create: `backend/app/api/health.py`
- Create: `backend/app/utils/json_utils.py`
- Create: `backend/app/utils/paths.py`

- [ ] **Step 1: Implement configuration and directories**

Add settings for model paths, data paths, DB URL, upload limits, and CORS.

- [ ] **Step 2: Implement database models**

Add `ImageAsset` and `SearchLog` matching the project spec.

- [ ] **Step 3: Implement health and config endpoints**

Add `/`, `/api/health`, and `/api/health/models`.

- [ ] **Step 4: Run tests**

Run: `pytest backend/tests/test_model_readiness.py -q`

Expected: readiness tests pass.

### Task 4: Image Processing and Ingestion

**Files:**
- Create: `backend/app/services/image_processing.py`
- Create: `backend/app/services/image_ingestion.py`
- Create: `backend/app/api/images.py`
- Create: `backend/tests/test_image_processing.py`

- [ ] **Step 1: Write failing image-processing tests**

Test thumbnail generation, HSV histogram normalization, LBP histogram shape, and browser-safe path conversion.

- [ ] **Step 2: Implement image features**

Add RGB normalization, thumbnails, HSV, LBP, Canny edge images, ORB summary, dominant colors, and metadata extraction.

- [ ] **Step 3: Implement image routes**

Add upload, list, detail, delete, and index-trigger endpoints.

- [ ] **Step 4: Run tests**

Run: `pytest backend/tests/test_image_processing.py -q`

Expected: image-processing tests pass.

### Task 5: Model, Index, Retrieval, and Agent

**Files:**
- Create: `backend/app/services/model_service.py`
- Create: `backend/app/services/faiss_index.py`
- Create: `backend/app/services/retrieval_service.py`
- Create: `backend/app/services/agent_service.py`
- Create: `backend/app/api/search.py`
- Create: `backend/app/api/agent.py`
- Create: `backend/tests/test_retrieval_math.py`

- [ ] **Step 1: Write failing pure retrieval tests**

Test weighted score normalization, color intent detection, explanation text assembly, and Agent tool-call selection.

- [ ] **Step 2: Implement local CLIP and BLIP loading**

Load from `backend/models/openai/clip-vit-base-patch32` and `backend/models/Salesforce/blip-image-captioning-base`; raise structured readiness errors when missing.

- [ ] **Step 3: Implement FAISS index**

Persist `image.index` and `image_ids.json`; support rebuild and search.

- [ ] **Step 4: Implement retrieval endpoints**

Add text search, image search, hybrid search, and result explanations.

- [ ] **Step 5: Implement rule-based Agent**

Parse text into tool calls, run search/rerank/cluster as needed, and return answer plus tool-call trace.

- [ ] **Step 6: Run backend tests**

Run: `pytest backend/tests -q`

Expected: all backend tests pass.

### Task 6: Clustering and COCO Experiments

**Files:**
- Create: `backend/app/services/clustering_service.py`
- Create: `backend/app/services/experiment_service.py`
- Create: `backend/app/api/experiments.py`
- Create: `backend/app/utils/metrics.py`
- Create: `backend/scripts/import_coco_subset.py`
- Create: `backend/scripts/build_index.py`
- Create: `backend/scripts/run_experiments.py`
- Create: `backend/scripts/seed_demo_data.py`
- Create: `backend/tests/test_experiment_metrics.py`

- [ ] **Step 1: Write failing metric tests**

Test Recall@K, AP, mAP, MRR, and latency aggregation.

- [ ] **Step 2: Implement metrics and exports**

Add JSON and CSV export helpers for experiment outputs.

- [ ] **Step 3: Implement COCO import and experiment scripts**

Read only the fixed COCO 2017 val layout and fail with clear path errors if files are missing.

- [ ] **Step 4: Implement experiment endpoints**

Expose latest experiment summary and export listing.

- [ ] **Step 5: Run experiment tests**

Run: `pytest backend/tests/test_experiment_metrics.py -q`

Expected: experiment metric tests pass.

### Task 7: Frontend Application

**Files:**
- Create: `frontend/package.json`
- Create: `frontend/index.html`
- Create: `frontend/vite.config.ts`
- Create: `frontend/tsconfig.json`
- Create: `frontend/src/main.tsx`
- Create: `frontend/src/App.tsx`
- Create: `frontend/src/api/client.ts`
- Create: `frontend/src/styles/globals.css`
- Create: `frontend/src/pages/Gallery.tsx`
- Create: `frontend/src/pages/Search.tsx`
- Create: `frontend/src/pages/AgentChat.tsx`
- Create: `frontend/src/pages/Album.tsx`
- Create: `frontend/src/pages/Experiments.tsx`
- Create: `frontend/src/components/*.tsx`

- [ ] **Step 1: Scaffold Vite React TypeScript app**

Add package scripts for `dev`, `build`, and `preview`.

- [ ] **Step 2: Implement API client and shared types**

Add typed wrappers for health, images, search, Agent, clusters, and experiments.

- [ ] **Step 3: Implement responsive app shell**

Build Chinese navigation, model-readiness strip, and workflow pages without a marketing landing page.

- [ ] **Step 4: Implement upload, gallery, search, Agent, album, and experiments UI**

Use stable grids, icon buttons, charts, and result explanation panels.

- [ ] **Step 5: Run frontend build**

Run: `npm run build`

Expected: TypeScript and Vite build pass.

### Task 8: Documentation and Verification

**Files:**
- Modify: `README.md`
- Create: `reports/figures/.gitkeep`
- Create: `reports/tables/.gitkeep`
- Create: `reports/experiment_materials.md`

- [ ] **Step 1: Document local setup**

Add Windows PowerShell, backend, frontend, Docker Compose, model download, and COCO dataset instructions.

- [ ] **Step 2: Document exact model and dataset paths**

Include download links for `openai/clip-vit-base-patch32`, `Salesforce/blip-image-captioning-base`, and COCO 2017 val/annotations.

- [ ] **Step 3: Verify backend tests**

Run: `cd backend; pytest -q`

Expected: tests pass.

- [ ] **Step 4: Verify frontend build**

Run: `cd frontend; npm install; npm run build`

Expected: build passes.

- [ ] **Step 5: Verify local startup**

Run backend and frontend locally, then report `http://localhost:5173` and `http://localhost:8000`.

