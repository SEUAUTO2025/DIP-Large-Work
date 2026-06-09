# VisionVault Agent：面向个人图像库的多模态智能检索 Agent 系统

> 课程设计选题：**基于图像描述的智能搜索引擎**  
> 项目定位：一个可部署为 Web / App 的图像内容理解与智能检索系统。用户上传一批图片后，系统自动完成图像描述、标签生成、特征提取、向量索引构建，并通过“检索 Agent”支持自然语言搜索、以图搜图、条件筛选、相似图发现、结果解释和自动相册生成。

---

## 0. 给 Codex 的总任务

请实现一个完整可运行的 Web 项目，项目名为 `visionvault-agent`。系统应包含：

1. 前端 Web 页面：上传图片、展示图像库、自然语言搜索、以图搜图、Agent 对话、聚类相册、结果解释。
2. 后端 FastAPI 服务：接收图片、生成缩略图、提取图像特征、生成图像描述、构建 FAISS 向量索引、提供检索 API。
3. 多模态检索 Agent：根据用户请求自动选择工具，例如文本检索、相似图检索、条件过滤、自动生成相册、结果解释。
4. 实验脚本：计算 Recall@K、mAP、MRR、检索延迟、消融实验结果，并输出表格和可视化图。
5. 报告材料支持：能导出实验结果 JSON / CSV，保存关键截图，便于写课程报告。

实现优先级：

- 第一优先级：系统完整跑通，界面好看，检索效果直观。
- 第二优先级：算法模块完整，有传统图像处理特征 + 深度语义特征 + 混合检索。
- 第三优先级：Agent 具有明显“智能体”行为，即能解析任务、调用不同检索工具、返回解释，而不是只有一个搜索框。
- 第四优先级：实验结果可复现，报告中可以展示指标、消融和可视化。

---

## 1. 题目选择理由

从课程备选题目中选择第 9 题：**基于图像描述的智能搜索引擎**。

原题要求是开发一个基于图像内容描述的智能图像搜索引擎，实现基于内容的图像检索。该题相比医学影像、交通监控、3D 重建等题目，具有以下优势：

1. 最终呈现效果最好：可以做成漂亮的图片库网页，视觉效果直观。
2. 工作量足够大：包含图像预处理、特征提取、图像描述、向量数据库、前后端、Agent、实验评估。
3. 可部署性强：可以部署为 Web 页面，也可以封装为 Electron / PWA App。
4. 创新空间大：可以引入“检索 Agent”，让系统从普通搜索引擎升级为能够理解用户意图、自动调用工具、解释结果的智能图像助手。
5. 与数字图像处理课程契合：可同时体现颜色特征、纹理特征、边缘特征、局部特征、深度特征和内容检索。

建议项目标题：

> **VisionVault Agent：面向个人图像库的多模态智能检索 Agent 系统**

报告标题可写成：

> **基于图像描述与多模态特征融合的智能图像检索 Agent 系统设计与实现**

---

## 2. 最终演示效果

最终演示建议做成如下流程：

1. 打开网页首页，展示系统名称、上传入口、已有图片库统计信息。
2. 批量上传 50～300 张图片，系统自动分析：
   - 生成缩略图；
   - 生成图像描述；
   - 生成标签；
   - 提取颜色、纹理、边缘、CLIP 语义特征；
   - 建立向量索引。
3. 用户输入自然语言：
   - “找出傍晚街道上有车辆的图片”
   - “找几张适合做封面的蓝色系风景图”
   - “找出和这张图片构图相似的图片”
   - “把图片库里适合旅行纪念册的图片分成 4 组”
4. Agent 返回：
   - 检索结果瀑布流；
   - 每张图的相似度分数；
   - 命中的图像描述与标签；
   - 为什么这些图片被选中；
   - 可视化解释，例如颜色直方图、边缘图、聚类散点图。
5. 用户点击“生成相册”，系统自动将检索结果分组为：
   - 风景；
   - 人物；
   - 城市；
   - 食物；
   - 其他。
6. 展示实验页面：
   - Recall@1 / Recall@5 / Recall@10；
   - mAP；
   - 平均检索延迟；
   - 传统特征、CLIP 特征、混合特征、Agent 重排的消融对比。

---

## 3. 系统总体架构

### 3.1 架构图文字版

```text
用户
 │
 ├── Web 前端
 │    ├── 图片上传 Upload Panel
 │    ├── 图片库 Gallery
 │    ├── 文本检索 Search Bar
 │    ├── 以图搜图 Image Query
 │    ├── Agent 对话 Chat Panel
 │    ├── 检索解释 Explain Panel
 │    └── 聚类相册 Album View
 │
 └── FastAPI 后端
      ├── Image Ingestion Service
      │    ├── 图片校验
      │    ├── 缩略图生成
      │    └── EXIF / 基本元数据读取
      │
      ├── Image Processing Service
      │    ├── 尺寸归一化
      │    ├── 去噪 / 锐化
      │    ├── HSV 颜色直方图
      │    ├── LBP 纹理特征
      │    ├── Canny 边缘特征
      │    └── ORB 局部特征
      │
      ├── Vision-Language Service
      │    ├── CLIP 图像向量
      │    ├── CLIP 文本向量
      │    ├── BLIP 图像描述
      │    └── 标签生成
      │
      ├── Retrieval Service
      │    ├── FAISS 向量索引
      │    ├── 关键词 BM25 检索
      │    ├── 传统特征相似度
      │    ├── 混合重排
      │    └── Top-K 返回
      │
      ├── Agent Service
      │    ├── 意图识别
      │    ├── 工具选择
      │    ├── 多轮状态维护
      │    ├── 检索解释生成
      │    └── 相册自动组织
      │
      └── Experiment Service
           ├── 指标计算
           ├── 消融实验
           ├── 延迟测试
           └── CSV / JSON 导出
```

---

## 4. 技术路线

### 4.1 推荐技术栈

前端：

- React + Vite 或 Next.js
- TailwindCSS
- shadcn/ui
- Framer Motion
- ECharts 或 Recharts
- Axios / TanStack Query

后端：

- Python 3.10+
- FastAPI
- Uvicorn
- SQLAlchemy
- SQLite
- FAISS
- OpenCV
- Pillow
- NumPy
- scikit-learn
- sentence-transformers 或 transformers
- rank-bm25

模型：

- CLIP：用于图像-文本统一向量空间。
- BLIP：用于自动生成图像描述。
- 可选：YOLOv8 / YOLOv11，用于目标检测标签补充。
- 可选：OCR，用于图片中文字检索。

部署：

- 开发阶段：前端本地 + FastAPI 本地。
- 展示阶段：Docker Compose。
- 轻量部署：Hugging Face Spaces / Render / 自己服务器。
- App 化：PWA 或 Electron。

### 4.2 最小可行版本

如果时间不足，最低必须完成：

1. 图片上传。
2. 图像库展示。
3. CLIP 图像向量提取。
4. 文本检索图片。
5. 以图搜图。
6. 图像描述生成。
7. Agent 能够根据用户输入调用检索工具。
8. 实验指标至少包含 Recall@K 和检索延迟。
9. 报告完整。

### 4.3 高级版本

如果时间充足，加入：

1. 传统图像处理特征：HSV、LBP、Canny、ORB。
2. 混合检索：CLIP + caption BM25 + color histogram + LBP。
3. Agent 重排：根据“蓝色系”“构图相似”“适合封面”等复杂意图调整权重。
4. 聚类相册：UMAP / t-SNE + KMeans。
5. 结果解释：显示命中标签、描述、颜色分布、边缘图。
6. 导出报告素材：实验表格、曲线、截图。

---

## 5. 推荐仓库结构

```text
visionvault-agent/
├── README.md
├── docker-compose.yml
├── .env.example
├── backend/
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── database.py
│   │   ├── models.py
│   │   ├── schemas.py
│   │   ├── api/
│   │   │   ├── images.py
│   │   │   ├── search.py
│   │   │   ├── agent.py
│   │   │   └── experiments.py
│   │   ├── services/
│   │   │   ├── image_ingestion.py
│   │   │   ├── image_processing.py
│   │   │   ├── embedding_service.py
│   │   │   ├── caption_service.py
│   │   │   ├── faiss_index.py
│   │   │   ├── retrieval_service.py
│   │   │   ├── agent_service.py
│   │   │   ├── clustering_service.py
│   │   │   └── experiment_service.py
│   │   └── utils/
│   │       ├── file_utils.py
│   │       ├── image_utils.py
│   │       └── metrics.py
│   ├── data/
│   │   ├── uploads/
│   │   ├── thumbnails/
│   │   ├── index/
│   │   └── exports/
│   └── scripts/
│       ├── build_index.py
│       ├── run_experiments.py
│       └── seed_demo_data.py
│
├── frontend/
│   ├── package.json
│   ├── index.html
│   ├── src/
│   │   ├── main.tsx
│   │   ├── App.tsx
│   │   ├── api/client.ts
│   │   ├── pages/
│   │   │   ├── Home.tsx
│   │   │   ├── Gallery.tsx
│   │   │   ├── Search.tsx
│   │   │   ├── AgentChat.tsx
│   │   │   ├── Album.tsx
│   │   │   └── Experiments.tsx
│   │   ├── components/
│   │   │   ├── UploadDropzone.tsx
│   │   │   ├── ImageCard.tsx
│   │   │   ├── SearchBar.tsx
│   │   │   ├── ResultGrid.tsx
│   │   │   ├── AgentMessage.tsx
│   │   │   ├── ExplainPanel.tsx
│   │   │   ├── FeatureChart.tsx
│   │   │   └── ClusterView.tsx
│   │   └── styles/
│   │       └── globals.css
│
└── reports/
    ├── figures/
    ├── tables/
    └── final_report_outline.md
```

---

## 6. 数据库设计

使用 SQLite 即可。

### 6.1 ImageAsset 表

```python
class ImageAsset(Base):
    __tablename__ = "image_assets"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=False)
    original_path = Column(String, nullable=False)
    thumbnail_path = Column(String, nullable=True)

    width = Column(Integer)
    height = Column(Integer)
    file_size = Column(Integer)

    caption = Column(Text, nullable=True)
    tags = Column(Text, nullable=True)  # JSON string

    dominant_colors = Column(Text, nullable=True)  # JSON string
    hsv_hist_path = Column(String, nullable=True)
    lbp_hist_path = Column(String, nullable=True)
    edge_path = Column(String, nullable=True)

    clip_vector_path = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
```

### 6.2 SearchLog 表

```python
class SearchLog(Base):
    __tablename__ = "search_logs"

    id = Column(Integer, primary_key=True, index=True)
    query_type = Column(String)  # text, image, agent
    query_text = Column(Text, nullable=True)
    query_image_id = Column(Integer, nullable=True)
    top_k = Column(Integer, default=12)
    latency_ms = Column(Float)
    result_ids = Column(Text)  # JSON string
    created_at = Column(DateTime, default=datetime.utcnow)
```

---

## 7. 后端接口设计

### 7.1 图片上传

```http
POST /api/images/upload
Content-Type: multipart/form-data
```

返回：

```json
{
  "success": true,
  "image_ids": [1, 2, 3],
  "message": "uploaded 3 images"
}
```

### 7.2 构建索引

```http
POST /api/images/index
```

返回：

```json
{
  "success": true,
  "indexed": 120,
  "failed": 0
}
```

### 7.3 获取图库

```http
GET /api/images?limit=50&offset=0
```

### 7.4 文本检索

```http
POST /api/search/text
```

请求：

```json
{
  "query": "blue ocean sunset",
  "top_k": 12,
  "weights": {
    "clip": 0.75,
    "caption": 0.15,
    "color": 0.10
  }
}
```

### 7.5 以图搜图

```http
POST /api/search/image
```

请求：

```json
{
  "image_id": 15,
  "top_k": 12
}
```

### 7.6 Agent 对话

```http
POST /api/agent/chat
```

请求：

```json
{
  "message": "找出适合做旅游封面的蓝色系风景图，按构图好坏排序",
  "top_k": 12
}
```

返回：

```json
{
  "answer": "我优先使用文本语义检索，并提高了颜色特征中蓝色通道的权重，然后筛选出风景相关图片。",
  "tool_calls": [
    {
      "tool": "text_search",
      "arguments": {"query": "blue travel landscape cover", "top_k": 30}
    },
    {
      "tool": "rerank_by_color",
      "arguments": {"preferred_color": "blue"}
    }
  ],
  "results": [
    {
      "image_id": 7,
      "score": 0.91,
      "caption": "A blue sea under the sunset sky.",
      "explain": "图像描述包含 sea 和 sky，颜色直方图中蓝色占比较高。"
    }
  ]
}
```

---

## 8. 核心代码框架

### 8.1 `backend/app/main.py`

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import images, search, agent, experiments
from app.database import Base, engine

Base.metadata.create_all(bind=engine)

app = FastAPI(title="VisionVault Agent API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 课程项目可先放开；正式部署时改为前端域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(images.router, prefix="/api/images", tags=["images"])
app.include_router(search.router, prefix="/api/search", tags=["search"])
app.include_router(agent.router, prefix="/api/agent", tags=["agent"])
app.include_router(experiments.router, prefix="/api/experiments", tags=["experiments"])


@app.get("/")
def root():
    return {"message": "VisionVault Agent API is running"}
```

### 8.2 `backend/app/config.py`

```python
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    base_dir: Path = Path(__file__).resolve().parents[2]
    upload_dir: Path = base_dir / "data" / "uploads"
    thumbnail_dir: Path = base_dir / "data" / "thumbnails"
    index_dir: Path = base_dir / "data" / "index"
    export_dir: Path = base_dir / "data" / "exports"

    sqlite_url: str = "sqlite:///./visionvault.db"

    clip_model_name: str = "clip-ViT-B-32"
    caption_model_name: str = "Salesforce/blip-image-captioning-base"

    max_image_size: int = 1024
    thumbnail_size: int = 384


settings = Settings()

for p in [settings.upload_dir, settings.thumbnail_dir, settings.index_dir, settings.export_dir]:
    p.mkdir(parents=True, exist_ok=True)
```

### 8.3 `backend/app/database.py`

```python
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from app.config import settings

engine = create_engine(settings.sqlite_url, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
```

### 8.4 `backend/app/models.py`

```python
from datetime import datetime
from sqlalchemy import Column, Integer, String, Text, Float, DateTime
from app.database import Base


class ImageAsset(Base):
    __tablename__ = "image_assets"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=False)
    original_path = Column(String, nullable=False)
    thumbnail_path = Column(String, nullable=True)

    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    file_size = Column(Integer, nullable=True)

    caption = Column(Text, nullable=True)
    tags = Column(Text, nullable=True)

    dominant_colors = Column(Text, nullable=True)
    hsv_hist_path = Column(String, nullable=True)
    lbp_hist_path = Column(String, nullable=True)
    edge_path = Column(String, nullable=True)
    clip_vector_path = Column(String, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow)


class SearchLog(Base):
    __tablename__ = "search_logs"

    id = Column(Integer, primary_key=True, index=True)
    query_type = Column(String, nullable=False)
    query_text = Column(Text, nullable=True)
    query_image_id = Column(Integer, nullable=True)
    top_k = Column(Integer, default=12)
    latency_ms = Column(Float, nullable=True)
    result_ids = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
```

### 8.5 `backend/app/services/image_processing.py`

该文件体现数字图像处理课程内容，必须认真实现。

```python
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def load_rgb(image_path: str) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    return np.array(image)


def resize_keep_ratio(image: np.ndarray, max_size: int = 1024) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(max_size / max(h, w), 1.0)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def create_thumbnail(image_path: str, save_path: str, size: int = 384) -> None:
    image = Image.open(image_path).convert("RGB")
    image.thumbnail((size, size))
    image.save(save_path, quality=90)


def compute_hsv_hist(image: np.ndarray, bins=(16, 8, 8)) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist.astype(np.float32)


def compute_lbp_hist(image: np.ndarray, radius: int = 1, points: int = 8) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    lbp = np.zeros_like(gray, dtype=np.uint8)

    offsets = [
        (-1, -1), (-1, 0), (-1, 1), (0, 1),
        (1, 1), (1, 0), (1, -1), (0, -1)
    ]

    for idx, (dy, dx) in enumerate(offsets):
        shifted = np.zeros_like(gray)
        shifted[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)] = \
            gray[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
        lbp |= ((shifted >= gray).astype(np.uint8) << idx)

    hist, _ = np.histogram(lbp.ravel(), bins=256, range=(0, 256), density=True)
    return hist.astype(np.float32)


def compute_edge_image(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.0)
    edges = cv2.Canny(gray, 80, 160)
    return edges


def compute_orb_descriptors(image: np.ndarray, max_features: int = 500):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(nfeatures=max_features)
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    return keypoints, descriptors


def dominant_color_summary(image: np.ndarray, k: int = 5) -> list[dict]:
    pixels = image.reshape(-1, 3).astype(np.float32)
    if len(pixels) > 50000:
        idx = np.random.choice(len(pixels), 50000, replace=False)
        pixels = pixels[idx]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2)
    _, labels, centers = cv2.kmeans(
        pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )

    counts = np.bincount(labels.flatten(), minlength=k)
    ratios = counts / counts.sum()

    colors = []
    for center, ratio in sorted(zip(centers, ratios), key=lambda x: x[1], reverse=True):
        colors.append({
            "rgb": [int(x) for x in center],
            "ratio": float(ratio)
        })
    return colors


def extract_traditional_features(image_path: str, save_dir: Path, image_id: int) -> dict:
    image = load_rgb(image_path)
    image = resize_keep_ratio(image)

    hsv_hist = compute_hsv_hist(image)
    lbp_hist = compute_lbp_hist(image)
    edge = compute_edge_image(image)
    colors = dominant_color_summary(image)

    hsv_path = save_dir / f"{image_id}_hsv.npy"
    lbp_path = save_dir / f"{image_id}_lbp.npy"
    edge_path = save_dir / f"{image_id}_edge.png"

    np.save(hsv_path, hsv_hist)
    np.save(lbp_path, lbp_hist)
    cv2.imwrite(str(edge_path), edge)

    return {
        "hsv_hist_path": str(hsv_path),
        "lbp_hist_path": str(lbp_path),
        "edge_path": str(edge_path),
        "dominant_colors": json.dumps(colors, ensure_ascii=False)
    }
```

### 8.6 `backend/app/services/embedding_service.py`

```python
from functools import lru_cache
from typing import List

import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

from app.config import settings


@lru_cache(maxsize=1)
def get_clip_model():
    return SentenceTransformer(settings.clip_model_name)


class EmbeddingService:
    def __init__(self):
        self.model = get_clip_model()

    def encode_images(self, image_paths: List[str]) -> np.ndarray:
        images = [Image.open(p).convert("RGB") for p in image_paths]
        vectors = self.model.encode(
            images,
            batch_size=16,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return vectors.astype(np.float32)

    def encode_texts(self, texts: List[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            batch_size=16,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return vectors.astype(np.float32)

    def encode_image(self, image_path: str) -> np.ndarray:
        return self.encode_images([image_path])[0]

    def encode_text(self, text: str) -> np.ndarray:
        return self.encode_texts([text])[0]
```

### 8.7 `backend/app/services/caption_service.py`

如果模型下载困难，可以先用空描述或固定模板跑通；正式展示时再开启 BLIP。

```python
from functools import lru_cache
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

from app.config import settings


@lru_cache(maxsize=1)
def get_blip():
    processor = BlipProcessor.from_pretrained(settings.caption_model_name)
    model = BlipForConditionalGeneration.from_pretrained(settings.caption_model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return processor, model, device


class CaptionService:
    def generate_caption(self, image_path: str) -> str:
        processor, model, device = get_blip()
        image = Image.open(image_path).convert("RGB")
        inputs = processor(image, return_tensors="pt").to(device)

        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=30)

        caption = processor.decode(out[0], skip_special_tokens=True)
        return caption.strip()

    def generate_tags_from_caption(self, caption: str) -> list[str]:
        stop_words = {"a", "an", "the", "of", "on", "in", "with", "and", "to", "is"}
        words = [
            w.strip(".,!?;:").lower()
            for w in caption.split()
            if len(w.strip(".,!?;:")) > 2
        ]
        tags = [w for w in words if w not in stop_words]
        return sorted(list(set(tags)))
```

### 8.8 `backend/app/services/faiss_index.py`

```python
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np


class FaissIndex:
    def __init__(self, dim: int, index_path: str):
        self.dim = dim
        self.index_path = Path(index_path)
        self.id_path = self.index_path.with_suffix(".ids.npy")
        self.index = faiss.IndexFlatIP(dim)
        self.ids = np.array([], dtype=np.int64)

    def build(self, vectors: np.ndarray, ids: List[int]) -> None:
        vectors = vectors.astype(np.float32)
        faiss.normalize_L2(vectors)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.ids = np.array(ids, dtype=np.int64)
        self.save()

    def search(self, query_vector: np.ndarray, top_k: int = 12) -> List[Tuple[int, float]]:
        q = query_vector.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(q)
        scores, idxs = self.index.search(q, top_k)

        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            results.append((int(self.ids[idx]), float(score)))
        return results

    def save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        np.save(self.id_path, self.ids)

    def load(self) -> bool:
        if not self.index_path.exists() or not self.id_path.exists():
            return False
        self.index = faiss.read_index(str(self.index_path))
        self.ids = np.load(self.id_path)
        return True
```

### 8.9 `backend/app/services/retrieval_service.py`

```python
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi
from sqlalchemy.orm import Session

from app.config import settings
from app.models import ImageAsset
from app.services.embedding_service import EmbeddingService
from app.services.faiss_index import FaissIndex


class RetrievalService:
    def __init__(self):
        self.embedding = EmbeddingService()
        self.index_path = settings.index_dir / "clip.index"
        self.faiss_index: Optional[FaissIndex] = None

    def build_clip_index(self, db: Session) -> dict:
        assets = db.query(ImageAsset).all()
        ids = []
        vectors = []

        for asset in assets:
            if not asset.clip_vector_path:
                vec = self.embedding.encode_image(asset.original_path)
                vec_path = settings.index_dir / f"{asset.id}_clip.npy"
                np.save(vec_path, vec)
                asset.clip_vector_path = str(vec_path)
                db.add(asset)
            else:
                vec = np.load(asset.clip_vector_path)

            ids.append(asset.id)
            vectors.append(vec)

        db.commit()

        if not vectors:
            return {"indexed": 0}

        vectors = np.stack(vectors).astype(np.float32)
        index = FaissIndex(dim=vectors.shape[1], index_path=str(self.index_path))
        index.build(vectors, ids)
        self.faiss_index = index

        return {"indexed": len(ids)}

    def load_or_create_index(self, db: Session):
        if self.faiss_index is not None:
            return self.faiss_index

        assets = db.query(ImageAsset).all()
        if assets and self.index_path.exists():
            dim = np.load(assets[0].clip_vector_path).shape[0]
            index = FaissIndex(dim=dim, index_path=str(self.index_path))
            if index.load():
                self.faiss_index = index
                return index

        self.build_clip_index(db)
        return self.faiss_index

    def caption_bm25_scores(self, db: Session, query: str, candidate_ids: list[int]) -> dict[int, float]:
        assets = db.query(ImageAsset).filter(ImageAsset.id.in_(candidate_ids)).all()
        tokenized_docs = []
        id_list = []

        for a in assets:
            text = f"{a.caption or ''} {a.tags or ''}"
            tokenized_docs.append(text.lower().split())
            id_list.append(a.id)

        if not tokenized_docs:
            return {}

        bm25 = BM25Okapi(tokenized_docs)
        scores = bm25.get_scores(query.lower().split())
        if np.max(scores) > 0:
            scores = scores / np.max(scores)

        return {id_list[i]: float(scores[i]) for i in range(len(id_list))}

    def color_similarity_score(self, db: Session, candidate_ids: list[int], preferred_color: str | None) -> dict[int, float]:
        if preferred_color is None:
            return {i: 0.0 for i in candidate_ids}

        color_map = {
            "blue": np.array([60, 120, 220]),
            "red": np.array([220, 60, 60]),
            "green": np.array([60, 180, 80]),
            "yellow": np.array([230, 210, 70]),
            "white": np.array([240, 240, 240]),
            "black": np.array([20, 20, 20]),
        }
        target = color_map.get(preferred_color.lower())
        if target is None:
            return {i: 0.0 for i in candidate_ids}

        scores = {}
        assets = db.query(ImageAsset).filter(ImageAsset.id.in_(candidate_ids)).all()

        for a in assets:
            try:
                colors = json.loads(a.dominant_colors or "[]")
                best = 0.0
                for c in colors:
                    rgb = np.array(c["rgb"])
                    dist = np.linalg.norm(rgb - target) / 441.67
                    sim = (1.0 - dist) * float(c.get("ratio", 0.0))
                    best = max(best, sim)
                scores[a.id] = float(max(0.0, min(1.0, best)))
            except Exception:
                scores[a.id] = 0.0

        return scores

    def text_search(
        self,
        db: Session,
        query: str,
        top_k: int = 12,
        preferred_color: str | None = None,
        weights: dict | None = None
    ) -> dict:
        start = time.time()
        weights = weights or {"clip": 0.75, "caption": 0.15, "color": 0.10}

        index = self.load_or_create_index(db)
        qvec = self.embedding.encode_text(query)

        # 先召回更多候选，再混合重排
        raw = index.search(qvec, top_k=max(top_k * 4, 30))
        candidate_ids = [rid for rid, _ in raw]
        clip_scores = {rid: score for rid, score in raw}
        bm25_scores = self.caption_bm25_scores(db, query, candidate_ids)
        color_scores = self.color_similarity_score(db, candidate_ids, preferred_color)

        merged = []
        for rid in candidate_ids:
            score = (
                weights.get("clip", 0.75) * clip_scores.get(rid, 0.0)
                + weights.get("caption", 0.15) * bm25_scores.get(rid, 0.0)
                + weights.get("color", 0.10) * color_scores.get(rid, 0.0)
            )
            merged.append((rid, float(score)))

        merged.sort(key=lambda x: x[1], reverse=True)
        final = merged[:top_k]

        assets = db.query(ImageAsset).filter(ImageAsset.id.in_([x[0] for x in final])).all()
        amap = {a.id: a for a in assets}

        results = []
        for rid, score in final:
            a = amap[rid]
            results.append({
                "image_id": a.id,
                "filename": a.filename,
                "thumbnail_path": a.thumbnail_path,
                "caption": a.caption,
                "tags": json.loads(a.tags or "[]"),
                "score": score,
                "explain": self.make_explain(a, query, score, preferred_color)
            })

        latency_ms = (time.time() - start) * 1000
        return {
            "query": query,
            "latency_ms": latency_ms,
            "results": results
        }

    def image_search(self, db: Session, image_id: int, top_k: int = 12) -> dict:
        asset = db.query(ImageAsset).filter(ImageAsset.id == image_id).first()
        if asset is None:
            raise ValueError("image not found")

        if asset.clip_vector_path:
            qvec = np.load(asset.clip_vector_path)
        else:
            qvec = self.embedding.encode_image(asset.original_path)

        index = self.load_or_create_index(db)
        raw = index.search(qvec, top_k=top_k + 1)
        raw = [(rid, score) for rid, score in raw if rid != image_id][:top_k]

        ids = [x[0] for x in raw]
        assets = db.query(ImageAsset).filter(ImageAsset.id.in_(ids)).all()
        amap = {a.id: a for a in assets}

        results = []
        for rid, score in raw:
            a = amap[rid]
            results.append({
                "image_id": a.id,
                "filename": a.filename,
                "thumbnail_path": a.thumbnail_path,
                "caption": a.caption,
                "score": score,
                "explain": "该图片与查询图片在 CLIP 语义向量空间中余弦相似度较高。"
            })

        return {"query_image_id": image_id, "results": results}

    def make_explain(self, asset: ImageAsset, query: str, score: float, preferred_color: str | None) -> str:
        parts = [f"综合相似度为 {score:.3f}。"]
        if asset.caption:
            parts.append(f"图像描述为：{asset.caption}")
        if preferred_color:
            parts.append(f"Agent 检测到用户偏好 {preferred_color} 色调，因此加入颜色特征重排。")
        return " ".join(parts)
```

### 8.10 `backend/app/services/agent_service.py`

Agent 不必一开始接大模型 API。课程项目可先做成“规则意图识别 + 工具调用 + 模板解释”的可控 Agent。

```python
from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from app.services.retrieval_service import RetrievalService


@dataclass
class AgentDecision:
    intent: str
    tool: str
    arguments: dict[str, Any]
    reason: str


class VisionVaultAgent:
    def __init__(self):
        self.retrieval = RetrievalService()

    def parse_intent(self, message: str, top_k: int = 12) -> AgentDecision:
        msg = message.lower()

        preferred_color = None
        color_words = {
            "蓝": "blue", "blue": "blue",
            "红": "red", "red": "red",
            "绿": "green", "green": "green",
            "黄": "yellow", "yellow": "yellow",
            "白": "white", "white": "white",
            "黑": "black", "black": "black",
        }
        for key, value in color_words.items():
            if key in msg:
                preferred_color = value
                break

        if "相似" in msg or "类似" in msg or "similar" in msg:
            return AgentDecision(
                intent="similarity_search",
                tool="text_search",
                arguments={
                    "query": message,
                    "top_k": top_k,
                    "preferred_color": preferred_color,
                    "weights": {"clip": 0.85, "caption": 0.10, "color": 0.05}
                },
                reason="用户表达了相似图像需求，优先使用语义向量相似度。"
            )

        if "封面" in msg or "海报" in msg or "cover" in msg or "poster" in msg:
            return AgentDecision(
                intent="cover_selection",
                tool="text_search",
                arguments={
                    "query": message + " beautiful clean composition high quality",
                    "top_k": top_k,
                    "preferred_color": preferred_color,
                    "weights": {"clip": 0.70, "caption": 0.10, "color": 0.20}
                },
                reason="用户需要封面类图片，Agent 提高了颜色与整体语义权重。"
            )

        if "分类" in msg or "分组" in msg or "相册" in msg or "album" in msg:
            return AgentDecision(
                intent="album_generation",
                tool="album_cluster",
                arguments={"query": message, "top_k": top_k},
                reason="用户需要组织图片，Agent 应调用聚类相册工具。"
            )

        return AgentDecision(
            intent="general_search",
            tool="text_search",
            arguments={
                "query": message,
                "top_k": top_k,
                "preferred_color": preferred_color,
                "weights": {"clip": 0.75, "caption": 0.15, "color": 0.10}
            },
            reason="普通自然语言图像检索，使用 CLIP + 描述文本 + 颜色特征混合检索。"
        )

    def chat(self, db: Session, message: str, top_k: int = 12) -> dict:
        decision = self.parse_intent(message, top_k=top_k)

        if decision.tool == "text_search":
            result = self.retrieval.text_search(db=db, **decision.arguments)
            answer = (
                f"我将该请求识别为“{decision.intent}”。"
                f"{decision.reason}"
                f"本次调用工具：{decision.tool}。"
            )
            return {
                "answer": answer,
                "decision": decision.__dict__,
                "tool_calls": [
                    {"tool": decision.tool, "arguments": decision.arguments}
                ],
                "results": result["results"],
                "latency_ms": result["latency_ms"]
            }

        if decision.tool == "album_cluster":
            return {
                "answer": "我将该请求识别为相册组织任务。请调用聚类服务生成相册分组。",
                "decision": decision.__dict__,
                "tool_calls": [
                    {"tool": decision.tool, "arguments": decision.arguments}
                ],
                "results": []
            }

        raise ValueError(f"Unsupported tool: {decision.tool}")
```

### 8.11 `backend/app/api/images.py`

```python
import json
import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, File, UploadFile
from sqlalchemy.orm import Session
from PIL import Image

from app.config import settings
from app.database import get_db
from app.models import ImageAsset
from app.services.image_processing import create_thumbnail, extract_traditional_features
from app.services.caption_service import CaptionService
from app.services.embedding_service import EmbeddingService

router = APIRouter()


@router.post("/upload")
async def upload_images(files: list[UploadFile] = File(...), db: Session = Depends(get_db)):
    image_ids = []

    for file in files:
        suffix = Path(file.filename).suffix.lower()
        if suffix not in [".jpg", ".jpeg", ".png", ".webp"]:
            continue

        temp_path = settings.upload_dir / file.filename
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        with Image.open(temp_path) as im:
            width, height = im.size

        asset = ImageAsset(
            filename=file.filename,
            original_path=str(temp_path),
            width=width,
            height=height,
            file_size=temp_path.stat().st_size,
        )
        db.add(asset)
        db.commit()
        db.refresh(asset)

        thumb_path = settings.thumbnail_dir / f"{asset.id}_{file.filename}.jpg"
        create_thumbnail(str(temp_path), str(thumb_path), settings.thumbnail_size)

        features = extract_traditional_features(str(temp_path), settings.index_dir, asset.id)

        caption_service = CaptionService()
        try:
            caption = caption_service.generate_caption(str(temp_path))
            tags = caption_service.generate_tags_from_caption(caption)
        except Exception:
            caption = ""
            tags = []

        embedding = EmbeddingService()
        vec = embedding.encode_image(str(temp_path))
        vec_path = settings.index_dir / f"{asset.id}_clip.npy"
        import numpy as np
        np.save(vec_path, vec)

        asset.thumbnail_path = str(thumb_path)
        asset.caption = caption
        asset.tags = json.dumps(tags, ensure_ascii=False)
        asset.clip_vector_path = str(vec_path)
        asset.hsv_hist_path = features["hsv_hist_path"]
        asset.lbp_hist_path = features["lbp_hist_path"]
        asset.edge_path = features["edge_path"]
        asset.dominant_colors = features["dominant_colors"]

        db.add(asset)
        db.commit()
        image_ids.append(asset.id)

    return {"success": True, "image_ids": image_ids, "message": f"uploaded {len(image_ids)} images"}


@router.get("")
def list_images(limit: int = 50, offset: int = 0, db: Session = Depends(get_db)):
    assets = db.query(ImageAsset).offset(offset).limit(limit).all()
    return [
        {
            "id": a.id,
            "filename": a.filename,
            "thumbnail_path": a.thumbnail_path,
            "caption": a.caption,
            "tags": json.loads(a.tags or "[]"),
            "width": a.width,
            "height": a.height
        }
        for a in assets
    ]
```

### 8.12 `backend/app/api/search.py`

```python
from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.database import get_db
from app.services.retrieval_service import RetrievalService

router = APIRouter()
service = RetrievalService()


class TextSearchRequest(BaseModel):
    query: str
    top_k: int = 12
    preferred_color: str | None = None
    weights: dict | None = None


class ImageSearchRequest(BaseModel):
    image_id: int
    top_k: int = 12


@router.post("/text")
def text_search(req: TextSearchRequest, db: Session = Depends(get_db)):
    return service.text_search(
        db=db,
        query=req.query,
        top_k=req.top_k,
        preferred_color=req.preferred_color,
        weights=req.weights
    )


@router.post("/image")
def image_search(req: ImageSearchRequest, db: Session = Depends(get_db)):
    return service.image_search(db=db, image_id=req.image_id, top_k=req.top_k)


@router.post("/build-index")
def build_index(db: Session = Depends(get_db)):
    return service.build_clip_index(db)
```

### 8.13 `backend/app/api/agent.py`

```python
from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.database import get_db
from app.services.agent_service import VisionVaultAgent

router = APIRouter()
agent = VisionVaultAgent()


class AgentChatRequest(BaseModel):
    message: str
    top_k: int = 12


@router.post("/chat")
def chat(req: AgentChatRequest, db: Session = Depends(get_db)):
    return agent.chat(db=db, message=req.message, top_k=req.top_k)
```

---

## 9. 前端页面设计

### 9.1 页面风格

整体风格建议：

- 暗色背景；
- 卡片式图片瀑布流；
- 搜索框居中；
- Agent 对话窗口右侧悬浮；
- 图像结果卡片显示相似度、描述、标签；
- 详情页显示颜色分布、边缘图和检索解释。

### 9.2 前端 API Client

```typescript
// frontend/src/api/client.ts
import axios from "axios";

export const api = axios.create({
  baseURL: "http://localhost:8000/api",
});

export async function uploadImages(files: File[]) {
  const formData = new FormData();
  files.forEach((file) => formData.append("files", file));
  const res = await api.post("/images/upload", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return res.data;
}

export async function listImages() {
  const res = await api.get("/images");
  return res.data;
}

export async function textSearch(query: string, topK = 12) {
  const res = await api.post("/search/text", {
    query,
    top_k: topK,
  });
  return res.data;
}

export async function agentChat(message: string, topK = 12) {
  const res = await api.post("/agent/chat", {
    message,
    top_k: topK,
  });
  return res.data;
}
```

### 9.3 首页结构

```tsx
// frontend/src/App.tsx
import { useState } from "react";
import { UploadDropzone } from "./components/UploadDropzone";
import { SearchBar } from "./components/SearchBar";
import { ResultGrid } from "./components/ResultGrid";
import { AgentPanel } from "./components/AgentPanel";
import { textSearch } from "./api/client";

export default function App() {
  const [results, setResults] = useState<any[]>([]);
  const [answer, setAnswer] = useState("");

  async function handleSearch(query: string) {
    const data = await textSearch(query, 12);
    setResults(data.results);
    setAnswer(`检索完成，用时 ${data.latency_ms.toFixed(1)} ms`);
  }

  return (
    <main className="min-h-screen bg-zinc-950 text-zinc-50">
      <section className="mx-auto max-w-6xl px-6 py-10">
        <div className="mb-10">
          <h1 className="text-4xl font-bold tracking-tight">
            VisionVault Agent
          </h1>
          <p className="mt-3 text-zinc-400">
            面向个人图像库的多模态智能检索 Agent 系统
          </p>
        </div>

        <div className="grid gap-6 lg:grid-cols-[1fr_360px]">
          <div className="space-y-6">
            <UploadDropzone />
            <SearchBar onSearch={handleSearch} />
            {answer && <p className="text-sm text-zinc-400">{answer}</p>}
            <ResultGrid results={results} />
          </div>

          <AgentPanel onResults={setResults} />
        </div>
      </section>
    </main>
  );
}
```

### 9.4 图片卡片

```tsx
// frontend/src/components/ImageCard.tsx
export function ImageCard({ item }: { item: any }) {
  return (
    <div className="overflow-hidden rounded-2xl border border-zinc-800 bg-zinc-900 shadow">
      <img
        src={`http://localhost:8000/${item.thumbnail_path}`}
        alt={item.caption || item.filename}
        className="h-56 w-full object-cover"
      />
      <div className="space-y-2 p-4">
        <div className="flex items-center justify-between">
          <p className="text-sm font-medium">{item.filename}</p>
          <span className="rounded-full bg-zinc-800 px-2 py-1 text-xs">
            {item.score?.toFixed?.(3)}
          </span>
        </div>
        <p className="line-clamp-2 text-sm text-zinc-400">
          {item.caption || "No caption"}
        </p>
        <div className="flex flex-wrap gap-1">
          {(item.tags || []).slice(0, 5).map((tag: string) => (
            <span key={tag} className="rounded-full bg-zinc-800 px-2 py-1 text-xs text-zinc-300">
              {tag}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}
```

### 9.5 Agent 面板

```tsx
// frontend/src/components/AgentPanel.tsx
import { useState } from "react";
import { agentChat } from "../api/client";

export function AgentPanel({ onResults }: { onResults: (x: any[]) => void }) {
  const [message, setMessage] = useState("");
  const [answer, setAnswer] = useState("");
  const [toolCalls, setToolCalls] = useState<any[]>([]);

  async function send() {
    if (!message.trim()) return;
    const data = await agentChat(message, 12);
    setAnswer(data.answer);
    setToolCalls(data.tool_calls || []);
    onResults(data.results || []);
  }

  return (
    <aside className="rounded-2xl border border-zinc-800 bg-zinc-900 p-5">
      <h2 className="text-lg font-semibold">检索 Agent</h2>
      <p className="mt-1 text-sm text-zinc-400">
        输入复杂需求，Agent 会自动选择检索工具。
      </p>

      <textarea
        value={message}
        onChange={(e) => setMessage(e.target.value)}
        placeholder="例如：找出适合做旅游封面的蓝色系风景图"
        className="mt-4 h-28 w-full rounded-xl border border-zinc-800 bg-zinc-950 p-3 text-sm outline-none"
      />

      <button
        onClick={send}
        className="mt-3 w-full rounded-xl bg-white px-4 py-2 text-sm font-medium text-zinc-950"
      >
        发送给 Agent
      </button>

      {answer && (
        <div className="mt-5 rounded-xl bg-zinc-950 p-3 text-sm text-zinc-300">
          {answer}
        </div>
      )}

      {toolCalls.length > 0 && (
        <div className="mt-4 space-y-2">
          <p className="text-xs text-zinc-500">Tool Calls</p>
          {toolCalls.map((call, idx) => (
            <pre key={idx} className="overflow-auto rounded-xl bg-zinc-950 p-3 text-xs text-zinc-400">
              {JSON.stringify(call, null, 2)}
            </pre>
          ))}
        </div>
      )}
    </aside>
  );
}
```

---

## 10. 实验设计

### 10.1 数据集

报告中可以使用两类数据：

1. 小规模自建数据集：从公开图片或个人图片中整理 100～300 张，按类别分为风景、人物、交通、动物、建筑、食物等。
2. 公开数据集子集：使用 COCO、Flickr8k 或其他图文对数据集的一个小子集。

注意：期末提交不需要提交数据集，因此报告中只说明数据来源、数量、类别、划分方式即可。

建议实验数据构成：

```text
总图片数：300 张
类别数：6 类
每类：约 50 张
类别：landscape / city / animal / food / vehicle / people
文本查询：每类设计 5 个查询，共 30 个查询
以图搜图查询：每类选 5 张，共 30 张查询图
```

### 10.2 评价指标

文本检索指标：

- Recall@1
- Recall@5
- Recall@10
- mAP
- MRR

效率指标：

- 平均检索延迟 ms
- 建库时间 s
- 单张图片特征提取时间 s
- 平均上传处理时间 s

用户体验指标：

- 搜索结果是否有解释；
- Agent 是否正确选择工具；
- 页面是否可交互；
- 是否支持多轮检索。

### 10.3 消融实验

至少做 4 组：

| 方法 | 特征 / 模块 | 目的 |
|---|---|---|
| 传统特征检索 | HSV + LBP | 验证传统图像处理特征效果 |
| CLIP 检索 | CLIP image-text embedding | 验证语义检索能力 |
| 混合检索 | CLIP + BM25 caption + color | 验证多特征融合 |
| Agent 重排 | 混合检索 + 意图解析 + 权重调整 | 验证 Agent 创新模块 |

### 10.4 实验脚本框架

```python
# backend/scripts/run_experiments.py
import csv
import time
from app.database import SessionLocal
from app.services.retrieval_service import RetrievalService


queries = [
    {"query": "blue sea and sky", "positive_category": "landscape"},
    {"query": "food on a table", "positive_category": "food"},
    {"query": "cars on the street", "positive_category": "vehicle"},
]


def recall_at_k(results, gt_ids, k):
    pred_ids = [r["image_id"] for r in results[:k]]
    return int(any(x in gt_ids for x in pred_ids))


def reciprocal_rank(results, gt_ids):
    for i, r in enumerate(results):
        if r["image_id"] in gt_ids:
            return 1.0 / (i + 1)
    return 0.0


def main():
    db = SessionLocal()
    service = RetrievalService()

    rows = []
    for item in queries:
        query = item["query"]
        gt_ids = load_ground_truth_ids(item["positive_category"])

        start = time.time()
        output = service.text_search(db, query=query, top_k=10)
        latency = (time.time() - start) * 1000

        rows.append({
            "query": query,
            "recall@1": recall_at_k(output["results"], gt_ids, 1),
            "recall@5": recall_at_k(output["results"], gt_ids, 5),
            "recall@10": recall_at_k(output["results"], gt_ids, 10),
            "mrr": reciprocal_rank(output["results"], gt_ids),
            "latency_ms": latency,
        })

    with open("backend/data/exports/experiment_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load_ground_truth_ids(category):
    # 简化实现：从手工标注的 JSON 中读取
    # 格式：{"landscape": [1, 2, 3], "food": [8, 9, 10]}
    import json
    with open("backend/data/exports/ground_truth.json", "r", encoding="utf-8") as f:
        gt = json.load(f)
    return set(gt.get(category, []))


if __name__ == "__main__":
    main()
```

---

## 11. 完成路径

### 第 1 阶段：系统骨架

目标：前后端跑通。

任务：

1. 建立仓库结构。
2. 实现 FastAPI 基础服务。
3. 实现 React 首页。
4. 实现图片上传接口。
5. 实现图库展示。
6. 静态资源访问正常。

验收：

- 浏览器能打开首页。
- 能上传图片。
- 图片能在图库显示。

### 第 2 阶段：图像处理与特征提取

目标：体现数字图像处理课程内容。

任务：

1. 实现缩略图生成。
2. 实现 HSV 颜色直方图。
3. 实现 LBP 纹理特征。
4. 实现 Canny 边缘图。
5. 实现 ORB 局部特征提取。
6. 在图像详情页显示颜色主色和边缘图。

验收：

- 每张图都有传统特征文件。
- 页面可显示图像主色和边缘检测结果。

### 第 3 阶段：深度语义检索

目标：实现文本搜图和以图搜图。

任务：

1. 接入 CLIP。
2. 上传图片时保存图像 embedding。
3. 构建 FAISS 索引。
4. 实现文本检索接口。
5. 实现以图搜图接口。
6. 前端展示检索结果和相似度。

验收：

- 输入“dog”“car”“food”等词能搜到对应图片。
- 点击某张图片能找到相似图片。

### 第 4 阶段：图像描述与混合检索

目标：增强内容理解。

任务：

1. 接入 BLIP 生成 caption。
2. 从 caption 中提取 tags。
3. 实现 BM25 文本检索。
4. 实现 CLIP + BM25 + 颜色特征混合重排。
5. 搜索结果显示解释文本。

验收：

- 每张图有 caption。
- 检索结果有“为什么命中”的解释。
- “蓝色风景”“红色食物”等查询能体现颜色过滤效果。

### 第 5 阶段：Agent 化

目标：让系统具备智能体特征。

任务：

1. 实现规则式意图识别。
2. 实现工具注册：
   - text_search
   - image_search
   - rerank_by_color
   - album_cluster
   - explain_results
3. 前端 Agent 对话框。
4. 显示 tool calls。
5. 支持复杂查询自动调权重。

验收：

- 输入“找适合做封面的蓝色系风景图”，Agent 会显示调用文本检索 + 颜色重排。
- 输入“把图片分组做相册”，Agent 会调用聚类工具。
- 页面能展示 Agent 的工具调用过程。

### 第 6 阶段：实验与报告

目标：形成可提交材料。

任务：

1. 整理 100～300 张图片。
2. 手工设计 30 个查询和 ground truth。
3. 实现实验脚本。
4. 输出 Recall@K、mAP、MRR、延迟。
5. 做消融实验表格。
6. 截图首页、检索页、Agent 页、解释页、实验页。
7. 按期末考核要求写报告。

验收：

- 有完整实验表格。
- 有可视化图。
- 有报告目录和内容。
- 有代码和 README。

---

## 12. 创新点设计

报告中可以写 4 个创新点：

### 12.1 从“图像搜索”升级为“检索 Agent”

传统图像检索系统通常只接收一个查询并返回结果。本系统引入 Agent 结构，将用户自然语言请求解析为检索意图，并自动选择文本检索、颜色重排、相似图检索、聚类相册等工具。

### 12.2 多特征融合检索

系统不是只用单一深度模型，而是融合：

- CLIP 语义特征；
- BLIP 图像描述文本；
- BM25 关键词匹配；
- HSV 颜色直方图；
- LBP 纹理特征；
- Canny 边缘信息。

这样既能体现深度学习语义理解，又能保留数字图像处理课程中的传统特征方法。

### 12.3 可解释检索结果

每个检索结果不仅给出相似度，还给出命中原因，例如：

- 图像描述中出现了与查询相关的概念；
- 主色调与用户要求一致；
- 语义向量相似度较高；
- 与查询图像在构图或内容上相似。

### 12.4 自动相册组织

系统可以根据图像 embedding 聚类，将图片自动组织为多个主题相册，使检索系统从“查找工具”扩展为“图像资产管理助手”。

---

## 13. 报告框架与各节内容

报告目录必须对应期末考核要求。建议目录如下。

# 基于图像描述与多模态特征融合的智能图像检索 Agent 系统设计与实现

## 摘要

写 250～400 字。内容包括：

- 本课程设计针对个人图像库管理和内容检索需求；
- 设计并实现一个基于图像描述和多模态特征融合的智能检索系统；
- 系统融合传统图像处理特征和深度视觉语言模型；
- 引入检索 Agent，实现自然语言任务解析、工具调用和结果解释；
- 实验表明系统能完成文本搜图、以图搜图和相册组织，具有较好的检索准确率和交互体验。

关键词：

> 图像检索；图像描述；CLIP；FAISS；多模态 Agent；数字图像处理

---

## 1. 应用背景与重要性

对应要求：**算法在生产和生活中的应用背景、重要性**

建议内容：

1. 图像数据增长背景：
   - 手机、监控、社交平台、科研数据中图片数量快速增加；
   - 传统文件名和文件夹管理方式难以满足语义检索需求。

2. 生产生活应用：
   - 个人相册管理；
   - 电商商品图检索；
   - 新闻媒体素材管理；
   - 工业缺陷图像检索；
   - 医学和遥感图像档案检索。

3. 传统检索问题：
   - 依赖人工标注；
   - 无法理解“蓝色海边”“适合做封面”“类似这张构图”等自然语言表达；
   - 纯关键词检索不能处理图像内容。

4. 本项目价值：
   - 利用图像描述和多模态特征建立图像内容索引；
   - 用 Agent 提升交互体验；
   - 使用户可以用自然语言管理图片库。

可写示例段落：

```text
随着移动设备和网络平台的发展，图像已经成为生产和生活中最常见的数据形式之一。传统图像管理方式主要依赖文件名、时间和人工文件夹分类，当图片数量增加后，用户很难通过这些浅层信息快速找到目标图片。因此，构建能够理解图像内容并支持自然语言检索的智能图像搜索系统具有重要意义。本课程设计面向个人图像库管理场景，设计了一个融合图像描述、传统视觉特征和深度语义特征的多模态检索 Agent 系统，使用户能够通过自然语言完成图像搜索、相似图查找和自动相册组织。
```

---

## 2. 算法描述

对应要求：**算法描述，若使用已有算法，应注明出处文献**

建议分为以下小节。

### 2.1 系统流程

写整体 pipeline：

```text
图片输入 → 图像预处理 → 传统特征提取 → 深度语义特征提取 → 图像描述生成 → 向量索引构建 → 用户查询解析 → 多模态检索 → Agent 重排 → 结果展示与解释
```

### 2.2 图像预处理

写：

- 统一 RGB 格式；
- 尺寸归一化；
- 缩略图生成；
- 高斯滤波用于降低噪声；
- Canny 边缘检测用于边缘结构展示。

### 2.3 传统图像特征

写三类：

1. HSV 颜色直方图：
   - 表征图像颜色分布；
   - 适合处理“蓝色系”“红色物体”等查询。

2. LBP 纹理特征：
   - 描述局部纹理模式；
   - 可区分草地、建筑、食物等纹理差异。

3. ORB 局部特征：
   - 用于局部特征点提取；
   - 可用于相似图像结构分析。

### 2.4 深度语义特征

写：

- 使用 CLIP 将图像和文本映射到统一语义空间；
- 文本查询和图像向量之间通过余弦相似度计算相关性；
- 使用 FAISS 建立向量索引，提高检索效率。

公式：

```text
sim(q, x_i) = cosine(f_text(q), f_img(x_i))
```

其中：

- `q` 为文本查询；
- `x_i` 为第 i 张图片；
- `f_text` 为文本编码器；
- `f_img` 为图像编码器。

### 2.5 图像描述生成

写：

- 使用图像描述模型生成 caption；
- 从 caption 中提取关键词标签；
- 作为补充文本索引；
- 结合 BM25 进行关键词匹配。

### 2.6 多特征融合重排

建议写公式：

```text
Score(i) = α S_clip(i) + β S_caption(i) + γ S_color(i) + δ S_texture(i)
```

其中：

- `S_clip`：图文语义相似度；
- `S_caption`：描述文本 BM25 匹配分数；
- `S_color`：颜色偏好相似度；
- `S_texture`：纹理相似度；
- `α, β, γ, δ`：权重，由查询类型或 Agent 意图动态调整。

### 2.7 检索 Agent

写：

- Agent 对用户输入进行意图识别；
- 根据意图调用不同工具；
- 返回工具调用过程和解释。

工具包括：

| 工具 | 作用 |
|---|---|
| text_search | 文本搜图 |
| image_search | 以图搜图 |
| rerank_by_color | 按颜色偏好重排 |
| album_cluster | 自动相册分组 |
| explain_results | 生成结果解释 |

---

## 3. 创新描述

对应要求：**创新描述**

建议写：

### 3.1 多模态检索 Agent

本系统不是简单搜索框，而是引入 Agent 结构。Agent 能够识别“找图”“相似图”“封面图”“相册分组”等不同意图，并自动选择不同算法工具。

### 3.2 传统图像处理与深度学习融合

系统同时使用 HSV、LBP、Canny、ORB 等传统图像处理特征，以及 CLIP、BLIP 等深度模型，使课程算法内容和现代多模态方法结合。

### 3.3 查询自适应权重

对不同查询自动调整权重。例如：

- “蓝色系风景图”：提高颜色权重；
- “和这张图片相似”：提高 CLIP 图像向量权重；
- “适合做封面”：提高语义和主色调权重；
- “纹理相似”：提高 LBP 权重。

### 3.4 可解释搜索结果

系统不仅返回图片，还展示命中原因，包括 caption、tag、颜色分布、相似度分数和 Agent 工具调用过程。

### 3.5 自动相册生成

通过图像 embedding 聚类，将图片自动分为多个主题相册，实现从搜索系统到图像管理系统的扩展。

---

## 4. 数据集描述、实验结果与分析

对应要求：**数据集描述、实验结果与分析**

### 4.1 数据集描述

写：

```text
实验选取 300 张图片构成测试图像库，包含风景、城市、动物、食物、交通、人物 6 个类别，每类约 50 张。图片统一转换为 RGB 格式，并缩放到最长边不超过 1024 像素。系统不依赖人工输入标题，而是在上传阶段自动生成图像描述和视觉特征。
```

也可以写：

```text
由于课程提交要求不提交数据集，本文仅在报告中说明数据来源、规模和类别分布。
```

### 4.2 实验设置

写：

- 文本查询 30 条；
- 每个类别 5 条；
- 以图搜图查询 30 张；
- Top-K = 1, 5, 10；
- 指标：Recall@K、mAP、MRR、平均延迟。

### 4.3 实验结果表格

建议表 1：不同方法的检索准确率。

| 方法 | Recall@1 | Recall@5 | Recall@10 | mAP | MRR |
|---|---:|---:|---:|---:|---:|
| HSV + LBP |  |  |  |  |  |
| CLIP |  |  |  |  |  |
| CLIP + Caption |  |  |  |  |  |
| 混合检索 |  |  |  |  |  |
| Agent 重排 |  |  |  |  |  |

建议表 2：效率分析。

| 模块 | 平均耗时 |
|---|---:|
| 单张图片预处理 |  |
| 单张图片特征提取 |  |
| 建立 300 张图片索引 |  |
| 文本检索平均延迟 |  |
| 以图搜图平均延迟 |  |

### 4.4 结果分析

写法：

1. 传统特征方法在颜色明确的查询上有效，但语义理解能力不足。
2. CLIP 检索能够较好理解自然语言查询，Recall@K 明显提升。
3. 加入 caption 后，对具体物体和场景的匹配更加稳定。
4. 混合检索在复杂查询上效果更好。
5. Agent 重排对“蓝色系”“封面图”“相册分组”等高层需求更友好。
6. 系统在小规模图片库上能达到实时交互效果。

### 4.5 可视化展示

报告中放以下图：

1. 系统首页截图；
2. 图片上传与图库截图；
3. 文本搜图截图；
4. Agent 工具调用截图；
5. 图像详情解释截图；
6. 聚类相册截图；
7. Recall@K 柱状图；
8. 消融实验表格；
9. 检索延迟曲线。

---

## 5. 实践总结与心得体会

对应要求：**实践总结、心得体会**

建议写：

1. 工程实现层面：
   - 前后端分离；
   - 图片静态资源管理；
   - 模型推理较耗时，需要缓存；
   - FAISS 索引能显著提升检索效率。

2. 算法理解层面：
   - 传统图像特征适合低层视觉属性；
   - 深度语义特征适合自然语言检索；
   - 单一特征难以覆盖所有场景；
   - 多特征融合更稳健。

3. Agent 设计层面：
   - Agent 的核心不只是聊天，而是“理解任务并调用工具”；
   - 显示 tool calls 可以提升系统可解释性；
   - 规则式 Agent 在课程项目中更可控，更容易复现。

4. 不足与改进：
   - 数据集规模较小；
   - caption 可能存在错误；
   - 中文查询可以进一步优化；
   - 后续可加入 OCR、目标检测、区域级检索和多轮反馈学习。

可写示例：

```text
通过本次课程设计，我对图像检索系统的完整流程有了更深入的理解。传统图像处理方法能够有效描述颜色、纹理和边缘等低层视觉信息，但在复杂语义查询中存在局限；深度视觉语言模型能够建立文本与图像之间的语义联系，但对颜色、构图等细节控制不一定稳定。因此，本系统采用多特征融合方式，并通过 Agent 根据用户意图动态调整检索策略。实践过程中，我也认识到一个可用的图像检索系统不仅需要算法准确，还需要良好的工程架构、缓存机制和交互设计。
```

---

## 6. 参考文献

建议报告中至少引用以下类型文献：

1. CLIP 论文；
2. BLIP 论文；
3. FAISS 论文；
4. Canny 边缘检测；
5. LBP 纹理特征；
6. ORB 局部特征；
7. BM25 / 信息检索相关文献；
8. 课程教材或课件。

参考文献格式示例：

```text
[1] Radford A, Kim J W, Hallacy C, et al. Learning Transferable Visual Models From Natural Language Supervision[C]. ICML, 2021.
[2] Li J, Li D, Xiong C, Hoi S. BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation[C]. ICML, 2022.
[3] Johnson J, Douze M, Jégou H. Billion-scale similarity search with GPUs[J]. IEEE Transactions on Big Data, 2019.
[4] Canny J. A Computational Approach to Edge Detection[J]. IEEE Transactions on Pattern Analysis and Machine Intelligence, 1986.
[5] Ojala T, Pietikäinen M, Mäenpää T. Multiresolution gray-scale and rotation invariant texture classification with local binary patterns[J]. IEEE TPAMI, 2002.
[6] Rublee E, Rabaud V, Konolige K, Bradski G. ORB: An efficient alternative to SIFT or SURF[C]. ICCV, 2011.
```

---

## 14. README 运行说明

Codex 实现时请写入 README。

```bash
# 1. 后端
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows 使用 .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# 2. 前端
cd frontend
npm install
npm run dev

# 3. 访问
http://localhost:5173
```

`backend/requirements.txt` 建议：

```text
fastapi
uvicorn
python-multipart
sqlalchemy
pydantic-settings
pillow
opencv-python
numpy
scikit-learn
faiss-cpu
sentence-transformers
transformers
torch
rank-bm25
```

---

## 15. Codex 实现时的注意事项

1. 先保证最小版本跑通，不要一开始追求所有高级功能。
2. 如果 BLIP 或 CLIP 模型下载失败，先写 fallback：
   - caption 为空；
   - embedding 用随机向量或传统特征临时替代；
   - 但代码结构保留模型接口。
3. 图片路径返回前端时要确保能被浏览器访问。
4. FastAPI 需要挂载静态目录：

```python
from fastapi.staticfiles import StaticFiles
app.mount("/data", StaticFiles(directory="data"), name="data")
```

5. 前端显示图片时，如果后端返回 `backend/data/thumbnails/xxx.jpg`，需要统一转换为 `/data/thumbnails/xxx.jpg`。
6. 上传图片后应自动提取特征；如果耗时太长，可以改为后台任务或点击“构建索引”。
7. 搜索前如果索引不存在，要自动构建或提示用户构建。
8. 所有接口都要处理异常，避免页面直接崩溃。
9. 实验脚本要和系统共用同一套检索服务，避免报告结果与实际系统不一致。
10. 最终交付至少包含：
    - 源代码；
    - README；
    - 实验结果；
    - 报告；
    - 系统运行截图。
