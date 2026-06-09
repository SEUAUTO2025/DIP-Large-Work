# VisionVault Agent

面向个人图像库的多模态智能检索 Agent 系统。项目包含 FastAPI 后端、React/Vite 前端、CLIP/BLIP 本地模型推理、FAISS 向量索引、传统图像特征、规则式 Agent、自动相册聚类和 COCO 2017 实验流程。

## 功能

- 图片上传、缩略图生成、图库浏览
- CLIP 文本搜图和以图搜图
- BLIP 英文 caption 生成
- HSV、LBP、Canny、ORB 传统图像特征
- caption BM25、颜色意图、混合重排
- 规则式 Agent 工具调用和结果解释
- 基于 CLIP embedding 的自动相册聚类
- COCO 2017 val 官方 caption-to-image 检索实验：R@1、R@5、R@10、MRR、rank 统计、JSON/CSV 导出

## 本地模型权重

系统是完整模型版本，不使用随机 fallback。缺少模型时后端可以启动，但构建索引、检索、caption、Agent 检索会返回 `MODEL_WEIGHTS_MISSING`。

下载并放置：

```text
backend/models/openai/clip-vit-base-patch32/
backend/models/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/
backend/models/Salesforce/blip-image-captioning-base/
```

下载链接：

- CLIP ViT-B/32: https://huggingface.co/openai/clip-vit-base-patch32
- CLIP ViT-H/14 LAION: https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K
- BLIP: https://huggingface.co/Salesforce/blip-image-captioning-base

可通过 `.env` 选择默认 CLIP：

```text
CLIP_MODEL=openai-vit-b-32
# 或
CLIP_MODEL=laion-vit-h-14
```

也可以在脚本中临时指定模型。

## COCO 2017 实验数据

只支持 COCO 2017 val 固定结构：

```text
backend/data/coco/
  val2017/
  annotations/
    captions_val2017.json
    instances_val2017.json
```

下载链接：

- val2017 images: http://images.cocodataset.org/zips/val2017.zip
- annotations_trainval2017: http://images.cocodataset.org/annotations/annotations_trainval2017.zip

## 本地运行

后端：

```powershell
cd backend
conda activate visionvault
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

前端：

```powershell
cd frontend
npm install
npm run dev
```

访问：

```text
http://localhost:5173
http://localhost:8000/docs
```

## 常用脚本

导入 COCO 2017 val 子集：

```powershell
cd backend
python scripts/import_coco_subset.py --limit 5000 --seed 20260601
```

构建 CLIP/BLIP 索引：

```powershell
python scripts/build_index.py
```

切换到 ViT-H/14 后需要重建 CLIP 向量：

```powershell
python scripts/build_index.py --clip-model laion-vit-h-14 --force-clip
```

运行 COCO caption-to-image 检索实验：

```powershell
python scripts/run_experiments.py --limit 5000 --workers 5
python scripts/run_experiments.py --limit 5000 --workers 5 --clip-model laion-vit-h-14
```

导出结果位于：

```text
backend/data/exports/coco_caption_retrieval.json
backend/data/exports/coco_caption_retrieval.csv
```
