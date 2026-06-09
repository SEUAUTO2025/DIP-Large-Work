# COCO2017 Caption Retrieval 可视化与分析实现说明

本文档面向 Codex，用于实现 COCO2017 上基于 CLIP 的 text-to-image retrieval 可视化与分析。目标是围绕 caption → image 检索任务，生成前九类图表与案例分析结果。

## 0. 实验设定

### 0.1 任务定义

任务为 text-to-image retrieval：给定一条 COCO caption，模型需要在候选图像库中检索其对应的原图。

默认评估集：

```text
COCO val2017
图像数量：5000
caption 数量：约 25000，每张图通常 5 条 caption
```

对于每条 caption query：

```text
候选集合：val2017 全部 5000 张图片
正样本：该 caption 对应的 image_id
负样本：其他图片
```

### 0.2 输入文件结构

建议目录结构：

```text
project_root/
├── data/
│   └── coco2017/
│       ├── val2017/
│       │   ├── 000000000139.jpg
│       │   ├── ...
│       └── annotations/
│           ├── captions_val2017.json
│           └── instances_val2017.json
├── outputs/
│   ├── cache/
│   ├── figures/
│   └── reports/
└── scripts/
```

### 0.3 模型输入

至少支持两个模型结果：

```text
zero_shot: 原始 CLIP
fine_tuned: 微调后的 CLIP，可选
```

如果还没有微调模型，可以先只实现 `zero_shot`，后续通过参数扩展到多个模型对比。

### 0.4 推荐依赖

```bash
pip install torch torchvision transformers pillow tqdm numpy pandas matplotlib seaborn scikit-learn umap-learn pycocotools
```

如果不希望使用 seaborn，可全部用 matplotlib 实现。

## 1. 统一缓存与基础数据结构

所有图表都依赖统一的检索结果缓存。不要每张图重复计算 CLIP embedding。

### 1.1 需要缓存的对象

建议保存到：

```text
outputs/cache/
├── image_meta_val2017.json
├── caption_meta_val2017.json
├── image_embeddings_{model_name}.npy
├── text_embeddings_{model_name}.npy
├── similarity_{model_name}.npy
└── retrieval_ranks_{model_name}.csv
```

### 1.2 `caption_meta_val2017.json`

每条 caption 一条记录：

```json
{
  "caption_id": 770337,
  "image_id": 391895,
  "file_name": "000000391895.jpg",
  "caption": "A man with a red helmet on a small moped on a dirt road.",
  "caption_index_in_image": 0
}
```

### 1.3 `image_meta_val2017.json`

每张图一条记录：

```json
{
  "image_id": 391895,
  "file_name": "000000391895.jpg",
  "height": 360,
  "width": 640,
  "categories": ["person", "motorcycle"],
  "num_instances": 3,
  "num_categories": 2
}
```

其中 `categories`、`num_instances`、`num_categories` 由 `instances_val2017.json` 解析得到。

### 1.4 `similarity_{model_name}.npy`

形状：

```text
[num_captions, num_images]
```

第 `i, j` 个元素表示第 `i` 条 caption 与第 `j` 张图的相似度。

要求：

```text
1. image_embeddings 和 text_embeddings 均做 L2 normalize。
2. similarity = text_embeddings @ image_embeddings.T。
3. image 顺序必须与 image_meta 顺序一致。
4. caption 顺序必须与 caption_meta 顺序一致。
```

### 1.5 `retrieval_ranks_{model_name}.csv`

每条 caption 一行：

```csv
caption_id,image_id,file_name,caption,rank,top1_image_id,top1_file_name,top1_score,gt_score,caption_length
770337,391895,000000391895.jpg,"A man ...",1,391895,000000391895.jpg,0.331,0.331,13
```

`rank` 从 1 开始。

### 1.6 核心函数接口建议

```python
def load_coco_caption_meta(captions_json_path, image_dir):
    """Return caption_meta, image_meta_basic."""


def load_coco_instance_meta(instances_json_path):
    """Return dict[image_id] -> categories, num_instances, num_categories."""


def encode_images(model, processor, image_meta, image_dir, batch_size, device):
    """Return normalized image embeddings, shape [num_images, dim]."""


def encode_captions(model, processor, caption_meta, batch_size, device):
    """Return normalized text embeddings, shape [num_captions, dim]."""


def compute_similarity(text_embeddings, image_embeddings):
    """Return similarity matrix, shape [num_captions, num_images]."""


def compute_retrieval_ranks(similarity, caption_meta, image_meta):
    """Return retrieval rank dataframe for all captions."""
```

## 2. Figure 1：Top-K 检索结果网格图

### 2.1 目的

直观展示每条 caption query 的 Top-K 检索结果，并标出正确图片。适合放在 qualitative results 部分。

### 2.2 输入

```text
similarity_{model_name}.npy
caption_meta_val2017.json
image_meta_val2017.json
val2017 图像文件夹
```

### 2.3 选择样本策略

建议支持三种模式：

```text
best: 正确图片 rank 很靠前的成功样本，例如 rank <= 3
medium: 正确图片 rank 在 10 到 50 之间的样本
failure: 正确图片 rank > 500 的失败样本
```

也可以指定 caption_id。

### 2.4 图像布局

每一行对应一个 caption query。

```text
左侧：caption 文本 + GT rank
右侧：Top-K 图片，默认 K=5 或 K=10
```

每张返回图片下方显示：

```text
Top-k 位置
image_id
similarity score
是否为 GT
```

正确图片建议用绿色边框或标题标记 `GT`；错误图片用普通边框。

### 2.5 输出

```text
outputs/figures/fig1_topk_grid_{model_name}_{mode}.png
outputs/reports/fig1_topk_cases_{model_name}_{mode}.csv
```

CSV 保存每个 query 的 Top-K 结果，方便写报告。

### 2.6 实现函数

```python
def plot_topk_retrieval_grid(
    similarity,
    caption_meta,
    image_meta,
    image_dir,
    selected_caption_indices,
    k=5,
    save_path="outputs/figures/fig1_topk_grid.png",
):
    """Plot top-k retrieved images for selected captions."""
```

### 2.7 注意事项

COCO caption 可能较长，matplotlib 标题需要自动换行。建议使用 `textwrap.fill(caption, width=60)`。

## 3. Figure 2：同一张图 5 条 caption 的检索一致性图

### 3.1 目的

衡量同一张图的不同 caption 表达是否能稳定检索到该图。该图突出 COCO 每图 5 条 caption 的特点。

### 3.2 输入

```text
retrieval_ranks_{model_name}.csv
caption_meta_val2017.json
```

### 3.3 计算逻辑

对每个 image_id，收集其 5 条 caption 的 rank：

```text
ranks_i = [r_i1, r_i2, r_i3, r_i4, r_i5]
```

计算：

```text
mean_rank_i = mean(ranks_i)
std_rank_i = std(ranks_i)
min_rank_i = min(ranks_i)
max_rank_i = max(ranks_i)
```

全数据集统计：

```text
5-caption Mean Rank = mean(mean_rank_i)
5-caption Rank Std = mean(std_rank_i)
```

### 3.4 推荐图形 1：误差棒图

随机或按代表性选择 30 张图片。横轴为 image_id 或序号，纵轴为 mean_rank，误差棒为 std_rank。

适合展示：

```text
哪些图像的 5 条 caption 检索稳定，哪些不稳定。
```

### 3.5 推荐图形 2：二维散点图

每张图一个点：

```text
x = mean_rank_i
y = std_rank_i
```

解释：

```text
左下角：检索又准又稳定
右下角：整体差，但稳定
左上角：平均还可以，但对 caption 表达敏感
右上角：又差又不稳定
```

### 3.6 输出

```text
outputs/figures/fig2_5caption_rank_errorbar_{model_name}.png
outputs/figures/fig2_5caption_mean_std_scatter_{model_name}.png
outputs/reports/fig2_5caption_stats_{model_name}.csv
```

### 3.7 实现函数

```python
def compute_five_caption_rank_stats(rank_df):
    """Group ranks by image_id and compute mean/std/min/max."""


def plot_five_caption_errorbar(stats_df, save_path, max_images=30):
    """Plot mean rank with std error bars for selected images."""


def plot_five_caption_mean_std_scatter(stats_df, save_path):
    """Plot x=mean rank, y=std rank for each image."""
```

## 4. Figure 3：Rank 分布直方图与 CDF 曲线

### 4.1 目的

展示正确图片在检索排序中的整体分布。它比单一 Mean Rank 更稳健，也能直观看出多少 query 排进 Top-1、Top-5、Top-10、Top-100。

### 4.2 输入

```text
retrieval_ranks_{model_name}.csv
```

### 4.3 直方图分箱建议

使用语义明确的 rank 区间：

```text
1
2-5
6-10
11-50
51-100
101-500
501-1000
>1000
```

纵轴可以是数量，也可以是比例。建议默认比例。

### 4.4 CDF 曲线

横轴为 K，纵轴为：

```text
P(rank <= K)
```

建议 K 取值：

```python
K_values = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
```

这实际上是完整的 Recall@K 曲线。

### 4.5 多模型对比

如果有 zero-shot 和 fine-tuned，CDF 曲线画在同一张图中。直方图可分别输出，或使用并列柱状图。

### 4.6 输出

```text
outputs/figures/fig3_rank_hist_{model_name}.png
outputs/figures/fig3_rank_cdf_compare.png
outputs/reports/fig3_rank_distribution_{model_name}.csv
```

### 4.7 实现函数

```python
def compute_rank_bins(rank_df):
    """Return bin counts and bin ratios."""


def plot_rank_histogram(rank_df, save_path):
    """Plot histogram of ground-truth image ranks."""


def plot_rank_cdf(rank_dfs_by_model, save_path, k_values=None):
    """Plot P(rank <= K) for one or multiple models."""
```

## 5. Figure 4：Recall@K 曲线

### 5.1 目的

标准检索性能图。相比只报告 R@1/R@5/R@10，完整曲线可以显示模型在不同 Top-K 范围内的提升。

### 5.2 输入

```text
retrieval_ranks_{model_name}.csv
```

### 5.3 计算公式

对每个 K：

```text
Recall@K = count(rank <= K) / num_captions
```

建议 K：

```python
K_values = [1, 2, 5, 10, 20, 50, 100]
```

### 5.4 输出指标表

同时输出表格：

```csv
model,R@1,R@2,R@5,R@10,R@20,R@50,R@100,MeanRank,MedianRank,MRR
zero_shot,...
fine_tuned,...
```

其中：

```text
MRR = mean(1 / rank)
```

### 5.5 输出

```text
outputs/figures/fig4_recall_at_k_curve.png
outputs/reports/fig4_retrieval_metrics.csv
```

### 5.6 实现函数

```python
def compute_recall_at_k(rank_df, k_values):
    """Return dict K -> Recall@K."""


def compute_retrieval_metrics(rank_df):
    """Return R@K, mean rank, median rank, MRR."""


def plot_recall_at_k(rank_dfs_by_model, save_path, k_values=None):
    """Plot Recall@K curves for one or multiple models."""
```

### 5.7 注意事项

如果模型只把正确图像从 rank 1000 提升到 rank 100，而 R@1 没有提升，曲线在大 K 才会上升。这对分析微调是否真正提升精细排序很有价值。

## 6. Figure 5：Caption 长度与检索难度分析

### 6.1 目的

分析 caption 长短对检索难度的影响。可以判断模型更依赖关键词，还是能处理更完整的自然语言描述。

### 6.2 输入

```text
retrieval_ranks_{model_name}.csv
caption_meta_val2017.json
```

### 6.3 caption 长度定义

简单版本：

```python
caption_length = len(caption.lower().split())
```

更精确版本可以使用 CLIP tokenizer 的 token 数，但报告中用 word count 更直观。

### 6.4 分组策略

建议分成三组：

```text
short: 1-6 words
medium: 7-12 words
long: >=13 words
```

也可以用三分位数自动分组，避免某组样本过少。

### 6.5 图形 1：箱线图

横轴：caption length group。

纵轴：rank 或 log(rank)。

建议使用 `log10(rank)`，否则长尾失败样本会压扁图形。

### 6.6 图形 2：散点图

横轴：caption_length。

纵轴：rank 或 log(rank)。

可以叠加每个长度的平均 rank 曲线。

### 6.7 输出

```text
outputs/figures/fig5_caption_length_boxplot_{model_name}.png
outputs/figures/fig5_caption_length_scatter_{model_name}.png
outputs/reports/fig5_caption_length_group_metrics_{model_name}.csv
```

### 6.8 实现函数

```python
def add_caption_length(rank_df):
    """Add word-count caption_length column."""


def assign_caption_length_group(length):
    """Return short/medium/long."""


def compute_group_metrics(df, group_col):
    """Return R@1/R@5/R@10/MeanRank/MedianRank/MRR by group."""


def plot_caption_length_boxplot(df, save_path):
    """Plot rank distribution grouped by caption length."""


def plot_caption_length_scatter(df, save_path):
    """Plot caption length vs rank."""
```

### 6.9 预期分析角度

可能现象：

```text
1. 太短的 caption 信息不足，容易检索到语义相似但错误的图。
2. 太长的 caption 包含更多细节，但也可能包含关系和属性，难度更高。
3. 中等长度 caption 可能效果最好。
```

## 7. Figure 6：按图像复杂度分组评估

### 7.1 目的

分析图像中目标数量和类别数量对检索结果的影响。COCO 图像复杂度差异较大，复杂图像可能更容易产生干扰。

### 7.2 输入

```text
retrieval_ranks_{model_name}.csv
image_meta_val2017.json
instances_val2017.json
```

### 7.3 复杂度指标

从 `instances_val2017.json` 中统计：

```text
num_instances: 图像中的目标实例数
num_categories: 图像中的不同类别数
```

建议优先用 `num_categories`，因为 caption 检索更受语义类别复杂度影响。

### 7.4 分组策略

基于 `num_categories`：

```text
simple: 1-2 categories
medium: 3-5 categories
complex: >5 categories
```

基于 `num_instances` 可作为补充：

```text
simple: 1-3 instances
medium: 4-8 instances
complex: >8 instances
```

### 7.5 图形

推荐画 grouped bar chart：

```text
x = complexity group
y = R@1 / R@5 / R@10 或 Mean Rank
```

如果指标较多，建议分别画两张：

```text
Figure 6a: R@K by image complexity
Figure 6b: Mean/Median Rank by image complexity
```

### 7.6 输出

```text
outputs/figures/fig6_complexity_recall_{model_name}.png
outputs/figures/fig6_complexity_rank_{model_name}.png
outputs/reports/fig6_complexity_group_metrics_{model_name}.csv
```

### 7.7 实现函数

```python
def add_image_complexity(rank_df, image_meta):
    """Merge num_instances and num_categories into rank_df."""


def assign_complexity_group(num_categories):
    """Return simple/medium/complex."""


def plot_complexity_group_metrics(metrics_df, save_path):
    """Plot retrieval metrics by image complexity group."""
```

### 7.8 预期分析角度

可以讨论：

```text
图像越复杂，caption 描述的对象越可能不是图中最显著对象，CLIP 可能被更显著的目标或背景吸引。
```

## 8. Figure 7：按语义类别分组评估

### 8.1 目的

分析模型对不同类别场景的检索能力差异。例如人、狗、车等大目标通常更容易，小物体和稀有目标通常更难。

### 8.2 输入

```text
retrieval_ranks_{model_name}.csv
image_meta_val2017.json
instances_val2017.json
```

### 8.3 归类方式

对每张图，根据 `instances_val2017.json` 得到其包含的类别集合。该图的 5 条 captions 都继承这些类别。

注意一张图可能属于多个类别，所以同一条 caption 可以计入多个类别的统计。

例如：

```text
image categories = [person, dog, frisbee]
该图所有 captions 同时参与 person、dog、frisbee 三个类别的指标统计。
```

### 8.4 每类指标

对每个类别计算：

```text
num_images
num_captions
R@1
R@5
R@10
Mean Rank
Median Rank
MRR
```

建议过滤过少类别，例如：

```text
num_images >= 20
```

### 8.5 图形 1：类别性能柱状图

选择表现最好和最差的类别各 10 个：

```text
Top-10 categories by R@1
Bottom-10 categories by R@1
```

分别画 bar chart。

### 8.6 图形 2：类别性能热力图

横轴：指标。

纵轴：类别。

值：归一化后的指标。建议只画 20 个代表类别，否则 80 类太长。

### 8.7 输出

```text
outputs/figures/fig7_category_top_bottom_r1_{model_name}.png
outputs/figures/fig7_category_metric_heatmap_{model_name}.png
outputs/reports/fig7_category_metrics_{model_name}.csv
```

### 8.8 实现函数

```python
def explode_rank_df_by_category(rank_df, image_meta):
    """One caption may appear in multiple category rows."""


def compute_category_metrics(exploded_df, min_images=20):
    """Compute retrieval metrics for each COCO category."""


def plot_category_top_bottom(metrics_df, metric="R@1", save_path=None):
    """Plot top and bottom categories by selected metric."""


def plot_category_metric_heatmap(metrics_df, selected_categories, save_path):
    """Plot heatmap of category-level metrics."""
```

### 8.9 预期分析角度

可重点观察：

```text
1. person、dog、car 等语义显著目标是否更容易。
2. fork、spoon、remote、toaster 等小物体是否更难。
3. 稀有类别是否因样本不足导致指标波动更大。
```

## 9. Figure 8：失败案例分类图

### 9.1 目的

将严重失败样本可视化并分类，解释模型为什么错。该分析比单纯报告指标更有洞察力。

### 9.2 输入

```text
retrieval_ranks_{model_name}.csv
similarity_{model_name}.npy
caption_meta_val2017.json
image_meta_val2017.json
val2017 图像文件夹
```

### 9.3 失败样本选择

建议定义：

```text
severe failure: rank > 500
moderate failure: rank > 100
```

默认选择 `rank > 500` 的样本。

每个失败样本展示：

```text
caption query
GT image
Top-1 wrong image
Top-5 retrieved images，可选
GT rank
Top-1 score
GT score
```

### 9.4 失败类型标签

可以先手工标注，也可以半自动生成候选标签。

推荐失败类型：

```text
small_object_failure: caption 描述小目标，模型关注大目标
relation_failure: 空间关系或交互关系理解失败
counting_failure: 数量理解失败
attribute_failure: 颜色、材质、姿态等属性失败
similar_scene_wrong_instance: 场景相似但实例错误
overly_generic_caption: caption 太泛化，很多图片都符合
annotation_ambiguity: caption 或图像对应关系存在歧义
```

### 9.5 半自动辅助规则

可以用简单规则辅助人工分类：

```text
1. 如果 caption 含有 two/three/several/many，候选 counting_failure。
2. 如果 caption 含有 behind/next to/under/on top of，候选 relation_failure。
3. 如果 caption 含有颜色词 red/blue/green/black/white/yellow，候选 attribute_failure。
4. 如果 caption 词数很少，例如 <= 5，候选 overly_generic_caption。
```

最终建议输出一个 CSV 供人工修改。

### 9.6 图形形式

每个失败类型挑 2-3 个案例，做网格图：

```text
行：失败案例
列：caption + GT image + Top-1 wrong image + Top-2/Top-3 wrong image
```

图片标题显示：

```text
GT rank
similarity score
failure type
```

### 9.7 输出

```text
outputs/figures/fig8_failure_cases_{model_name}.png
outputs/reports/fig8_failure_cases_raw_{model_name}.csv
outputs/reports/fig8_failure_cases_labeled_{model_name}.csv
```

### 9.8 实现函数

```python
def select_failure_cases(rank_df, threshold=500, n_cases=50):
    """Select severe failure cases."""


def suggest_failure_type(caption):
    """Rule-based failure type suggestion from caption text."""


def export_failure_case_csv(failure_df, similarity, caption_meta, image_meta, save_path):
    """Export failure samples for manual labeling."""


def plot_failure_case_grid(failure_cases, image_dir, save_path):
    """Plot GT image and top wrong retrieved images for each failure case."""
```

### 9.9 预期分析角度

报告中不要只写“模型失败”。应按类型总结：

```text
模型主要失败于小目标、空间关系、计数、属性和过于泛化的 caption。这说明模型在 object-level semantic matching 上较强，但对细粒度关系和属性仍然有限。
```

## 10. Figure 9：相似度矩阵可视化

### 10.1 目的

展示 caption embedding 与 image embedding 的整体对齐情况。理想情况下，正确 image-caption pair 的相似度应该集中在对角线。

### 10.2 输入

```text
similarity_{model_name}.npy
caption_meta_val2017.json
image_meta_val2017.json
```

### 10.3 样本选择

由于完整矩阵是 `25000 × 5000`，不能直接画。建议选择 N 张图片，每张图选 1 条 caption，构成 `N × N` 子矩阵。

推荐：

```text
N = 50 或 100
```

样本选择方式：

```text
random: 随机选 N 张图
balanced: 尽量覆盖不同类别
hard: 选择检索较难的样本
```

默认使用 `balanced`，如果实现复杂可以先用 random。

### 10.4 子矩阵构造

步骤：

```text
1. 选出 N 个 image_id。
2. 对每个 image_id，选其一条 caption，优先选 caption_index_in_image = 0。
3. 得到 N 条 captions 和 N 张 images。
4. 从 similarity 大矩阵中取对应行和列，得到 N×N 子矩阵。
5. 第 i 行 caption 对应第 i 列 image，因此对角线是 GT pair。
```

### 10.5 图形

画 heatmap：

```text
横轴：image index
纵轴：caption index
颜色：similarity score
```

如果模型对齐好，对角线应该明显更亮。

### 10.6 多模型对比

如果有 zero-shot 和 fine-tuned，建议分别画两个矩阵，或横向并列：

```text
左：zero-shot similarity matrix
右：fine-tuned similarity matrix
```

不要共用不同色标范围，最好统一 vmin/vmax，方便比较。

### 10.7 输出

```text
outputs/figures/fig9_similarity_matrix_{model_name}.png
outputs/figures/fig9_similarity_matrix_compare.png
outputs/reports/fig9_selected_pairs.csv
```

### 10.8 实现函数

```python
def select_pairs_for_similarity_matrix(caption_meta, image_meta, n=50, mode="random"):
    """Return selected caption indices and image indices with aligned order."""


def build_similarity_submatrix(similarity, selected_caption_indices, selected_image_indices):
    """Return N x N similarity submatrix."""


def plot_similarity_matrix(submatrix, save_path, title=None, vmin=None, vmax=None):
    """Plot heatmap of caption-image similarity matrix."""


def plot_similarity_matrix_compare(submatrices_by_model, save_path):
    """Plot zero-shot vs fine-tuned matrices using same color scale."""
```

### 10.9 定量补充

除了热力图，还可以计算对角线优势：

```text
diag_mean = mean(similarity[i, i])
offdiag_mean = mean(similarity[i, j], i != j)
diag_margin = diag_mean - offdiag_mean
```

输出：

```text
outputs/reports/fig9_similarity_matrix_stats.csv
```

如果微调有效，通常希望：

```text
diag_mean 上升
offdiag_mean 下降或不变
diag_margin 增大
```

## 11. 主程序建议

建议写一个统一脚本：

```bash
python scripts/run_coco_retrieval_analysis.py \
  --coco_root data/coco2017 \
  --model_name openai/clip-vit-base-patch32 \
  --model_tag zero_shot \
  --output_dir outputs \
  --batch_size 128 \
  --device cuda \
  --make_all_figures
```

支持已有 embedding 缓存时跳过编码：

```bash
python scripts/run_coco_retrieval_analysis.py \
  --coco_root data/coco2017 \
  --model_tag zero_shot \
  --output_dir outputs \
  --use_cache \
  --make_all_figures
```

## 12. 推荐输出总览

最终至少生成以下文件：

```text
outputs/figures/
├── fig1_topk_grid_zero_shot_best.png
├── fig1_topk_grid_zero_shot_failure.png
├── fig2_5caption_rank_errorbar_zero_shot.png
├── fig2_5caption_mean_std_scatter_zero_shot.png
├── fig3_rank_hist_zero_shot.png
├── fig3_rank_cdf_compare.png
├── fig4_recall_at_k_curve.png
├── fig5_caption_length_boxplot_zero_shot.png
├── fig5_caption_length_scatter_zero_shot.png
├── fig6_complexity_recall_zero_shot.png
├── fig6_complexity_rank_zero_shot.png
├── fig7_category_top_bottom_r1_zero_shot.png
├── fig7_category_metric_heatmap_zero_shot.png
├── fig8_failure_cases_zero_shot.png
└── fig9_similarity_matrix_zero_shot.png

outputs/reports/
├── fig1_topk_cases_zero_shot_best.csv
├── fig1_topk_cases_zero_shot_failure.csv
├── fig2_5caption_stats_zero_shot.csv
├── fig3_rank_distribution_zero_shot.csv
├── fig4_retrieval_metrics.csv
├── fig5_caption_length_group_metrics_zero_shot.csv
├── fig6_complexity_group_metrics_zero_shot.csv
├── fig7_category_metrics_zero_shot.csv
├── fig8_failure_cases_raw_zero_shot.csv
├── fig8_failure_cases_labeled_zero_shot.csv
├── fig9_selected_pairs.csv
└── fig9_similarity_matrix_stats.csv
```

## 13. 报告写作时每张图对应的结论方向

```text
Figure 1 Top-K 网格图：模型是否能直观检索到语义匹配图片。
Figure 2 五 caption 一致性：同一图片不同描述下的稳定性。
Figure 3 Rank 分布/CDF：正确图片整体排名分布，是否存在长尾失败。
Figure 4 Recall@K 曲线：标准检索能力，以及小 K 和大 K 的差异。
Figure 5 Caption 长度分析：文本信息量和检索难度的关系。
Figure 6 图像复杂度分析：多目标复杂场景是否更难检索。
Figure 7 类别分组分析：模型擅长/不擅长的语义类别。
Figure 8 失败案例分类：模型错误的主要原因。
Figure 9 相似度矩阵：图文 embedding 是否形成清晰对齐。
```

## 14. 实现优先级

优先实现：

```text
1. 统一 embedding 与 rank 缓存
2. Figure 4 Recall@K 曲线与 metrics 表
3. Figure 1 Top-K 检索结果网格图
4. Figure 3 Rank 分布/CDF
5. Figure 9 相似度矩阵
```

随后实现：

```text
6. Figure 2 五 caption 一致性
7. Figure 5 Caption 长度分析
8. Figure 6 图像复杂度分析
9. Figure 7 类别分组分析
10. Figure 8 失败案例分类
```

这样可以先得到核心可视化，再补充诊断性分析。
