# Experiment Materials

## Required External Files

Place COCO 2017 validation data here:

```text
backend/data/coco/
  val2017/
  annotations/
    captions_val2017.json
    instances_val2017.json
```

Place local model weights here:

```text
backend/models/openai/clip-vit-base-patch32/
backend/models/Salesforce/blip-image-captioning-base/
```

## Reproduction Commands

```powershell
cd backend
python scripts/import_coco_subset.py --limit 300
python scripts/build_index.py
python scripts/run_experiments.py --limit 30 --top-k 10
```

## Generated Materials

```text
backend/data/exports/coco_text_retrieval.json
backend/data/exports/coco_text_retrieval.csv
reports/figures/
reports/tables/
```

Use the Web experiment page to view metric cards and charts, then save screenshots to `reports/figures/`.

