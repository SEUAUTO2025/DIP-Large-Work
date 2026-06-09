from app.services.experiment_service import (
    caption_rounds_from_annotations,
    rank_position,
    summarize_rank_metrics,
)


def test_rank_position_is_one_based():
    assert rank_position([4, 9, 2], target_id=4) == 1
    assert rank_position([4, 9, 2], target_id=2) == 3
    assert rank_position([4, 9, 2], target_id=7) == 4


def test_summarize_rank_metrics_counts_caption_hits():
    summary = summarize_rank_metrics([1, 2, 7, 11])

    assert summary["query_count"] == 4
    assert summary["r_at_1"] == 0.25
    assert summary["r_at_5"] == 0.5
    assert summary["r_at_10"] == 0.75
    assert round(summary["mrr"], 4) == 0.4334
    assert summary["rank_mean"] == 5.25
    assert summary["rank_median"] == 4.5


def test_caption_rounds_from_annotations_takes_first_five_per_image():
    annotations = [
        {"image_id": 10, "caption": f"caption {idx}"} for idx in range(7)
    ] + [
        {"image_id": 20, "caption": f"other {idx}"} for idx in range(5)
    ]
    image_id_to_asset_id = {10: 100, 20: 200}

    rounds = caption_rounds_from_annotations(annotations, image_id_to_asset_id, max_captions_per_image=5)

    assert len(rounds) == 5
    assert [item["caption"] for item in rounds[0]] == ["caption 0", "other 0"]
    assert [item["caption"] for item in rounds[4]] == ["caption 4", "other 4"]
    assert all("caption 5" not in item["caption"] for round_items in rounds for item in round_items)
