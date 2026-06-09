import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from generate_coco_retrieval_graphs import (  # noqa: E402
    assign_caption_length_group,
    assign_complexity_group,
    compute_recall_at_k_values,
    suggest_failure_type,
)


def test_graph_helper_grouping_and_recall_logic():
    assert assign_caption_length_group(6) == "short"
    assert assign_caption_length_group(7) == "medium"
    assert assign_caption_length_group(13) == "long"

    assert assign_complexity_group(2) == "simple"
    assert assign_complexity_group(5) == "medium"
    assert assign_complexity_group(6) == "complex"

    assert compute_recall_at_k_values([1, 2, 7, 11], [1, 5, 10]) == {
        "R@1": 0.25,
        "R@5": 0.5,
        "R@10": 0.75,
    }


def test_failure_type_rules_prioritize_counting_relation_attribute_then_generic():
    assert suggest_failure_type("Two people sitting on a bench") == "counting_failure"
    assert suggest_failure_type("A cat under a wooden table") == "relation_failure"
    assert suggest_failure_type("A red bus parked on the road") == "attribute_failure"
    assert suggest_failure_type("A dog") == "overly_generic_caption"
