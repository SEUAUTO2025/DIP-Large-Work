from app.utils.metrics import average_precision, mean_average_precision, recall_at_k, reciprocal_rank


def test_recall_at_k_counts_relevant_items_in_top_k():
    assert recall_at_k([4, 2, 9, 1], {1, 2, 3}, 2) == 1 / 3
    assert recall_at_k([4, 2, 9, 1], {1, 2, 3}, 4) == 2 / 3


def test_average_precision_uses_relevance_rank_positions():
    assert round(average_precision([5, 2, 1, 3], {1, 2}), 4) == 0.5833


def test_mean_average_precision_averages_queries():
    value = mean_average_precision(
        [[2, 1, 3], [5, 6, 7]],
        [{1, 2}, {7}],
    )
    assert round(value, 4) == 0.6667


def test_reciprocal_rank_returns_inverse_first_relevant_position():
    assert reciprocal_rank([8, 4, 2], {2}) == 1 / 3
    assert reciprocal_rank([8, 4, 2], {9}) == 0.0
