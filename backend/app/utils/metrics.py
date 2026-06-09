from collections.abc import Iterable, Sequence


def recall_at_k(ranked_ids: Sequence[int], relevant_ids: set[int], k: int) -> float:
    if not relevant_ids:
        return 0.0
    top_k = ranked_ids[:k]
    hits = sum(1 for item_id in top_k if item_id in relevant_ids)
    return hits / len(relevant_ids)


def average_precision(ranked_ids: Sequence[int], relevant_ids: set[int]) -> float:
    if not relevant_ids:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for index, item_id in enumerate(ranked_ids, start=1):
        if item_id in relevant_ids:
            hits += 1
            precision_sum += hits / index
    return precision_sum / len(relevant_ids)


def mean_average_precision(rankings: Iterable[Sequence[int]], relevant_sets: Iterable[set[int]]) -> float:
    scores = [average_precision(ranked, relevant) for ranked, relevant in zip(rankings, relevant_sets)]
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def reciprocal_rank(ranked_ids: Sequence[int], relevant_ids: set[int]) -> float:
    for index, item_id in enumerate(ranked_ids, start=1):
        if item_id in relevant_ids:
            return 1 / index
    return 0.0

