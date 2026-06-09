from app.services.retrieval_service import combine_scores, detect_color_intent, normalize_scores


def test_normalize_scores_maps_constant_values_to_zeroes():
    assert normalize_scores([3.0, 3.0]) == [0.0, 0.0]


def test_combine_scores_applies_weights_by_key():
    combined = combine_scores(
        [{"clip": 1.0, "caption": 0.5}, {"clip": 0.2, "caption": 1.0}],
        {"clip": 0.8, "caption": 0.2},
    )

    assert combined[0] == 0.9
    assert combined[1] == 0.36


def test_detect_color_intent_supports_chinese_and_english():
    assert detect_color_intent("blue ocean sunset") == "blue"
    assert detect_color_intent("红色食物照片") == "red"
    assert detect_color_intent("城市街道") is None

