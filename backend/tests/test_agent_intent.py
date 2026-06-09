from app.services.agent_service import parse_intent


def test_parse_intent_detects_blue_cover_search():
    intent = parse_intent("找几张适合做旅行封面的蓝色系风景图")

    assert intent.mode == "text_search"
    assert intent.color == "blue"
    assert intent.cover_preference is True
    assert "text_search" in intent.tool_names
    assert "rerank_by_color" in intent.tool_names


def test_parse_intent_detects_album_clustering():
    intent = parse_intent("把图片库里的照片分组做成相册")

    assert intent.mode == "album_cluster"
    assert intent.tool_names == ["album_cluster"]


def test_parse_intent_detects_texture_preference():
    intent = parse_intent("查找纹理相似的建筑图片")

    assert intent.texture_preference is True
    assert intent.weights["texture"] > intent.weights["caption"]

