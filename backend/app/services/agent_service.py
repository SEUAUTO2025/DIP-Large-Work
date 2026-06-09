from __future__ import annotations

from dataclasses import dataclass, field


COLOR_ALIASES = {
    "blue": ["blue", "蓝", "海", "天空"],
    "red": ["red", "红"],
    "green": ["green", "绿", "草地", "森林"],
    "yellow": ["yellow", "黄", "金色"],
    "black": ["black", "黑"],
    "white": ["white", "白"],
}


@dataclass
class AgentIntent:
    mode: str
    query: str
    color: str | None = None
    cover_preference: bool = False
    texture_preference: bool = False
    tool_names: list[str] = field(default_factory=list)
    weights: dict[str, float] = field(default_factory=dict)


def _detect_color(text: str) -> str | None:
    lowered = text.lower()
    for color, aliases in COLOR_ALIASES.items():
        if any(alias in lowered for alias in aliases):
            return color
    return None


def parse_intent(message: str) -> AgentIntent:
    text = message.strip()
    lowered = text.lower()
    color = _detect_color(lowered)

    if any(token in lowered for token in ["相册", "分组", "聚类", "album", "cluster"]):
        return AgentIntent(
            mode="album_cluster",
            query=text,
            color=color,
            tool_names=["album_cluster"],
            weights={"clip": 0.7, "caption": 0.1, "color": 0.1, "texture": 0.1},
        )

    texture = any(token in lowered for token in ["纹理", "texture", "材质"])
    cover = any(token in lowered for token in ["封面", "cover", "构图", "poster"])
    weights = {"clip": 0.72, "caption": 0.16, "color": 0.08, "texture": 0.04}
    tools = ["text_search"]
    if color:
        weights["clip"] -= 0.1
        weights["color"] += 0.1
        tools.append("rerank_by_color")
    if texture:
        weights["clip"] -= 0.12
        weights["texture"] += 0.16
        tools.append("rerank_by_texture")
    if cover:
        weights["clip"] += 0.04
        weights["color"] += 0.03
        tools.append("cover_preference")
    tools.append("explain_results")
    return AgentIntent(
        mode="text_search",
        query=text,
        color=color,
        cover_preference=cover,
        texture_preference=texture,
        tool_names=tools,
        weights=weights,
    )

