"""Validation and normalization for named storyboard characters and placements."""

from __future__ import annotations

import re
from typing import Any


_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_HORIZONTAL = {"left", "center", "right"}
_GRID = {
    "back_left", "back_center", "back_right",
    "front_left", "front_center", "front_right",
}


def normalize_storyboard_cast(raw: Any) -> list[dict[str, str]]:
    """Return unique named cast entries; malformed entries are rejected."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("cast 必須是陣列")
    result: list[dict[str, str]] = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"cast[{i}] 必須是物件")
        char_id = str(item.get("id") or "").strip()
        name = str(item.get("name") or "").strip()
        appearance = str(item.get("appearance") or "").strip()
        if not _ID_RE.fullmatch(char_id):
            raise ValueError(f"cast[{i}].id 格式錯誤")
        if char_id in seen:
            raise ValueError(f"角色 ID 重複：{char_id}")
        if not name or not appearance:
            raise ValueError(f"cast[{i}] 需要 name 與 appearance")
        seen.add(char_id)
        character = {"id": char_id, "name": name, "appearance": appearance}
        default_wardrobe = str(item.get("default_wardrobe") or "").strip()
        if default_wardrobe:
            character["default_wardrobe"] = default_wardrobe
        result.append(character)
    return result


def normalize_scene_placements(raw: Any, cast: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Validate references, unique slots, and mutually exclusive 3/6-slot layouts."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("placements 必須是陣列")
    known_ids = {str(item.get("id")) for item in cast if isinstance(item, dict)}
    result: list[dict[str, str]] = []
    ids: set[str] = set()
    positions: set[str] = set()
    layout: str | None = None
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"placements[{i}] 必須是物件")
        char_id = str(item.get("character_id") or "").strip()
        position = str(item.get("position") or "").strip().lower()
        action = str(item.get("action") or "").strip()
        if char_id not in known_ids:
            raise ValueError(f"placements[{i}] 參照未知角色：{char_id}")
        if char_id in ids:
            raise ValueError(f"場景角色重複：{char_id}")
        kind = "horizontal" if position in _HORIZONTAL else "grid" if position in _GRID else None
        if kind is None:
            raise ValueError(f"placements[{i}].position 不支援：{position}")
        if layout is not None and layout != kind:
            raise ValueError("同一場景不可混用左右三格與前後六格位置")
        if position in positions:
            raise ValueError(f"場景位置重複：{position}")
        if not action:
            raise ValueError(f"placements[{i}] 需要 action")
        layout = kind
        ids.add(char_id)
        positions.add(position)
        placement = {"character_id": char_id, "position": position, "action": action}
        wardrobe = str(item.get("wardrobe") or "").strip()
        if wardrobe:
            placement["wardrobe"] = wardrobe
        result.append(placement)
    return result


def build_scene_region_prompts(
    cast: list[dict[str, Any]], placements: list[dict[str, Any]]
) -> tuple[list[str], list[list[float]]]:
    """Build role-only prompts and Forge Couple Advanced normalized mappings."""
    by_id = {str(item["id"]): item for item in cast}
    prompts: list[str] = []
    mappings: list[list[float]] = []
    rows = {item["position"].partition("_")[0] for item in placements if "_" in item["position"]}
    use_depth = len(rows) > 1
    columns = {"left": 0, "center": 1, "right": 2}
    two_sides = not use_depth and {
        item["position"].rsplit("_", 1)[-1] for item in placements
    } == {"left", "right"}
    for placement in placements:
        character = by_id[placement["character_id"]]
        wardrobe = placement.get("wardrobe") or character.get("default_wardrobe")
        prompts.append(", ".join(filter(None, [character["appearance"], wardrobe, placement["action"]])))
        pos = placement["position"]
        horizontal = pos.rsplit("_", 1)[-1]
        if two_sides:
            start = 0.0 if horizontal == "left" else 0.5
            mappings.append([start, start + 0.5, 0.0, 1.0, 1.0])
        else:
            col = columns[horizontal]
            y1, y2 = (0.0, 1.0)
            if use_depth:
                y1, y2 = (0.0, 0.5) if pos.startswith("back_") else (0.5, 1.0)
            mappings.append([col / 3, (col + 1) / 3, y1, y2, 1.0])
    return prompts, mappings
