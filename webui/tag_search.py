"""Optional Danbooru public tag lookup with TTL cache and offline-safe fallback."""

from __future__ import annotations

import re
import threading
import time
from typing import Any
import requests

DANBOORU_TAGS_URL = "https://danbooru.donmai.us/tags.json"
_CACHE_TTL_SEC = 600.0
_cache_lock = threading.Lock()
_tag_cache: dict[tuple[str, int], tuple[float, list[dict[str, Any]]]] = {}

# Common Chinese visual concepts -> Danbooru search stems
_ZH_CONCEPT_MAP: list[tuple[str, str]] = [
    ("水手服", "sailor"),
    ("制服", "school_uniform"),
    ("女僕", "maid"),
    ("貓耳", "cat_ears"),
    ("獸耳", "animal_ears"),
    ("兔女郎", "bunny"),
    ("泳裝", "swimsuit"),
    ("比基尼", "bikini"),
    ("和服", "kimono"),
    ("浴衣", "yukata"),
    ("巫女", "miko"),
    ("哥德", "gothic"),
    ("洋裝", "dress"),
    ("連衣裙", "dress"),
    ("禮服", "evening_gown"),
    ("咖啡廳", "cafe"),
    ("櫻花", "sakura"),
    ("夜景", "night"),
    ("雨", "rain"),
    ("白髮", "white_hair"),
    ("銀髮", "silver_hair"),
    ("雙馬尾", "twintails"),
    ("賽博", "cyberpunk"),
    ("魔法", "magic"),
    ("海邊", "beach"),
    ("溫泉", "onsen"),
]

_ASCII_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_]{2,24}")
_ASCII_STOPWORDS = {
    "girl", "boy", "with", "and", "the", "for", "from", "draw", "please",
    "style", "anime", "make", "want", "look", "looking", "very",
}


def search_danbooru_tags(query: str, limit: int = 12, timeout: float = 4.0) -> list[dict[str, Any]]:
    """Query Danbooru popular tags matching query; gracefully return [] on any network error."""
    cleaned = "_".join((query or "").strip().lower().split())
    if not cleaned:
        return []
    safe_limit = max(1, min(30, int(limit)))
    cache_key = (cleaned, safe_limit)
    now = time.monotonic()

    with _cache_lock:
        cached = _tag_cache.get(cache_key)
        if cached and (now - cached[0]) < _CACHE_TTL_SEC:
            return list(cached[1])

    try:
        resp = requests.get(
            DANBOORU_TAGS_URL,
            params={
                "search[name_matches]": f"*{cleaned}*",
                "search[order]": "count",
                "search[hide_empty]": "yes",
                "limit": safe_limit,
            },
            headers={"User-Agent": "ProjectEroAtelier/3.0"},
            timeout=timeout,
        )
        if not resp.ok:
            return []
        raw_items = resp.json()
        if not isinstance(raw_items, list):
            return []
    except Exception:
        return []

    results: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        raw_name = str(item.get("name") or "").strip()
        count = int(item.get("post_count") or 0)
        if not raw_name or count <= 0:
            continue
        results.append(
            {
                "name": raw_name.replace("_", " "),
                "raw_name": raw_name,
                "post_count": count,
                "category": int(item.get("category") or 0),
            }
        )

    with _cache_lock:
        _tag_cache[cache_key] = (now, list(results))
    return results


def extract_search_keywords(user_request: str, max_keywords: int = 2) -> list[str]:
    """Extract up to max_keywords Danbooru stems from Chinese or English user text."""
    text = (user_request or "").strip()
    if not text:
        return []
    stems: list[str] = []
    for zh, stem in _ZH_CONCEPT_MAP:
        if zh in text and stem not in stems:
            stems.append(stem)
            if len(stems) >= max_keywords:
                return stems

    for match in _ASCII_WORD_RE.findall(text.lower()):
        if match not in _ASCII_STOPWORDS and match not in stems:
            stems.append(match)
            if len(stems) >= max_keywords:
                break
    return stems


def lookup_trending_hints(user_request: str, limit: int = 10) -> list[str]:
    """Fetch popular Danbooru tags relevant to the request; always safe offline."""
    stems = extract_search_keywords(user_request, max_keywords=2)
    if not stems:
        return []

    seen: set[str] = set()
    hints: list[str] = []
    per_stem = max(3, limit // len(stems) + 2)
    for stem in stems:
        for item in search_danbooru_tags(stem, limit=per_stem):
            tag = item["name"]
            if tag not in seen:
                seen.add(tag)
                hints.append(tag)
                if len(hints) >= limit:
                    return hints
    return hints
