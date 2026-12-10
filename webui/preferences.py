"""Global user preferences (negative guard tags, style prefix, web tag lookup toggle)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
from typing import Any
import uuid

from .config import BASE_DIR

PREFERENCES_PATH = Path(
    os.getenv(
        "PROJECT_ERO_PREFS_PATH",
        str(BASE_DIR / "outputs" / "atelier_preferences.json"),
    )
)

DEFAULT_USER_AVOID_TAGS = (
    "large breasts, huge breasts, gigantic breasts, thick thighs, "
    "dark skin, sweat, sweaty, backlighting, silhouette, bodysuit, latex, tattoo"
)


def merge_tag_lists(*parts: str) -> str:
    """Split comma-separated tag strings and deduplicate case-insensitively while preserving order."""
    seen: set[str] = set()
    merged: list[str] = []
    for part in parts:
        if not part:
            continue
        for raw_tag in str(part).replace("\n", ",").split(","):
            tag = " ".join(raw_tag.strip().split())
            if not tag:
                continue
            key = tag.lower()
            if key not in seen:
                seen.add(key)
                merged.append(tag)
    return ", ".join(merged)


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


class PreferencesStore:
    """Thread-safe persistence for global Atelier preferences."""

    def __init__(self, path: Path = PREFERENCES_PATH) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()

    def _defaults(self) -> dict[str, Any]:
        return {
            "global_negative": DEFAULT_USER_AVOID_TAGS,
            "global_positive_prefix": "",
            "enable_web_tag_lookup": True,
        }

    def get(self) -> dict[str, Any]:
        with self._lock:
            base = self._defaults()
            if self.path.is_file():
                try:
                    loaded = json.loads(self.path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        if "global_negative" in loaded:
                            base["global_negative"] = str(loaded.get("global_negative") or "").strip()
                        if "global_positive_prefix" in loaded:
                            base["global_positive_prefix"] = str(loaded.get("global_positive_prefix") or "").strip()
                        if "enable_web_tag_lookup" in loaded:
                            base["enable_web_tag_lookup"] = bool(loaded.get("enable_web_tag_lookup"))
                except Exception:
                    pass
            return base

    def update(
        self,
        *,
        global_negative: str | None = None,
        global_positive_prefix: str | None = None,
        enable_web_tag_lookup: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            cur = self.get()
            if global_negative is not None:
                cur["global_negative"] = merge_tag_lists(global_negative)
            if global_positive_prefix is not None:
                cur["global_positive_prefix"] = merge_tag_lists(global_positive_prefix)
            if enable_web_tag_lookup is not None:
                cur["enable_web_tag_lookup"] = bool(enable_web_tag_lookup)
            _atomic_write_json(self.path, cur)
            return cur
