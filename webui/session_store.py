"""Atomic JSON persistence for Atelier sessions, chat history, versions, and Character Bible."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import stat
import threading
import time
import uuid
from typing import Any

from .config import SESSIONS_DIR
from .storyboard_cast import normalize_scene_placements, normalize_storyboard_cast

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")
_SAFE_FILE_RE = re.compile(r"^[a-zA-Z0-9._-]{1,128}$")


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _scene_cast_signature(
    placements: list[dict[str, str]], cast_by_id: dict[str, dict[str, str]],
) -> list[tuple[str, str, str]]:
    signature = []
    for placement in placements:
        actor = cast_by_id.get(placement["character_id"], {})
        signature.append((
            actor.get("name", ""),
            actor.get("appearance", ""),
            placement.get("wardrobe") or actor.get("default_wardrobe", ""),
        ))
    return signature


def _session_summary(data: dict[str, Any]) -> dict[str, Any]:
    """Project a session onto the scalar fields exposed by the list endpoint."""
    if not isinstance(data, dict) or not isinstance(data.get("session_id"), str):
        raise ValueError("Invalid session")
    messages = data.get("messages", [])
    versions = data.get("versions", [])
    if not isinstance(messages, list) or not isinstance(versions, list):
        raise ValueError("Invalid session history")
    if not all(isinstance(v, dict) for v in versions):
        raise ValueError("Invalid session version")
    best_id = data.get("best_version_id")
    best = next((v for v in versions if v.get("version_id") == best_id), None)
    if best is None and versions:
        best = versions[-1]
    summary = {
        "session_id": data["session_id"],
        "title": data.get("title", "未命名畫室"),
        "created_at": data.get("created_at"),
        "updated_at": data.get("updated_at"),
        "message_count": len(messages),
        "version_count": len(versions),
        "best_version_id": best_id,
        "cover_url": best.get("image_url") if best else None,
    }
    for key in ("title", "created_at", "updated_at", "best_version_id", "cover_url"):
        if summary[key] is not None and not isinstance(summary[key], str):
            raise ValueError("Invalid session metadata")
    return summary


class SessionStore:
    """Thread-safe session storage on local disk."""

    def __init__(self, root_dir: Path = SESSIONS_DIR) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._summaries: dict[str, tuple[tuple[int, int, int], dict[str, Any]]] = {}

    def _validate_session_id(self, session_id: str) -> str:
        if not isinstance(session_id, str) or not _SAFE_ID_RE.match(session_id):
            raise ValueError("Invalid session_id")
        return session_id

    def _validate_filename(self, filename: str) -> str:
        if (
            not isinstance(filename, str)
            or not _SAFE_FILE_RE.match(filename)
            or ".." in filename
            or filename.startswith(".")
        ):
            raise ValueError("Invalid filename")
        return filename

    def session_dir(self, session_id: str) -> Path:
        sid = self._validate_session_id(session_id)
        return self.root_dir / sid

    def images_dir(self, session_id: str) -> Path:
        d = self.session_dir(session_id) / "images"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _session_file(self, session_id: str) -> Path:
        return self.session_dir(session_id) / "session.json"

    def _read_session(self, session_id: str) -> dict[str, Any]:
        sf = self._session_file(session_id)
        if not sf.is_file():
            raise FileNotFoundError(f"Session not found: {session_id}")
        data = json.loads(sf.read_text(encoding="utf-8"))
        data.setdefault("character_personality", "")
        data.setdefault("prompt_draft", {"positive_prompt": "", "negative_prompt": ""})
        return data

    def _write_session(self, session_id: str, data: dict[str, Any]) -> dict[str, Any]:
        data["updated_at"] = _now_iso()
        _atomic_write_json(self._session_file(session_id), data)
        self._summaries.pop(session_id, None)
        return data

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            current = {}
            for entry in self.root_dir.iterdir():
                path = entry / "session.json"
                try:
                    info = path.stat()
                    if not stat.S_ISREG(info.st_mode):
                        continue
                    # Atomic replacements can preserve both the size and modification time.
                    stamp = (info.st_ino, info.st_mtime_ns, info.st_size)
                    cached = self._summaries.get(entry.name)
                    if cached is None or cached[0] != stamp:
                        cached = stamp, _session_summary(json.loads(path.read_text(encoding="utf-8")))
                    current[entry.name] = cached
                except (OSError, ValueError, RecursionError):
                    # One unreadable or malformed file must not hide other sessions.
                    continue
            self._summaries = current  # Drop deleted or invalid entries.
            items = [summary.copy() for _, summary in current.values()]
            items.sort(key=lambda x: x.get("updated_at") or "", reverse=True)
            return items

    def create_session(
        self,
        title: str = "新繪圖工作坊",
        character_bible: str = "",
        *,
        character_personality: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            sid = f"sess_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            sdir = self.session_dir(sid)
            (sdir / "images").mkdir(parents=True, exist_ok=True)
            now = _now_iso()
            data: dict[str, Any] = {
                "session_id": sid,
                "title": (title or "新繪圖工作坊").strip()[:80],
                "created_at": now,
                "updated_at": now,
                "character_bible": character_bible.strip(),
                "character_personality": character_personality.strip(),
                "prompt_draft": {"positive_prompt": "", "negative_prompt": ""},
                "best_version_id": None,
                "messages": [],
                "versions": [],
            }
            return self._write_session(sid, data)

    def get_session(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            return self._read_session(session_id)

    def save_storyboard(
        self, session_id: str, draft: dict[str, Any], request: dict[str, Any]
    ) -> None:
        with self._lock:
            data = self._read_session(session_id)
            data["storyboard_draft"] = draft
            data["_storyboard_request"] = request
            self._write_session(session_id, data)

    def edit_storyboard(
        self, session_id: str, draft_id: str, edits: dict[str, Any], *,
        approve: bool = False, recover_interrupted: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        with self._lock:
            data = self._read_session(session_id)
            draft = data.get("storyboard_draft")
            if not draft or draft["draft_id"] != draft_id:
                raise FileNotFoundError("找不到這份分鏡草稿。")
            if draft["status"] == "rendering" and recover_interrupted:
                draft["status"] = "pending"
            if draft["status"] != "pending":
                raise RuntimeError("這份分鏡已核准。")
            if edits["revision"] != draft["revision"]:
                raise RuntimeError("分鏡已有更新，請重新開啟再編輯。")

            request = data["_storyboard_request"]
            engine_id = edits.get("engine_id") if approve else None
            engine_changed = engine_id is not None and engine_id != request["engine_id"]
            cast = normalize_storyboard_cast(edits["cast"] if edits.get("cast") is not None else draft["cast"])
            raw_scenes = edits.get("scenes")
            scene_edits = {scene["scene_no"]: scene for scene in raw_scenes or []}
            original_numbers = {scene["scene_no"] for scene in draft["scenes"]}
            if raw_scenes is not None and (
                len(scene_edits) != len(raw_scenes) or set(scene_edits) != original_numbers
            ):
                raise ValueError("請提交草稿中每一幕的編輯，幕號不可重複。")

            old_cast_by_id = {actor["id"]: actor for actor in draft["cast"]}
            new_cast_by_id = {actor["id"]: actor for actor in cast}
            for i, original in enumerate(draft["scenes"]):
                scene = dict(original)
                changes = scene_edits.get(scene["scene_no"], {})
                for key in ("positive_prompt", "negative_prompt", "crowd"):
                    if changes.get(key) is not None:
                        scene[key] = changes[key].strip()
                raw_placements = changes.get("placements")
                if raw_placements is None:
                    raw_placements = scene.get("placements", [])
                scene["placements"] = normalize_scene_placements(raw_placements, cast)
                if changes.get("cast_absent") is not None:
                    scene["cast_absent"] = changes["cast_absent"]
                if scene.get("cast_absent") and scene["placements"]:
                    raise ValueError(f"第 {scene['scene_no']} 幕已標記沒有具名角色，請清除角色站位。")
                if not scene["positive_prompt"]:
                    raise ValueError(f"第 {scene['scene_no']} 幕需要正向提示詞。")
                if engine_changed or scene != original or (
                    _scene_cast_signature(scene["placements"], old_cast_by_id)
                    != _scene_cast_signature(scene["placements"], new_cast_by_id)
                ):
                    scene.pop("rendered_version_id", None)
                draft["scenes"][i] = scene

            draft["cast"] = cast
            draft["revision"] += 1
            if approve:
                draft["status"] = "rendering"
                draft.pop("render_error", None)
                if engine_changed:
                    request["engine_id"] = engine_id
                if edits.get("auto_review") is not None:
                    auto_review = bool(edits["auto_review"])
                    draft["auto_review"] = auto_review
                    request["auto_review"] = auto_review
            self._write_session(session_id, data)
            return draft, request

    def update_storyboard_render(
        self,
        session_id: str,
        draft_id: str,
        *,
        scene_no: int | None = None,
        version_id: str | None = None,
        status: str | None = None,
        error: str = "",
        diagnostic: str | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            data = self._read_session(session_id)
            draft = data.get("storyboard_draft")
            if not draft or draft["draft_id"] != draft_id or draft["status"] != "rendering":
                return None
            if scene_no is not None:
                scene = next(item for item in draft["scenes"] if item["scene_no"] == scene_no)
                scene["rendered_version_id"] = version_id
            if status is not None:
                draft["status"] = status
                draft["revision"] += 1
                if error:
                    draft["render_error"] = error
            if diagnostic is not None:
                draft["diagnostic"] = diagnostic
            self._write_session(session_id, data)
            return draft

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            sdir = self.session_dir(session_id)
            if not sdir.exists():
                return False
            shutil.rmtree(sdir)
            self._summaries.pop(session_id, None)
            return True

    def update_character_bible(
        self,
        session_id: str,
        character_bible: str | None = None,
        title: str | None = None,
        *,
        character_personality: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            data = self._read_session(session_id)
            if character_bible is not None:
                data["character_bible"] = character_bible.strip()
            if character_personality is not None:
                data["character_personality"] = character_personality.strip()
            if title is not None and title.strip():
                data["title"] = title.strip()[:80]
            return self._write_session(session_id, data)

    def set_character_bible_if_empty(self, session_id: str, character_bible: str) -> str:
        with self._lock:
            data = self._read_session(session_id)
            existing = (data.get("character_bible") or "").strip()
            if existing or not character_bible:
                return existing
            data["character_bible"] = character_bible
            self._write_session(session_id, data)
            return character_bible

    def update_prompt_draft(
        self, session_id: str, *, positive_prompt: str, negative_prompt: str
    ) -> dict[str, Any]:
        with self._lock:
            data = self._read_session(session_id)
            data["prompt_draft"] = {
                "positive_prompt": positive_prompt,
                "negative_prompt": negative_prompt,
            }
            return self._write_session(session_id, data)

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        kind: str = "chat",
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            data = self._read_session(session_id)
            msg = {
                "message_id": f"msg_{uuid.uuid4().hex[:10]}",
                "role": role,
                "kind": kind,
                "content": content,
                "created_at": _now_iso(),
                "meta": meta or {},
            }
            data.setdefault("messages", []).append(msg)
            # Auto-title new default session from first user prompt
            if (
                role == "user"
                and data.get("title") in {"新繪圖工作坊", "未命名畫室"}
                and len(data["messages"]) <= 2
                and content.strip()
            ):
                clean = content.strip().replace("\n", " ")
                data["title"] = clean[:28] + ("…" if len(clean) > 28 else "")
            self._write_session(session_id, data)
            return msg

    def save_image_bytes(
        self,
        session_id: str,
        image_bytes: bytes,
        prefix: str = "ver",
        ext: str = ".png",
    ) -> str:
        img_dir = self.images_dir(session_id)
        safe_prefix = re.sub(r"[^a-zA-Z0-9_-]", "", prefix) or "ver"
        filename = f"{safe_prefix}_{int(time.time())}_{uuid.uuid4().hex[:6]}{ext}"
        target = img_dir / filename
        target.write_bytes(image_bytes)
        return filename

    def get_image_path(self, session_id: str, filename: str) -> Path:
        sid = self._validate_session_id(session_id)
        fn = self._validate_filename(filename)
        img_dir = (self.root_dir / sid / "images").resolve()
        target = (img_dir / fn).resolve()
        if target.parent != img_dir or not target.is_file():
            raise FileNotFoundError(f"Image not found: {filename}")
        return target

    def add_version(self, session_id: str, version_record: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            data = self._read_session(session_id)
            versions = data.setdefault("versions", [])
            versions.append(version_record)
            if version_record.get("is_best") or not data.get("best_version_id"):
                for v in versions:
                    v["is_best"] = v["version_id"] == version_record["version_id"]
                data["best_version_id"] = version_record["version_id"]
            self._write_session(session_id, data)
            return version_record

    def update_version_critique(
        self,
        session_id: str,
        version_id: str,
        critique: dict[str, Any],
        *,
        promote_to_best: bool,
    ) -> dict[str, Any]:
        with self._lock:
            data = self._read_session(session_id)
            versions = data.get("versions", [])
            target = next((v for v in versions if v.get("version_id") == version_id), None)
            if target is None:
                raise FileNotFoundError(f"Version not found: {version_id}")
            target["critique"] = critique
            target["score"] = critique.get("overall_score")
            target["passed"] = bool(critique.get("passed"))
            if promote_to_best:
                for v in versions:
                    v["is_best"] = v.get("version_id") == version_id
                data["best_version_id"] = version_id
            self._write_session(session_id, data)
            return target

    def select_best_version(self, session_id: str, version_id: str) -> dict[str, Any]:
        with self._lock:
            data = self._read_session(session_id)
            versions = data.get("versions", [])
            target = next((v for v in versions if v.get("version_id") == version_id), None)
            if target is None:
                raise FileNotFoundError(f"Version not found: {version_id}")
            for v in versions:
                v["is_best"] = v.get("version_id") == version_id
            data["best_version_id"] = version_id
            self._write_session(session_id, data)
            return target

    def get_best_version(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            data = self._read_session(session_id)
            best_id = data.get("best_version_id")
            versions = data.get("versions", [])
            if best_id:
                hit = next((v for v in versions if v.get("version_id") == best_id), None)
                if hit is not None:
                    return hit
            return versions[-1] if versions else None
