"""Atomic JSON persistence for Atelier sessions, chat history, versions, and Character Bible."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
import uuid
from typing import Any

from .config import SESSIONS_DIR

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


class SessionStore:
    """Thread-safe session storage on local disk."""

    def __init__(self, root_dir: Path = SESSIONS_DIR) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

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
        return json.loads(sf.read_text(encoding="utf-8"))

    def _write_session(self, session_id: str, data: dict[str, Any]) -> dict[str, Any]:
        data["updated_at"] = _now_iso()
        _atomic_write_json(self._session_file(session_id), data)
        return data

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            items: list[dict[str, Any]] = []
            for entry in self.root_dir.iterdir():
                if not entry.is_dir():
                    continue
                sf = entry / "session.json"
                if not sf.is_file():
                    continue
                try:
                    data = json.loads(sf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                versions = data.get("versions", [])
                best_id = data.get("best_version_id")
                best_ver = next((v for v in versions if v.get("version_id") == best_id), None)
                if best_ver is None and versions:
                    best_ver = versions[-1]
                items.append(
                    {
                        "session_id": data["session_id"],
                        "title": data.get("title", "未命名畫室"),
                        "created_at": data.get("created_at"),
                        "updated_at": data.get("updated_at"),
                        "message_count": len(data.get("messages", [])),
                        "version_count": len(versions),
                        "best_version_id": best_id,
                        "cover_url": best_ver.get("image_url") if best_ver else None,
                    }
                )
            items.sort(key=lambda x: x.get("updated_at") or "", reverse=True)
            return items

    def create_session(self, title: str = "新繪圖工作坊", character_bible: str = "") -> dict[str, Any]:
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
                "best_version_id": None,
                "messages": [],
                "versions": [],
            }
            return self._write_session(sid, data)

    def get_session(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            return self._read_session(session_id)

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            sdir = self.session_dir(session_id)
            if not sdir.exists():
                return False
            shutil.rmtree(sdir)
            return True

    def update_character_bible(
        self,
        session_id: str,
        character_bible: str,
        title: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            data = self._read_session(session_id)
            data["character_bible"] = character_bible.strip()
            if title is not None and title.strip():
                data["title"] = title.strip()[:80]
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
