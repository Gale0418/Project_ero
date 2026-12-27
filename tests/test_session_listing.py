"""Offline session index checks. Only temporary synthetic JSON is read or written."""
import json
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from webui.session_store import SessionStore


class SessionListingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = SessionStore(self.root)

    def test_corrupt_neighbour_does_not_hide_healthy_sessions(self):
        sid = self.store.create_session("Healthy")["session_id"]
        for i, data in enumerate([
            [], None, {}, {"session_id": "bad0", "versions": [None]},
            {"session_id": "bad1", "messages": None},
            {"session_id": "bad2", "updated_at": []},
            {"session_id": "bad3", "title": {}},
        ]):
            path = self.root / f"bad_{i}" / "session.json"
            path.parent.mkdir()
            path.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual([s["session_id"] for s in self.store.list_sessions()], [sid])

    def test_repeated_listing_decodes_only_changed_files_and_returns_detached_rows(self):
        first = self.store.create_session("North")["session_id"]
        self.store.create_session("South")
        with patch("webui.session_store.json.loads", wraps=json.loads) as decode:
            rows = self.store.list_sessions()
            self.assertEqual(decode.call_count, 2)
            rows[0]["title"] = "Caller edit"
            self.assertEqual({r["title"] for r in self.store.list_sessions()}, {"North", "South"})
            self.assertEqual(decode.call_count, 2)
            self.store.append_message(first, "user", "Water level")
            decode.reset_mock()
            current = {r["session_id"]: r for r in self.store.list_sessions()}
            self.assertEqual(decode.call_count, 1)
            self.assertEqual(current[first]["message_count"], 1)

    def test_external_atomic_replacement_deletion_and_recovery(self):
        sid = self.store.create_session("North")["session_id"]
        path = self.store.session_dir(sid) / "session.json"
        self.assertEqual(self.store.list_sessions()[0]["title"], "North")
        before = path.stat()
        replacement = path.with_suffix(".tmp")
        replacement.write_bytes(path.read_bytes().replace(b"North", b"South"))
        os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
        os.replace(replacement, path)
        self.assertEqual(self.store.list_sessions()[0]["title"], "South")
        path.write_text("{", encoding="utf-8")
        self.assertEqual(self.store.list_sessions(), [])
        path.write_text(json.dumps({"session_id": sid}), encoding="utf-8")
        self.assertEqual(self.store.list_sessions()[0]["title"], "未命名畫室")
        self.store.delete_session(sid)
        self.assertEqual(self.store.list_sessions(), [])

    def test_seeded_history_matches_cold_index_and_best_version(self):
        rng = random.Random(9063)
        ids = [self.store.create_session(label)["session_id"] for label in ("A", "B", "C")]
        for index in range(32):
            sid = rng.choice(ids)
            versions = self.store.get_session(sid)["versions"]
            operation = rng.choice(["add", "message", "select", "rename"])
            if operation == "message":
                self.store.append_message(sid, "user", f"Report {index}")
            elif operation == "rename":
                self.store.update_character_bible(sid, title=f"Station {index}")
            elif operation == "select" and versions:
                self.store.select_best_version(sid, rng.choice(versions)["version_id"])
            else:
                self.store.add_version(sid, {
                    "version_id": f"v{index}", "image_url": f"/{index}.png",
                    "is_best": bool(rng.getrandbits(1)),
                })
            rows = self.store.list_sessions()
            self.assertEqual(rows, SessionStore(self.root).list_sessions())
            changed = next(r for r in rows if r["session_id"] == sid)
            best = self.store.get_best_version(sid)
            self.assertEqual(changed["cover_url"], best["image_url"] if best else None)
