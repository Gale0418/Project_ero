"""FastAPI integration tests for Project Ero Atelier endpoints."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from webui.app import create_app
from webui.engines.base import EngineStatus, GenerationRequest, GenerationResult, ImageEngine
from webui.preferences import PreferencesStore
from webui.session_store import SessionStore


class DummyEngine(ImageEngine):
    def __init__(self, eid: str) -> None:
        self.engine_id = eid
        self.display_name = eid

    def check_health(self) -> EngineStatus:
        return EngineStatus(engine_id=self.engine_id, display_name=self.display_name, online=False, url="http://127.0.0.1:1")

    def list_models(self) -> list[str]:
        return []

    def get_progress(self) -> dict:
        return {"progress": 0.0, "state": "offline"}

    def generate(self, req: GenerationRequest, cancel_event=None) -> GenerationResult:
        raise RuntimeError("offline")

    def interrupt(self) -> bool:
        return False

    def launch_local(self) -> tuple[bool, str]:
        return False, "mock"


class DummyLLM:
    def status(self):
        return {"online": False, "loading": False, "vision_enabled": False}

    def start(self, **kwargs):
        return {"online": True, "loading": False, "vision_enabled": False}

    def stop(self):
        return {"online": False, "loading": False, "vision_enabled": False}


class TestAtelierAPI(unittest.TestCase):
    def test_status_sessions_and_security_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            prefs = PreferencesStore(Path(tmp) / "prefs.json")
            app = create_app(
                store=store,
                llm=DummyLLM(),
                engines={"sd_webui": DummyEngine("sd_webui"), "comfyui": DummyEngine("comfyui")},
                prefs=prefs,
            )
            with TestClient(app) as client:
                r_index = client.get("/")
                self.assertEqual(r_index.status_code, 200)

                r_status = client.get("/api/status")
                self.assertEqual(r_status.status_code, 200)
                body = r_status.json()
                self.assertIn("resources", body)
                self.assertIn("preferences", body)
                self.assertIn("low_priority", body)
                self.assertIn("sd_webui", body["engines"])
                self.assertIn("comfyui", body["engines"])

                with patch("webui.system_monitor.find_pids_by_image_name", return_value=[99999]), patch(
                    "webui.system_monitor.set_process_priority_by_pid", return_value=True
                ) as mock_prio:
                    r_prio_on = client.post("/api/system/priority", json={"low_priority": True})
                    self.assertEqual(r_prio_on.status_code, 200)
                    self.assertTrue(r_prio_on.json()["low_priority"])
                    self.assertIn(99999, r_prio_on.json()["llama_pids"])
                    self.assertGreaterEqual(mock_prio.call_count, 2)
                    r_prio_off = client.post("/api/system/priority", json={"low_priority": False})
                    self.assertEqual(r_prio_off.status_code, 200)
                    self.assertFalse(r_prio_off.json()["low_priority"])

                r_prefs = client.get("/api/preferences")
                self.assertEqual(r_prefs.status_code, 200)
                self.assertIn("large breasts", r_prefs.json()["global_negative"])

                r_put = client.put(
                    "/api/preferences",
                    json={"global_negative": "large breasts, thick thighs", "enable_web_tag_lookup": False},
                )
                self.assertEqual(r_put.status_code, 200)
                self.assertFalse(r_put.json()["enable_web_tag_lookup"])

                r_create = client.post("/api/sessions", json={"title": "白髮貓耳", "character_bible": "white hair, cat ears"})
                self.assertEqual(r_create.status_code, 200)
                sid = r_create.json()["session_id"]

                r_patch = client.patch(f"/api/sessions/{sid}/character", json={"character_bible": "white hair, amber eyes"})
                self.assertEqual(r_patch.status_code, 200)
                self.assertEqual(r_patch.json()["character_bible"], "white hair, amber eyes")

                # Path traversal must be rejected
                r_bad = client.get(f"/api/sessions/{sid}/images/..secret.png")
                self.assertEqual(r_bad.status_code, 400)

                r_plug = client.get("/api/plugins/discover")
                self.assertEqual(r_plug.status_code, 200)
                self.assertIn("builtin_highlights", r_plug.json())

                with patch("webui.app._open_in_file_manager") as mock_open:
                    r_open = client.post(f"/api/sessions/{sid}/open-folder", json={"version_id": None})
                    self.assertEqual(r_open.status_code, 200)
                    self.assertTrue(r_open.json()["ok"])
                    self.assertIn(sid, r_open.json()["path"])
                    mock_open.assert_called_once()
                    self.assertEqual(mock_open.call_args.kwargs.get("select_file"), False)

                r_del = client.delete(f"/api/sessions/{sid}")
                self.assertEqual(r_del.status_code, 200)


if __name__ == "__main__":
    unittest.main()
