"""FastAPI integration tests for Project Ero Atelier endpoints."""

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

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


class ImageDummyEngine(DummyEngine):
    def __init__(self, eid: str, png: bytes) -> None:
        super().__init__(eid)
        self.png = png
        self.generate_requests = []
        self.upscale_calls = []

    def generate(self, req: GenerationRequest, cancel_event=None) -> GenerationResult:
        self.generate_requests.append(req)
        return GenerationResult(self.png, seed=7, model="mock-model", engine=self.engine_id)

    def upscale_image(self, image_bytes: bytes, **kwargs) -> GenerationResult:
        self.upscale_calls.append(kwargs)
        return GenerationResult(self.png, seed=7, model="mock-model", engine=self.engine_id)


def _png_bytes(color=(220, 50, 80)) -> bytes:
    image = Image.new("RGB", (8, 8), color)
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


class TestAtelierAPI(unittest.TestCase):
    def test_status_uses_one_deadline_and_keeps_per_probe_fallbacks(self) -> None:
        class FakeFuture:
            def __init__(self, *, value=None, error=None, done=True) -> None:
                self.value = value
                self.error = error
                self._done = done

            def done(self):
                return self._done

            def result(self):
                if self.error:
                    raise self.error
                return self.value

        engine_status = EngineStatus(
            engine_id="sd_webui", display_name="sd_webui", online=True, url="http://mock"
        )
        futures = [
            FakeFuture(done=False),  # Resource probe exceeded the shared deadline.
            FakeFuture(error=RuntimeError("LLM probe failed")),
            FakeFuture(value=engine_status),
            FakeFuture(done=False),  # Engine probe exceeded the shared deadline.
        ]

        class FakeStatusPool:
            def __init__(self, **_kwargs) -> None:
                self.submit_count = 0

            def submit(self, _fn):
                future = futures[self.submit_count]
                self.submit_count += 1
                return future

            def shutdown(self, **_kwargs):
                pass

        wait_calls = []

        def fake_wait(submitted, timeout):
            wait_calls.append((list(submitted), timeout))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("webui.app.ThreadPoolExecutor", FakeStatusPool), patch(
                "webui.app.wait", side_effect=fake_wait
            ):
                app = create_app(
                    store=SessionStore(root / "sessions"),
                    llm=DummyLLM(),
                    engines={
                        "sd_webui": DummyEngine("sd_webui"),
                        "comfyui": DummyEngine("comfyui"),
                    },
                    prefs=PreferencesStore(root / "prefs.json"),
                )
                with TestClient(app) as client:
                    response = client.get("/api/status")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["resources"], {})
        self.assertFalse(payload["llm"]["online"])
        self.assertEqual(payload["llm"]["last_error"], "LLM probe failed")
        self.assertTrue(payload["engines"]["sd_webui"]["online"])
        self.assertFalse(payload["engines"]["comfyui"]["online"])
        self.assertEqual(payload["engines"]["comfyui"]["error"], "engine health check timed out")
        self.assertIn("active_run", payload)
        self.assertEqual(len(wait_calls), 1)
        submitted, timeout = wait_calls[0]
        self.assertEqual(submitted, futures)
        self.assertEqual(timeout, 6.0)

    def test_message_supervision_and_auto_review_fields_preserve_legacy_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            app = create_app(store=store, llm=DummyLLM(), engines={"sd_webui": DummyEngine("sd_webui")})
            with TestClient(app) as client:
                sid = client.post("/api/sessions", json={}).json()["session_id"]
                captured = []
                def capture_request(req):
                    captured.append(req)
                    return "run_mock"

                with patch.object(app.state.orchestrator, "start_run", side_effect=capture_request):
                    old = client.post(f"/api/sessions/{sid}/message", json={
                        "message": "舊版有人值守分鏡", "mode": "storyboard", "storyboard_mode": "supervised",
                    })
                    new = client.post(f"/api/sessions/{sid}/message", json={
                        "message": "有人值守單圖", "mode": "single", "supervision": "supervised", "auto_review": False,
                    })
                    auto = client.post(f"/api/sessions/{sid}/message", json={
                        "message": "無人值守選秀", "mode": "tournament", "supervision": "unattended",
                    })

                self.assertEqual([old.status_code, new.status_code, auto.status_code], [200, 200, 200])
                self.assertEqual(captured[0].storyboard_mode, "supervised")
                self.assertIsNone(captured[0].supervision)
                self.assertTrue(captured[0].auto_review)
                self.assertEqual(captured[1].supervision, "supervised")
                self.assertFalse(captured[1].auto_review)
                self.assertEqual(captured[2].supervision, "unattended")
                self.assertTrue(captured[2].auto_review)

    def test_storyboard_auto_review_override_applies_only_on_approval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            app = create_app(store=store, llm=DummyLLM(), engines={"sd_webui": DummyEngine("sd_webui")})
            with TestClient(app) as client:
                from dataclasses import asdict
                from webui.agent_loop import RunRequest

                sid = client.post("/api/sessions", json={}).json()["session_id"]
                draft_id = "board_test"
                draft = {
                    "draft_id": draft_id, "status": "pending", "revision": 1,
                    "output_mode": "single", "auto_review": True, "cast": [],
                    "scenes": [{
                        "scene_no": 1, "positive_prompt": "shared prompt", "negative_prompt": "",
                        "placements": [], "crowd": "", "rendered_version_id": "ver_done01",
                    }],
                }
                request = asdict(RunRequest(
                    session_id=sid, message="預覽單圖", mode="single",
                    supervision="supervised", auto_review=True,
                ))
                store.save_storyboard(sid, draft, request)

                approved_requests = []
                with patch.object(
                    app.state.orchestrator, "_start_run_locked",
                    side_effect=lambda req: approved_requests.append(req) or "run_mock",
                ):
                    edited = client.patch(f"/api/sessions/{sid}/storyboard/{draft_id}", json={
                        "revision": 1, "auto_review": False,
                    })
                    self.assertEqual(edited.status_code, 200)
                    after_edit = store.get_session(sid)
                    self.assertTrue(after_edit["storyboard_draft"]["auto_review"])
                    self.assertTrue(after_edit["_storyboard_request"]["auto_review"])
                    self.assertEqual(after_edit["storyboard_draft"]["scenes"][0]["rendered_version_id"], "ver_done01")

                    approved = client.post(f"/api/sessions/{sid}/storyboard/{draft_id}/approve", json={
                        "revision": 2, "auto_review": False,
                    })

                self.assertEqual(approved.status_code, 200)
                after_approval = store.get_session(sid)
                self.assertFalse(after_approval["storyboard_draft"]["auto_review"])
                self.assertFalse(after_approval["_storyboard_request"]["auto_review"])
                self.assertEqual(after_approval["storyboard_draft"]["output_mode"], "single")
                self.assertEqual(after_approval["storyboard_draft"]["scenes"][0]["rendered_version_id"], "ver_done01")
                self.assertEqual(len(approved_requests), 1)
                self.assertEqual(approved_requests[0].supervision, "supervised")
                self.assertFalse(approved_requests[0].auto_review)
                self.assertEqual(approved_requests[0].storyboard_plan["output_mode"], "single")

    def test_version_image_hq_repair_exports_and_error_responses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = SessionStore(root / "sessions")
            png = _png_bytes()
            engine = ImageDummyEngine("sd_webui", png)
            app = create_app(
                store=store,
                llm=DummyLLM(),
                engines={"sd_webui": engine},
                prefs=PreferencesStore(root / "prefs.json"),
            )
            with TestClient(app) as client:
                created = client.post("/api/sessions", json={"title": "測試畫室", "character_bible": "silver hair"})
                self.assertEqual(created.status_code, 200)
                sid = created.json()["session_id"]
                self.assertEqual(client.get("/api/sessions").status_code, 200)
                self.assertEqual(client.get(f"/api/sessions/{sid}").json()["title"], "測試畫室")

                filename = store.save_image_bytes(sid, png)
                version = {
                    "version_id": "ver_test01", "filename": filename,
                    "image_url": f"/api/sessions/{sid}/images/{filename}",
                    "engine": "sd_webui", "model": "mock-model", "width": 8, "height": 8,
                    "steps": 20, "cfg_scale": 5.5, "positive_prompt": "<lora:style:1>, blue sky",
                    "negative_prompt": "blurry", "mode": "single", "round_index": 1,
                    "is_best": True, "generation": {"parameters": {"prompt": "blue sky"}},
                }
                store.add_version(sid, version)
                image_response = client.get(version["image_url"])
                self.assertEqual(image_response.status_code, 200)
                self.assertEqual(image_response.headers["content-type"], "image/png")
                self.assertEqual(image_response.content, png)
                self.assertEqual(client.get(f"/api/sessions/{sid}/images/..secret.png").status_code, 400)

                generation = client.get(f"/api/sessions/{sid}/versions/ver_test01/generation")
                self.assertEqual(generation.status_code, 200)
                self.assertEqual(generation.json(), {"parameters": {"prompt": "blue sky"}})
                self.assertEqual(client.get(f"/api/sessions/{sid}/versions/missing/generation").status_code, 404)

                selected = client.post(f"/api/sessions/{sid}/versions/ver_test01/select-best")
                self.assertEqual(selected.status_code, 200)
                self.assertEqual(store.get_best_version(sid)["version_id"], "ver_test01")
                self.assertEqual(client.post(f"/api/sessions/{sid}/versions/missing/select-best").status_code, 404)

                hq = client.post(f"/api/sessions/{sid}/versions/ver_test01/upscale", json={"mode": "extras", "scale": 2})
                self.assertEqual(hq.status_code, 200)
                hq_version = hq.json()["version"]
                self.assertEqual(hq_version["parent_version_id"], "ver_test01")
                self.assertEqual(hq_version["mode"], "upscale_extras")
                self.assertEqual(len(engine.upscale_calls), 1)
                self.assertEqual(client.post(f"/api/sessions/{sid}/versions/missing/upscale", json={}).status_code, 404)
                self.assertEqual(client.post(f"/api/sessions/{sid}/versions/ver_test01/upscale", json={"scale": 9}).status_code, 422)
                self.assertEqual(client.post(f"/api/sessions/{sid}/versions/ver_test01/upscale", json={"engine_id": "comfyui"}).status_code, 400)

                repaired = client.post(f"/api/sessions/{sid}/versions/ver_test01/repair-details", json={"target": "hand"})
                self.assertEqual(repaired.status_code, 200)
                repair_version = repaired.json()["version"]
                self.assertEqual(repair_version["parent_version_id"], "ver_test01")
                self.assertTrue(engine.generate_requests[-1].use_adetailer)
                self.assertEqual(engine.generate_requests[-1].adetailer_models, ["hand_yolov8n.pt"])
                self.assertEqual(client.post(f"/api/sessions/{sid}/versions/missing/repair-details", json={}).status_code, 404)
                self.assertEqual(client.post(f"/api/sessions/{sid}/versions/ver_test01/repair-details", json={"engine_id": "comfyui"}).status_code, 400)

                sheet = client.get(f"/api/sessions/{sid}/contact-sheet?limit=2")
                self.assertEqual(sheet.status_code, 200)
                self.assertEqual(sheet.headers["content-type"], "image/png")
                self.assertTrue(sheet.content.startswith(b"\x89PNG"))
                self.assertEqual(client.get(f"/api/sessions/{sid}/contact-sheet").status_code, 200)

                # API endpoint normally writes to BASE_DIR; route through the real exporter with a temp output root.
                from webui.agent_loop import AtelierOrchestrator
                original_export = AtelierOrchestrator.export_lora_dataset
                with patch(
                    "webui.agent_loop.AtelierOrchestrator.export_lora_dataset",
                    autospec=True,
                    side_effect=lambda orchestrator, session_id: original_export(
                        orchestrator, session_id, output_root=root / "lora"
                    ),
                ):
                    result = client.post(f"/api/sessions/{sid}/export-lora-dataset")
                self.assertEqual(result.status_code, 200)
                payload = result.json()
                self.assertEqual(payload["count"], 3)
                out = Path(payload["output_dir"])
                self.assertTrue((out / "README.txt").is_file())
                captions = list(out.glob("*.txt"))
                self.assertTrue(any("silver hair" in p.read_text(encoding="utf-8") for p in captions))
                self.assertTrue(all("<lora:" not in p.read_text(encoding="utf-8") for p in captions if p.name != "README.txt"))

                self.assertEqual(client.get("/api/sessions/missing/contact-sheet").status_code, 404)
                empty = client.post("/api/sessions", json={}).json()["session_id"]
                self.assertEqual(client.get(f"/api/sessions/{empty}/contact-sheet").status_code, 404)
                self.assertEqual(client.post(f"/api/sessions/{empty}/export-lora-dataset").status_code, 404)
                self.assertEqual(client.delete(f"/api/sessions/{empty}").status_code, 200)
                self.assertEqual(client.get(f"/api/sessions/{empty}").status_code, 404)

    def test_cancel_endpoint_and_sse_ready_event(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            engine = DummyEngine("sd_webui")
            app = create_app(store=store, llm=DummyLLM(), engines={"sd_webui": engine})
            with TestClient(app) as client:
                sid = client.post("/api/sessions", json={}).json()["session_id"]
                self.assertEqual(client.get("/api/sessions/missing/events").status_code, 404)
                from starlette.requests import Request
                route = next(r for r in app.routes if getattr(r, "path", None) == "/api/sessions/{session_id}/events")

                async def receive():
                    return {"type": "http.request", "body": b"", "more_body": False}

                async def read_events():
                    scope = {"type": "http", "method": "GET", "path": f"/api/sessions/{sid}/events", "headers": [], "client": ("testclient", 123)}
                    request = Request(scope, receive)
                    response = await route.endpoint(sid, request)
                    app.state.broker.publish(sid, "loop_finished", {"status": "cancelled"})
                    chunks = []
                    iterator = response.body_iterator
                    try:
                        chunks.append(await anext(iterator))
                        chunks.append(await anext(iterator))
                    finally:
                        await iterator.aclose()
                    return response, chunks

                response, chunks = asyncio.run(read_events())
                self.assertEqual(response.media_type, "text/event-stream")
                self.assertEqual(response.headers["Cache-Control"], "no-cache")
                self.assertIn("event: ready", chunks[0])
                self.assertIn(sid, chunks[0])
                self.assertIn("event: loop_finished", chunks[1])
                self.assertIn('"status": "cancelled"', chunks[1])
                self.assertNotIn(sid, app.state.broker._subs)

                from webui.agent_loop import ActiveRun
                active = ActiveRun(run_id="run_test", session_id=sid, engine_id="sd_webui")
                app.state.orchestrator._active_run = active
                with patch.object(engine, "interrupt", return_value=True) as interrupt:
                    self.assertEqual(client.post("/api/runs/other/cancel").json(), {"ok": False})
                    self.assertFalse(active.cancel_event.is_set())
                    self.assertEqual(client.post("/api/runs/run_test/cancel").json(), {"ok": True})
                    self.assertTrue(active.cancel_event.is_set())
                    interrupt.assert_called_once()

                blocked = client.post(f"/api/sessions/{sid}/character", json={}, headers={"origin": "https://evil.example"})
                self.assertEqual(blocked.status_code, 403)

    def test_prompt_draft_discussion_uses_chat_and_keeps_saved_draft(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            llm = DummyLLM()
            engine = DummyEngine("sd_webui")
            app = create_app(store=store, llm=llm, engines={"sd_webui": engine})
            with TestClient(app) as client, patch.object(llm, "chat", create=True, return_value="建議調整光線") as chat:
                sid = client.post("/api/sessions", json={}).json()["session_id"]
                root = f"/api/sessions/{sid}"
                saved = {"positive_prompt": "soft lighting", "negative_prompt": "harsh shadows"}
                working = {"positive_prompt": "misty forest", "negative_prompt": "neon lights"}
                self.assertEqual(client.patch(root + "/prompt-draft", json=saved).json()["prompt_draft"], saved)
                self.assertEqual(client.patch(root + "/prompt-draft", json={
                    "positive_prompt": "x" * 4001, "negative_prompt": "",
                }).status_code, 422)
                body = {"mode": "storyboard", "message": "幫我檢查光線", "prompt_draft": working}
                self.assertEqual(client.post(root + "/message", json=body).status_code, 400)
                events = app.state.broker.subscribe(sid)
                body["mode"] = "chat"
                self.assertEqual(client.post(root + "/message", json=body).status_code, 200)
                for _ in range(5):
                    event = events.get(timeout=2)
                    if event["type"] == "loop_finished":
                        break
                self.assertEqual(event["type"], "loop_finished")
                self.assertEqual(event["status"], "completed")
                self.assertIn("misty forest", chat.call_args.args[0])
                self.assertIn("neon lights", chat.call_args.args[0])
                session = client.get(root).json()
                self.assertEqual(session["messages"][0]["content"], body["message"])
                self.assertEqual(session["prompt_draft"], saved)
                self.assertEqual(session["versions"], [])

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
                self.assertEqual(r_prefs.json()["global_negative"], "")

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

                saved = client.patch(f"/api/sessions/{sid}/character", json={
                    "character_personality": "  怕失敗，遇到危險會先撤退求援  ",
                })
                self.assertEqual(saved.status_code, 200)
                self.assertEqual(saved.json()["character_personality"], "怕失敗，遇到危險會先撤退求援")
                self.assertEqual(saved.json()["character_bible"], "white hair, amber eyes")
                appearance = client.patch(f"/api/sessions/{sid}/character", json={"character_bible": "cat ears"})
                self.assertEqual(appearance.json()["character_personality"], "怕失敗，遇到危險會先撤退求援")
                cleared = client.patch(f"/api/sessions/{sid}/character", json={"character_personality": ""})
                self.assertEqual(cleared.json()["character_personality"], "")
                self.assertEqual(cleared.json()["character_bible"], "cat ears")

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
