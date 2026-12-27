"""FastAPI application for Project Ero — Atelier."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import asynccontextmanager
import ctypes
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
from typing import Any, Literal
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent_loop import AtelierOrchestrator, EventBroker, RunRequest
from .config import (
    APP_TITLE,
    APP_VERSION,
    DEFAULT_TARGET_SCORE,
    LOCAL_CLIENT_HOSTS,
    MAX_ITERATIONS_CAP,
    MAX_STORYBOARD_SCENES,
    STATIC_DIR,
    WEBUI_HOST,
    WEBUI_PORT,
)
from .engines import ComfyUIEngine, SDWebUIEngine
from .generation_info import read_png_generation
from .llm_service import GemmaService
from .plugin_advisor import search_recommended_plugins
from .preferences import PreferencesStore
from .session_store import SessionStore
from .system_monitor import apply_background_priority, get_low_priority_mode, get_resource_snapshot
from .tag_search import search_danbooru_tags

STATIC_DIR.mkdir(parents=True, exist_ok=True)


def _open_in_file_manager(target_path: Path, *, select_file: bool = False) -> None:
    """Open Windows Explorer cleanly with SW_SHOWNORMAL, selecting target file when present."""
    resolved = target_path.resolve()
    norm = os.path.normpath(str(resolved))
    if sys.platform == "win32":
        shell32 = getattr(getattr(ctypes, "windll", None), "shell32", None)
        if shell32 is not None:
            shell32.ShellExecuteW.restype = ctypes.c_void_p
        if select_file and resolved.is_file():
            if shell32 is not None:
                rc = shell32.ShellExecuteW(None, "open", "explorer.exe", f'/select,"{norm}"', None, 1)
                if (rc or 0) > 32:
                    return
            os.startfile(os.path.normpath(str(resolved.parent)))
            return
        if shell32 is not None:
            rc = shell32.ShellExecuteW(None, "open", norm, None, None, 1)
            if (rc or 0) > 32:
                return
        os.startfile(norm)
        return
    subprocess.Popen(["xdg-open", norm])


class LLMStartBody(BaseModel):
    device_mode: str = Field(default="cpu", pattern="^(cpu|hybrid|vulkan)$")
    enable_vision: bool = True
    wait_ready: bool = False


class SessionCreateBody(BaseModel):
    title: str = Field(default="新繪圖工作坊", max_length=80)
    character_bible: str = Field(default="", max_length=2000)
    character_personality: str = Field(default="", max_length=2000)


class CharacterUpdateBody(BaseModel):
    character_bible: str | None = Field(default=None, max_length=2000)
    character_personality: str | None = Field(default=None, max_length=2000)
    title: str | None = Field(default=None, max_length=80)


class PromptDraftBody(BaseModel):
    positive_prompt: str = Field(max_length=4000)
    negative_prompt: str = Field(max_length=4000)


class MessageBody(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    mode: str = Field(default="auto_loop", pattern="^(auto_loop|single|chat|tournament|storyboard)$")
    prompt_draft: PromptDraftBody | None = None
    storyboard_mode: Literal["supervised", "unattended"] | None = None
    supervision: Literal["supervised", "unattended"] | None = None
    auto_review: bool = True
    engine_id: str = Field(default="sd_webui", pattern="^(sd_webui|comfyui)$")
    model: str = Field(default="", max_length=260)
    width: int = Field(default=832, ge=256, le=2048)
    height: int = Field(default=1216, ge=256, le=2048)
    steps: int = Field(default=26, ge=1, le=80)
    cfg_scale: float = Field(default=5.5, ge=1.0, le=20.0)
    sampler: str = Field(default="Euler a", max_length=64)
    scheduler: str = Field(default="Automatic", max_length=64)
    vae: str = Field(default="auto", max_length=260)
    clip_skip: int = Field(default=0, ge=0, le=4)
    seed: int = Field(default=-1, ge=-1)
    max_iterations: int = Field(default=4, ge=1, le=MAX_ITERATIONS_CAP)
    target_score: int = Field(default=DEFAULT_TARGET_SCORE, ge=50, le=99)
    scene_count: int = Field(default=4, ge=2, le=MAX_STORYBOARD_SCENES)
    use_adetailer: bool = True
    adetailer_models: list[str] = Field(default_factory=lambda: ["face_yolov8n.pt", "hand_yolov8n.pt"])
    hires_mode: str = Field(default="final_only", pattern="^(off|final_only|always)$")
    hr_scale: float = Field(default=1.5, ge=1.1, le=2.5)
    hr_upscaler: str = Field(default="R-ESRGAN 4x+ Anime6B", max_length=120)
    hr_steps: int = Field(default=15, ge=1, le=60)
    hr_denoise: float = Field(default=0.45, ge=0.1, le=0.8)
    use_cfg_fix: bool = False
    use_expert_council: bool = False
    ai_auto_tune: bool = False
    clarify_before_draw: bool = False
    skip_clarify: bool = False
    clarify_round: int = Field(default=0, ge=0, le=10)
    original_request: str | None = Field(default=None, max_length=4000)
    clarify_answers: list[dict[str, str]] = Field(default_factory=list)
    loras: list[dict[str, Any]] = Field(default_factory=list, max_length=16)
    base_version_id: str | None = Field(default=None, max_length=64)
    reference_image_b64: str | None = Field(default=None, max_length=12_000_000)
    denoise: float = Field(default=0.55, ge=0.1, le=1.0)
    refiner_model: str = Field(default="", max_length=260)
    refiner_denoise: float = Field(default=0.40, ge=0.15, le=0.65)


class StoryboardCastBody(BaseModel):
    id: str = Field(max_length=64)
    name: str = Field(max_length=120)
    appearance: str = Field(max_length=4000)
    default_wardrobe: str = Field(default="", max_length=1000)


class StoryboardPlacementBody(BaseModel):
    character_id: str = Field(max_length=64)
    position: str = Field(max_length=20)
    action: str = Field(default="", max_length=1000)
    wardrobe: str = Field(default="", max_length=1000)


class StoryboardSceneBody(BaseModel):
    scene_no: int = Field(ge=1, le=MAX_STORYBOARD_SCENES)
    positive_prompt: str | None = Field(default=None, max_length=8000)
    negative_prompt: str | None = Field(default=None, max_length=8000)
    placements: list[StoryboardPlacementBody] | None = Field(default=None, max_length=6)
    crowd: str | None = Field(default=None, max_length=2000)
    cast_absent: bool | None = None


class StoryboardEditBody(BaseModel):
    revision: int = Field(ge=1)
    cast: list[StoryboardCastBody] | None = Field(default=None, max_length=6)
    scenes: list[StoryboardSceneBody] | None = Field(default=None, max_length=MAX_STORYBOARD_SCENES)
    engine_id: Literal["sd_webui", "comfyui"] | None = None
    auto_review: bool | None = None


class UpscaleBody(BaseModel):
    engine_id: str = Field(default="sd_webui", pattern="^(sd_webui|comfyui)$")
    mode: str = Field(default="extras", pattern="^(extras|sd_upscale)$")
    upscaler: str = Field(default="R-ESRGAN 4x+ Anime6B", max_length=120)
    scale: float = Field(default=2.0, ge=1.1, le=4.0)
    denoise: float = Field(default=0.35, ge=0.1, le=0.65)


class RepairDetailsBody(BaseModel):
    engine_id: str = Field(default="sd_webui", pattern="^(sd_webui|comfyui)$")
    target: str = Field(default="hand_face", pattern="^(hand_face|hand|face)$")


class OpenFolderBody(BaseModel):
    version_id: str | None = Field(default=None, max_length=64)


class PriorityBody(BaseModel):
    low_priority: bool = True


class PreferencesUpdateBody(BaseModel):
    global_negative: str | None = Field(default=None, max_length=4000)
    global_positive_prefix: str | None = Field(default=None, max_length=2000)
    enable_web_tag_lookup: bool | None = None


def create_app(
    *,
    store: SessionStore | None = None,
    llm: GemmaService | None = None,
    engines: dict[str, Any] | None = None,
    prefs: PreferencesStore | None = None,
) -> FastAPI:
    session_store = store or SessionStore()
    llm_service = llm or GemmaService()
    prefs_store = prefs or PreferencesStore()
    engine_map = engines or {
        "sd_webui": SDWebUIEngine(),
        "comfyui": ComfyUIEngine(),
    }
    broker = EventBroker()
    orchestrator = AtelierOrchestrator(
        session_store, llm_service, engine_map, broker=broker, prefs=prefs_store
    )
    status_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="atelier-status")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        orchestrator.cancel_run()
        llm_service.stop()
        status_pool.shutdown(wait=False)

    app = FastAPI(title=APP_TITLE, version=APP_VERSION, lifespan=lifespan)
    app.state.store = session_store
    app.state.llm = llm_service
    app.state.prefs = prefs_store
    app.state.engines = engine_map
    app.state.broker = broker
    app.state.orchestrator = orchestrator

    @app.middleware("http")
    async def local_only_guard(request: Request, call_next):
        client_host = request.client.host if request.client else ""
        if client_host not in LOCAL_CLIENT_HOSTS:
            return JSONResponse(status_code=403, content={"detail": "Local access only"})
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            if origin is not None:
                if origin == "null":
                    return JSONResponse(status_code=403, content={"detail": "Cross-origin write blocked"})
                orig_host = (urlparse(origin).hostname or "").lower()
                if orig_host not in {"127.0.0.1", "localhost", "::1"}:
                    return JSONResponse(status_code=403, content={"detail": "Cross-origin write blocked"})
        return await call_next(request)

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="index.html missing")
        return FileResponse(index_path)

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        f_res = status_pool.submit(get_resource_snapshot)
        f_llm = status_pool.submit(llm_service.status)
        f_eng = {eid: status_pool.submit(eng.check_health) for eid, eng in engine_map.items()}
        # Apply one endpoint-wide deadline. Calling result(timeout=...) one future
        # at a time lets slow checks add their timeouts together.
        status_futures = [f_res, f_llm, *f_eng.values()]
        wait(status_futures, timeout=6.0)
        try:
            if not f_res.done():
                raise TimeoutError("resource check timed out")
            res_dict = f_res.result().to_dict()
        except Exception:
            res_dict = {}
        try:
            if not f_llm.done():
                raise TimeoutError("LLM status check timed out")
            llm_dict = f_llm.result()
        except Exception as exc:
            llm_dict = {"online": False, "loading": False, "vision_enabled": False, "last_error": str(exc)}
        eng_dicts: dict[str, Any] = {}
        for eid, fut in f_eng.items():
            try:
                if not fut.done():
                    raise TimeoutError("engine health check timed out")
                eng_dicts[eid] = fut.result().to_dict()
            except Exception as exc:
                eng_dicts[eid] = {"engine_id": eid, "online": False, "error": str(exc)}
        return {
            "app": APP_TITLE,
            "version": APP_VERSION,
            "resources": res_dict,
            "llm": llm_dict,
            "engines": eng_dicts,
            "preferences": prefs_store.get(),
            "active_run": orchestrator.get_active_run(),
            "low_priority": get_low_priority_mode(),
        }

    @app.post("/api/system/priority")
    def api_set_priority(body: PriorityBody) -> dict[str, Any]:
        return apply_background_priority(body.low_priority)

    @app.get("/api/preferences")
    def api_get_preferences() -> dict[str, Any]:
        return prefs_store.get()

    @app.put("/api/preferences")
    def api_put_preferences(body: PreferencesUpdateBody) -> dict[str, Any]:
        return prefs_store.update(
            global_negative=body.global_negative,
            global_positive_prefix=body.global_positive_prefix,
            enable_web_tag_lookup=body.enable_web_tag_lookup,
        )

    @app.get("/api/tags/search")
    def api_search_tags(q: str = "", limit: int = 12) -> dict[str, Any]:
        safe_limit = max(1, min(50, int(limit)))
        tags = search_danbooru_tags(q, limit=safe_limit)
        return {"query": q, "tags": tags}

    @app.get("/api/plugins/discover")
    def api_plugins_discover(q: str = "", limit: int = 8) -> dict[str, Any]:
        safe_limit = max(1, min(30, int(limit)))
        return search_recommended_plugins(query=q, limit=safe_limit)

    @app.get("/api/sessions/{session_id}/contact-sheet")
    def api_session_contact_sheet(session_id: str, limit: int = 4) -> Response:
        try:
            png_bytes = orchestrator.export_session_contact_sheet(session_id, limit=limit)
            return Response(
                content=png_bytes,
                media_type="image/png",
                headers={"Content-Disposition": f'attachment; filename="{session_id}_contact_sheet.png"'},
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/export-lora-dataset")
    def api_export_lora_dataset(session_id: str) -> dict[str, Any]:
        try:
            return orchestrator.export_lora_dataset(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/llm/start")
    def api_llm_start(body: LLMStartBody) -> dict[str, Any]:
        try:
            return llm_service.start(
                device_mode=body.device_mode,
                enable_vision=body.enable_vision,
                wait_ready=body.wait_ready,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/versions/{version_id}/repair-details")
    def api_repair_details(session_id: str, version_id: str, body: RepairDetailsBody) -> dict[str, Any]:
        try:
            ver = orchestrator.repair_details_version(
                session_id=session_id,
                version_id=version_id,
                engine_id=body.engine_id,
                target=body.target,
            )
            return {"ok": True, "version": ver}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except InterruptedError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/open-folder")
    def api_open_folder(session_id: str, body: OpenFolderBody | None = None) -> dict[str, Any]:
        try:
            session = session_store.get_session(session_id)
            img_dir = session_store.images_dir(session_id)
            vid = body.version_id if body else None
            if vid:
                ver = next((v for v in session.get("versions", []) if v.get("version_id") == vid), None)
                if ver and ver.get("filename"):
                    target_path = session_store.get_image_path(session_id, ver["filename"])
                    _open_in_file_manager(target_path, select_file=True)
                    return {"ok": True, "path": str(target_path)}
            _open_in_file_manager(img_dir, select_file=False)
            return {"ok": True, "path": str(img_dir)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/llm/stop")
    def api_llm_stop() -> dict[str, Any]:
        return llm_service.stop()

    @app.post("/api/engines/{engine_id}/launch")
    def api_engine_launch(engine_id: str) -> dict[str, Any]:
        eng = engine_map.get(engine_id)
        if eng is None:
            raise HTTPException(status_code=404, detail="Unknown engine")
        ok, msg = eng.launch_local()
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        return {"ok": True, "message": msg}

    @app.get("/api/engines/{engine_id}/models")
    def api_engine_models(engine_id: str) -> dict[str, Any]:
        eng = engine_map.get(engine_id)
        if eng is None:
            raise HTTPException(status_code=404, detail="Unknown engine")
        status = eng.check_health()
        return status.to_dict()

    @app.get("/api/sessions")
    def api_list_sessions() -> dict[str, Any]:
        sessions = session_store.list_sessions()
        if not sessions:
            first = session_store.create_session()
            sessions = [
                {
                    "session_id": first["session_id"],
                    "title": first["title"],
                    "created_at": first["created_at"],
                    "updated_at": first["updated_at"],
                    "message_count": 0,
                    "version_count": 0,
                    "best_version_id": None,
                    "cover_url": None,
                }
            ]
        return {"sessions": sessions}

    @app.post("/api/sessions")
    def api_create_session(body: SessionCreateBody) -> dict[str, Any]:
        return session_store.create_session(
            title=body.title,
            character_bible=body.character_bible,
            character_personality=body.character_personality,
        )

    @app.get("/api/sessions/{session_id}")
    def api_get_session(session_id: str) -> dict[str, Any]:
        try:
            return orchestrator.get_session(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/sessions/{session_id}")
    def api_delete_session(session_id: str) -> dict[str, Any]:
        try:
            ok = orchestrator.delete_session_safe(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not ok:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"ok": True}

    @app.patch("/api/sessions/{session_id}/character")
    def api_update_character(session_id: str, body: CharacterUpdateBody) -> dict[str, Any]:
        try:
            return session_store.update_character_bible(
                session_id,
                body.character_bible,
                title=body.title,
                character_personality=body.character_personality,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/message")
    def api_send_message(session_id: str, body: MessageBody) -> dict[str, Any]:
        draft = body.prompt_draft
        if draft is not None and body.mode != "chat":
            raise HTTPException(status_code=400, detail="提示詞草稿討論請使用聊天模式。")
        ref_b64 = body.reference_image_b64
        if ref_b64 and "," in ref_b64 and ref_b64.startswith("data:"):
            ref_b64 = ref_b64.split(",", 1)[1]

        req = RunRequest(
            session_id=session_id,
            message=body.message,
            mode=body.mode,
            storyboard_mode=body.storyboard_mode if body.mode == "storyboard" else None,
            supervision=body.supervision,
            auto_review=body.auto_review,
            prompt_draft=draft.model_dump() if draft is not None else None,
            engine_id=body.engine_id,
            model=body.model,
            width=body.width,
            height=body.height,
            steps=body.steps,
            cfg_scale=body.cfg_scale,
            sampler=body.sampler,
            scheduler=body.scheduler,
            vae=body.vae,
            clip_skip=body.clip_skip,
            seed=body.seed,
            max_iterations=body.max_iterations,
            target_score=body.target_score,
            scene_count=body.scene_count,
            use_adetailer=body.use_adetailer,
            adetailer_models=body.adetailer_models,
            hires_mode=body.hires_mode,
            hr_scale=body.hr_scale,
            hr_upscaler=body.hr_upscaler,
            hr_steps=body.hr_steps,
            hr_denoise=body.hr_denoise,
            use_cfg_fix=body.use_cfg_fix,
            use_expert_council=body.use_expert_council,
            ai_auto_tune=body.ai_auto_tune,
            clarify_before_draw=body.clarify_before_draw,
            skip_clarify=body.skip_clarify,
            clarify_round=body.clarify_round,
            original_request=body.original_request,
            clarify_answers=body.clarify_answers,
            loras=body.loras,
            base_version_id=body.base_version_id,
            reference_image_b64=ref_b64,
            denoise=body.denoise,
            refiner_model=body.refiner_model,
            refiner_denoise=body.refiner_denoise,
        )
        try:
            run_id = orchestrator.start_run(req)
            return {"ok": True, "run_id": run_id}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.patch("/api/sessions/{session_id}/prompt-draft")
    def api_update_prompt_draft(session_id: str, body: PromptDraftBody) -> dict[str, Any]:
        try:
            return session_store.update_prompt_draft(session_id, **body.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    def edit_storyboard(
        session_id: str, draft_id: str, body: StoryboardEditBody, *, approve: bool
    ) -> dict[str, Any]:
        try:
            return orchestrator.edit_storyboard(
                session_id, draft_id, body.model_dump(exclude_none=True), approve=approve
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.patch("/api/sessions/{session_id}/storyboard/{draft_id}")
    def api_edit_storyboard(session_id: str, draft_id: str, body: StoryboardEditBody) -> dict[str, Any]:
        return edit_storyboard(session_id, draft_id, body, approve=False)

    @app.post("/api/sessions/{session_id}/storyboard/{draft_id}/approve")
    def api_approve_storyboard(session_id: str, draft_id: str, body: StoryboardEditBody) -> dict[str, Any]:
        return edit_storyboard(session_id, draft_id, body, approve=True)

    @app.post("/api/runs/{run_id}/cancel")
    def api_cancel_run(run_id: str) -> dict[str, Any]:
        ok = orchestrator.cancel_run(run_id=run_id)
        return {"ok": ok}

    @app.post("/api/sessions/{session_id}/versions/{version_id}/select-best")
    def api_select_best(session_id: str, version_id: str) -> dict[str, Any]:
        try:
            ver = session_store.select_best_version(session_id, version_id)
            broker.publish(session_id, "best_changed", {"version_id": version_id})
            return {"ok": True, "version": ver}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/versions/{version_id}/upscale")
    def api_upscale_version(session_id: str, version_id: str, body: UpscaleBody) -> dict[str, Any]:
        try:
            ver = orchestrator.upscale_version(
                session_id=session_id,
                version_id=version_id,
                engine_id=body.engine_id,
                mode=body.mode,
                upscaler=body.upscaler,
                scale=body.scale,
                denoise=body.denoise,
            )
            return {"ok": True, "version": ver}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except NotImplementedError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except InterruptedError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}/images/{filename}")
    def api_get_image(session_id: str, filename: str) -> FileResponse:
        try:
            path = session_store.get_image_path(session_id, filename)
            return FileResponse(
                path,
                media_type="image/png",
                headers={"Cache-Control": "private, max-age=86400, immutable"},
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}/versions/{version_id}/generation")
    def api_get_version_generation(session_id: str, version_id: str) -> dict[str, Any] | None:
        try:
            session = session_store.get_session(session_id)
            version = next((item for item in session["versions"] if item["version_id"] == version_id), None)
            if version is None:
                raise FileNotFoundError("找不到指定底片。")
            if version.get("generation"):
                return version["generation"]
            path = session_store.get_image_path(session_id, version["filename"])
            return read_png_generation(path, version)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}/events")
    async def api_session_events(session_id: str, request: Request) -> StreamingResponse:
        try:
            session_store.get_session(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        sub_q = broker.subscribe(session_id)

        async def event_stream():
            idle_ticks = 0
            try:
                yield f"event: ready\ndata: {json.dumps({'session_id': session_id})}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        evt = await asyncio.to_thread(sub_q.get, True, 1.5)
                        idle_ticks = 0
                        evt_type = evt.get("type", "message")
                        yield f"event: {evt_type}\ndata: {json.dumps(evt, ensure_ascii=False)}\n\n"
                    except queue.Empty:
                        idle_ticks += 1
                        if idle_ticks >= 10:
                            idle_ticks = 0
                            yield ": keepalive\n\n"
            finally:
                broker.unsubscribe(session_id, sub_q)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("webui.app:app", host=WEBUI_HOST, port=WEBUI_PORT, reload=False)
