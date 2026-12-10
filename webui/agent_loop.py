"""Agentic Image Generation orchestrator: Auto-Loop, 2x2 Tournament, Storyboard, Streaming Chat, Contact Sheet & LoRA Dataset."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import io
import json
from pathlib import Path
import queue
import re
import shutil
import threading
import time
import uuid
from typing import Any
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from .config import BASE_DIR, DEFAULT_NEGATIVE_PROMPT, DEFAULT_TARGET_SCORE, MAX_ITERATIONS_CAP, MAX_STORYBOARD_SCENES, MIN_FREE_RAM_GB
from .engines.base import GenerationRequest, ImageEngine
from .engines.sd_webui import infer_model_profile, models_match
from .llm_service import GemmaService, resolve_prompt_conflicts
from .preferences import PreferencesStore, merge_tag_lists
from .session_store import SessionStore
from .system_monitor import check_resource_admission
from .tag_search import lookup_trending_hints


def _embed_png_metadata(image_bytes: bytes, metadata: dict[str, Any]) -> bytes:
    """Attach Atelier provenance metadata into PNG tEXt chunks safely."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            png_info = PngImagePlugin.PngInfo()
            for k, v in (img.info or {}).items():
                if isinstance(v, str):
                    png_info.add_text(k, v)
            png_info.add_text("project_ero_atelier", json.dumps(metadata, ensure_ascii=False))
            out = io.BytesIO()
            img.save(out, format="PNG", pnginfo=png_info)
            return out.getvalue()
    except Exception:
        return image_bytes


def _load_cjk_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load Windows Traditional Chinese UI font for crisp contact sheet captions."""
    for font_path in (
        Path(r"C:\Windows\Fonts\msjhbd.ttc"),
        Path(r"C:\Windows\Fonts\msjh.ttc"),
        Path(r"C:\Windows\Fonts\mingliu.ttc"),
    ):
        if font_path.is_file():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def build_contact_sheet_bytes(
    image_items: list[tuple[str, bytes]],
    *,
    cell_width: int = 440,
    cell_height: int = 620,
    columns: int = 2,
    header_title: str = "PROJECT ERO ATELIER · CONTACT SHEET",
) -> bytes:
    """Compose labeled image panels onto a clean warm-paper contact sheet PNG."""
    if not image_items:
        raise ValueError("沒有可供合成接觸表的圖片")

    cols = max(1, min(columns, len(image_items)))
    rows = (len(image_items) + cols - 1) // cols
    pad = 24
    header_h = 46
    label_h = 34
    total_w = pad + cols * (cell_width + pad)
    total_h = header_h + pad + rows * (cell_height + label_h + pad)

    canvas = Image.new("RGB", (total_w, total_h), color=(244, 239, 230))
    draw = ImageDraw.Draw(canvas)
    header_font = _load_cjk_font(18)
    badge_font = _load_cjk_font(13)

    draw.text((pad, 14), header_title[:80], fill=(31, 29, 26), font=header_font)
    draw.line([(pad, header_h - 4), (total_w - pad, header_h - 4)], fill=(210, 200, 184), width=2)

    for idx, (label, raw_bytes) in enumerate(image_items):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_width + pad)
        y0 = header_h + pad + r * (cell_height + label_h + pad)

        # Card frame
        draw.rectangle([x0 - 2, y0 - 2, x0 + cell_width + 2, y0 + cell_height + label_h + 2], outline=(205, 194, 178), fill=(252, 249, 243))
        with Image.open(io.BytesIO(raw_bytes)) as src:
            rgb = src.convert("RGB")
            rgb.thumbnail((cell_width, cell_height), Image.Resampling.LANCZOS)
            iw, ih = rgb.size
            ox = x0 + (cell_width - iw) // 2
            oy = y0 + (cell_height - ih) // 2
            canvas.paste(rgb, (ox, oy))

        # Badge pill in top-left corner of cell
        short_lbl = (label or f"#{idx + 1}")[:28]
        bbox = draw.textbbox((0, 0), short_lbl, font=badge_font)
        txt_w = max(24, (bbox[2] - bbox[0]))
        badge_w = max(44, min(cell_width - 16, txt_w + 18))
        draw.rectangle([x0 + 8, y0 + 8, x0 + 8 + badge_w, y0 + 34], fill=(198, 75, 50))
        draw.text((x0 + 16, y0 + 12), short_lbl, fill=(255, 250, 245), font=badge_font)
        draw.text((x0 + 10, y0 + cell_height + 8), short_lbl, fill=(55, 50, 44), font=badge_font)

    out = io.BytesIO()
    canvas.save(out, format="PNG")
    return out.getvalue()


@dataclass
class RunRequest:
    session_id: str
    message: str
    mode: str = "auto_loop"  # "auto_loop" | "single" | "chat" | "tournament" | "storyboard"
    engine_id: str = "sd_webui"
    model: str = ""
    width: int = 832
    height: int = 1216
    steps: int = 26
    cfg_scale: float = 5.5
    sampler: str = "Euler a"
    scheduler: str = "Automatic"
    vae: str = "auto"
    clip_skip: int = 0
    seed: int = -1
    max_iterations: int = 4
    target_score: int = DEFAULT_TARGET_SCORE
    scene_count: int = 4
    use_adetailer: bool = True
    adetailer_models: list[str] = field(
        default_factory=lambda: ["face_yolov8n.pt", "hand_yolov8n.pt"]
    )
    hires_mode: str = "final_only"  # "off" | "final_only" | "always"
    hr_scale: float = 1.5
    hr_upscaler: str = "R-ESRGAN 4x+ Anime6B"
    hr_steps: int = 15
    hr_denoise: float = 0.45
    use_cfg_fix: bool = False
    use_expert_council: bool = False
    ai_auto_tune: bool = False
    clarify_before_draw: bool = False
    skip_clarify: bool = False
    clarify_round: int = 0
    original_request: str | None = None
    clarify_answers: list[dict[str, str]] = field(default_factory=list)
    loras: list[dict[str, Any]] = field(default_factory=list)
    base_version_id: str | None = None
    reference_image_b64: str | None = None
    denoise: float = 0.55
    refiner_model: str = ""
    refiner_denoise: float = 0.40


@dataclass
class ActiveRun:
    run_id: str
    session_id: str
    cancel_event: threading.Event = field(default_factory=threading.Event)
    started_at: float = field(default_factory=time.monotonic)
    stage: str = "queued"
    current_round: int = 0
    max_rounds: int = 1
    engine_id: str = "sd_webui"
    stage_started_at: float = field(default_factory=time.monotonic)
    stage_durations: dict[str, float] = field(
        default_factory=lambda: {
            "planning": 0.0,
            "generating": 0.0,
            "critiquing": 0.0,
            "refining": 0.0,
            "deciding": 0.0,
        }
    )
    llm_tokens: int = 0
    llm_tok_s: float = 0.0
    llm_burst_started_at: float = 0.0
    model_swaps: int = 0
    backtracks: int = 0
    last_model: str = ""

    def mark_stage(self, new_stage: str) -> None:
        if not new_stage or new_stage == self.stage:
            return
        now = time.monotonic()
        elapsed = max(0.0, now - self.stage_started_at)
        if self.stage in self.stage_durations:
            self.stage_durations[self.stage] += elapsed
        self.stage = new_stage
        self.stage_started_at = now
        if new_stage in {"planning", "critiquing", "chatting"}:
            self.llm_burst_started_at = now

    def record_tokens(self, tok_n: int) -> None:
        now = time.monotonic()
        if self.llm_burst_started_at <= 0.0 or tok_n <= 1:
            self.llm_burst_started_at = now
        self.llm_tokens = max(0, int(tok_n))
        dt = max(0.15, now - self.llm_burst_started_at)
        self.llm_tok_s = round(self.llm_tokens / dt, 1)

    def record_model_use(self, model_name: str) -> None:
        clean = (model_name or "").strip()
        if not clean:
            return
        if self.last_model and not models_match(clean, self.last_model):
            self.model_swaps += 1
        self.last_model = clean

    def telemetry_snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        durations = {k: round(v, 1) for k, v in self.stage_durations.items()}
        if self.stage in durations:
            durations[self.stage] = round(
                self.stage_durations[self.stage] + max(0.0, now - self.stage_started_at), 1
            )
        return {
            "elapsed_sec": round(max(0.0, now - self.started_at), 1),
            "stage": self.stage,
            "stage_durations": durations,
            "llm_tokens": self.llm_tokens,
            "llm_tok_s": self.llm_tok_s,
            "model_swaps": self.model_swaps,
            "backtracks": self.backtracks,
        }


class EventBroker:
    """Per-session pub/sub queue for Server-Sent Events."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subs: dict[str, list[queue.Queue[dict[str, Any]]]] = {}

    def subscribe(self, session_id: str) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=512)
        with self._lock:
            self._subs.setdefault(session_id, []).append(q)
        return q

    def unsubscribe(self, session_id: str, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            lst = self._subs.get(session_id)
            if lst and q in lst:
                lst.remove(q)
            if lst is not None and not lst:
                self._subs.pop(session_id, None)

    def publish(self, session_id: str, event_type: str, data: dict[str, Any]) -> None:
        payload = {"type": event_type, "session_id": session_id, "ts": time.time(), **data}
        with self._lock:
            subs = list(self._subs.get(session_id, []))
        for q in subs:
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(payload)
                except Exception:
                    pass


class AtelierOrchestrator:
    """Coordinates Gemma director/critic and image engines with version backtracking."""

    def __init__(
        self,
        store: SessionStore,
        llm: GemmaService,
        engines: dict[str, ImageEngine],
        broker: EventBroker | None = None,
        prefs: PreferencesStore | None = None,
        min_free_ram_gb: float = MIN_FREE_RAM_GB,
    ) -> None:
        self.store = store
        self.llm = llm
        self.engines = engines
        self.broker = broker or EventBroker()
        self.prefs = prefs or PreferencesStore()
        self.min_free_ram_gb = min_free_ram_gb
        self._run_lock = threading.Lock()
        self._active_run: ActiveRun | None = None

    def get_active_run(self) -> dict[str, Any] | None:
        with self._run_lock:
            if self._active_run is None:
                return None
            r = self._active_run
            return {
                "run_id": r.run_id,
                "session_id": r.session_id,
                "stage": r.stage,
                "current_round": r.current_round,
                "max_rounds": r.max_rounds,
                "engine_id": r.engine_id,
                "elapsed_sec": round(time.monotonic() - r.started_at, 1),
                "telemetry": r.telemetry_snapshot(),
            }

    def start_run(self, req: RunRequest) -> str:
        if req.engine_id not in self.engines:
            raise ValueError(f"不支援的繪圖引擎：{req.engine_id}")

        if req.mode in {"single", "chat"}:
            max_rounds = 1
        elif req.mode == "tournament":
            max_rounds = 4
        elif req.mode == "storyboard":
            max_rounds = max(2, min(MAX_STORYBOARD_SCENES, int(req.scene_count)))
        else:
            max_rounds = max(1, min(MAX_ITERATIONS_CAP, int(req.max_iterations)))

        run_id = f"run_{uuid.uuid4().hex[:10]}"
        active = ActiveRun(
            run_id=run_id,
            session_id=req.session_id,
            max_rounds=max_rounds,
            engine_id=req.engine_id,
        )

        with self._run_lock:
            self.store.get_session(req.session_id)
            if self._active_run is not None:
                raise RuntimeError("目前已有繪圖任務在進行中，請等待完成或先按下中止。")
            self._active_run = active

        worker = threading.Thread(
            target=self._execute_run,
            args=(active, req),
            name=f"atelier-{run_id}",
            daemon=True,
        )
        worker.start()
        return run_id

    def delete_session_safe(self, session_id: str) -> bool:
        """Delete a session atomically under _run_lock so it never races with an active run or start_run."""
        with self._run_lock:
            if self._active_run is not None and self._active_run.session_id == session_id:
                raise RuntimeError("該畫室正在繪圖中，請先中止再刪除")
            return self.store.delete_session(session_id)

    def cancel_run(self, run_id: str | None = None) -> bool:
        with self._run_lock:
            active = self._active_run
            if active is None:
                return False
            if run_id and active.run_id != run_id:
                return False
            active.cancel_event.set()
            engine = self.engines.get(active.engine_id)
        if engine is not None:
            engine.interrupt()
        return True

    def export_session_contact_sheet(self, session_id: str, limit: int = 4) -> bytes:
        session = self.store.get_session(session_id)
        candidates = [
            v
            for v in session.get("versions", [])
            if v.get("mode") not in {"contact_sheet", "storyboard_sheet"}
        ]
        selected = candidates[-max(1, min(6, limit)) :]
        if not selected:
            raise FileNotFoundError("此畫室還沒有任何可拼圖的生成版本")
        items: list[tuple[str, bytes]] = []
        for idx, v in enumerate(selected, start=1):
            label = v.get("scene_title") or f"R{v.get('round_index', idx)}"
            if v.get("score") is not None:
                label += f" ({v['score']})"
            if v.get("is_best"):
                label = f"* {label}"
            raw = self.store.get_image_path(session_id, v["filename"]).read_bytes()
            items.append((label, raw))
        return build_contact_sheet_bytes(items, header_title=f"ATELIER · {session.get('title', session_id)}")

    def export_lora_dataset(self, session_id: str, output_root: Path | None = None) -> dict[str, Any]:
        session = self.store.get_session(session_id)
        candidates = [
            v
            for v in session.get("versions", [])
            if v.get("mode") not in {"contact_sheet", "storyboard_sheet"}
        ]
        if not candidates:
            raise FileNotFoundError("此畫室尚無圖片可供匯出 LoRA 訓練資料集")

        root = Path(output_root) if output_root else (BASE_DIR / "outputs" / "lora_datasets")
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", session.get("title") or session_id).strip("_") or session_id
        target_dir = root / f"{slug}_{session_id[-6:]}"
        target_dir.mkdir(parents=True, exist_ok=True)

        exported = 0
        for idx, v in enumerate(candidates, start=1):
            src_img = self.store.get_image_path(session_id, v["filename"])
            stem = f"{idx:03d}_{v['version_id']}"
            shutil.copy2(src_img, target_dir / f"{stem}.png")
            # Strip <lora:...> tags from training captions
            clean_prompt = re.sub(r"<lora:[^>]+>", "", v.get("positive_prompt") or "")
            caption = merge_tag_lists(session.get("character_bible", ""), clean_prompt)
            (target_dir / f"{stem}.txt").write_text(caption + "\n", encoding="utf-8")
            exported += 1

        readme = (
            f"Kohya_ss LoRA Training Dataset exported from {session_id}\n"
            f"Images: {exported} (.png + .txt caption pairs)\n"
            f"Character Bible: {session.get('character_bible') or '(none)'}\n"
            "Note: Open Kohya_ss / OneTrainer and point image folder here to train SDXL LoRA safely.\n"
        )
        (target_dir / "README.txt").write_text(readme, encoding="utf-8")
        return {
            "ok": True,
            "output_dir": str(target_dir),
            "count": exported,
            "note": f"已匯出 {exported} 組 PNG＋TXT 訓練標籤至 {target_dir}，可直接交給 Kohya_ss 訓練！",
        }

    def upscale_version(
        self,
        *,
        session_id: str,
        version_id: str,
        engine_id: str = "sd_webui",
        mode: str = "extras",
        upscaler: str = "R-ESRGAN 4x+ Anime6B",
        scale: float = 2.0,
        denoise: float = 0.35,
    ) -> dict[str, Any]:
        if engine_id not in self.engines:
            raise ValueError(f"不支援的繪圖引擎：{engine_id}")
        transient = ActiveRun(
            run_id=f"up_{uuid.uuid4().hex[:8]}",
            session_id=session_id,
            stage="upscaling",
            engine_id=engine_id,
        )
        with self._run_lock:
            if self._active_run is not None:
                raise RuntimeError("目前已有繪圖任務在進行中，請稍候完成再放大。")
            session = self.store.get_session(session_id)
            ver = next((v for v in session.get("versions", []) if v.get("version_id") == version_id), None)
            if ver is None:
                raise FileNotFoundError(f"找不到版本：{version_id}")
            self._active_run = transient

        try:
            engine = self.engines[engine_id]
            src_bytes = self.store.get_image_path(session_id, ver["filename"]).read_bytes()
            res = engine.upscale_image(
                src_bytes,
                mode=mode,
                upscaler=upscaler,
                scale=scale,
                denoise=denoise,
                positive_prompt=ver.get("positive_prompt", ""),
                negative_prompt=ver.get("negative_prompt", ""),
                steps=int(ver.get("steps") or 20),
                cfg_scale=float(ver.get("cfg_scale") or 5.5),
            )

            new_ver_id = f"ver_{uuid.uuid4().hex[:8]}"
            provenance = {
                "version_id": new_ver_id,
                "parent_version_id": ver["version_id"],
                "upscale_mode": mode,
                "upscaler": upscaler,
                "scale": scale,
                "engine": res.engine,
                "model": res.model or ver.get("model", ""),
            }
            final_bytes = _embed_png_metadata(res.image_bytes, provenance)
            filename = self.store.save_image_bytes(session_id, final_bytes, prefix="hq")
            with Image.open(io.BytesIO(final_bytes)) as im:
                w, h = im.size

            new_record = {
                "version_id": new_ver_id,
                "run_id": ver.get("run_id"),
                "round_index": ver.get("round_index", 1),
                "filename": filename,
                "image_url": f"/api/sessions/{session_id}/images/{filename}",
                "engine": res.engine,
                "model": res.model or ver.get("model", ""),
                "seed": ver.get("seed", -1),
                "steps": ver.get("steps", 20),
                "cfg_scale": ver.get("cfg_scale", 5.5),
                "width": w,
                "height": h,
                "mode": f"upscale_{mode}",
                "denoise": denoise if mode == "sd_upscale" else 0.0,
                "positive_prompt": ver.get("positive_prompt", ""),
                "negative_prompt": ver.get("negative_prompt", ""),
                "parent_version_id": ver["version_id"],
                "score": ver.get("score"),
                "passed": ver.get("passed"),
                "critique": ver.get("critique"),
                "is_best": True,
                "is_hq_final": True,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            self.store.add_version(session_id, new_record)
            self.broker.publish(session_id, "version_created", {"version": new_record})
            self.broker.publish(session_id, "best_changed", {"version_id": new_ver_id})
            msg = self.store.append_message(
                session_id,
                "assistant",
                f"✨ 已將 R{ver.get('round_index', '?')} 高清放大為 {w}×{h}（{upscaler} ×{scale:g}）！",
                kind="summary",
                meta={"version_id": new_ver_id, "promoted": True},
            )
            self.broker.publish(session_id, "chat_reply", {"message": msg})
            return new_record
        finally:
            with self._run_lock:
                if self._active_run is transient:
                    self._active_run = None

    def repair_details_version(
        self,
        *,
        session_id: str,
        version_id: str,
        engine_id: str = "sd_webui",
        target: str = "hand_face",
    ) -> dict[str, Any]:
        """Run low-denoise img2img + targeted ADetailer pass to fix hands/face while keeping composition."""
        if engine_id not in self.engines:
            raise ValueError(f"不支援的繪圖引擎：{engine_id}")
        transient = ActiveRun(
            run_id=f"fix_{uuid.uuid4().hex[:8]}",
            session_id=session_id,
            stage="repairing",
            engine_id=engine_id,
        )
        with self._run_lock:
            if self._active_run is not None:
                raise RuntimeError("目前已有繪圖任務在進行中，請稍候完成再執行細節修復。")
            session = self.store.get_session(session_id)
            ver = next((v for v in session.get("versions", []) if v.get("version_id") == version_id), None)
            if ver is None:
                raise FileNotFoundError(f"找不到版本：{version_id}")
            self._active_run = transient

        try:
            ad_models = (
                ["hand_yolov8n.pt"]
                if target == "hand"
                else ["face_yolov8n.pt"]
                if target == "face"
                else ["hand_yolov8n.pt", "face_yolov8n.pt"]
            )
            cur_prefs = self.prefs.get()
            neg = merge_tag_lists(
                ver.get("negative_prompt", ""),
                DEFAULT_NEGATIVE_PROMPT,
                cur_prefs.get("global_negative", ""),
                "broken wrist, twisted arm, mutated hands, extra fingers, missing fingers, fused fingers",
            )
            src_bytes = self.store.get_image_path(session_id, ver["filename"]).read_bytes()
            gen_req = GenerationRequest(
                positive_prompt=ver.get("positive_prompt", ""),
                negative_prompt=neg,
                width=int(ver.get("width") or 832),
                height=int(ver.get("height") or 1216),
                steps=max(20, int(ver.get("steps") or 24)),
                cfg_scale=float(ver.get("cfg_scale") or 5.5),
                seed=-1,
                model=ver.get("model", ""),
                mode="img2img",
                init_image_bytes=src_bytes,
                denoising_strength=0.08,
                use_adetailer=True,
                adetailer_models=ad_models,
            )
            res = self.engines[engine_id].generate(gen_req, cancel_event=transient.cancel_event)

            new_ver_id = f"ver_{uuid.uuid4().hex[:8]}"
            provenance = {
                "version_id": new_ver_id,
                "parent_version_id": ver["version_id"],
                "repair_target": target,
                "engine": res.engine,
                "model": res.model or ver.get("model", ""),
            }
            final_bytes = _embed_png_metadata(res.image_bytes, provenance)
            filename = self.store.save_image_bytes(session_id, final_bytes, prefix="fix")
            with Image.open(io.BytesIO(final_bytes)) as im:
                w, h = im.size

            new_record: dict[str, Any] = {
                "version_id": new_ver_id,
                "run_id": ver.get("run_id"),
                "round_index": ver.get("round_index", 1),
                "filename": filename,
                "image_url": f"/api/sessions/{session_id}/images/{filename}",
                "engine": res.engine,
                "model": res.model or ver.get("model", ""),
                "seed": res.seed,
                "steps": gen_req.steps,
                "cfg_scale": gen_req.cfg_scale,
                "width": w,
                "height": h,
                "mode": "repair_details",
                "denoise": 0.08,
                "positive_prompt": ver.get("positive_prompt", ""),
                "negative_prompt": neg,
                "parent_version_id": ver["version_id"],
                "score": ver.get("score"),
                "passed": ver.get("passed"),
                "critique": ver.get("critique"),
                "is_best": True,
                "is_hq_final": False,
                "scene_title": "🩹 修手修臉",
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            self.store.add_version(session_id, new_record)
            self.broker.publish(session_id, "version_created", {"version": new_record})
            self.broker.publish(session_id, "best_changed", {"version_id": new_ver_id})

            score_note = ""
            crit: dict[str, Any] = {}
            if self.llm.status().get("vision_enabled"):
                crit = self.llm.critique_image(
                    final_bytes,
                    user_request="檢查手部手指、手腕與臉部五官修復成果",
                    positive_prompt=new_record["positive_prompt"],
                    negative_prompt=neg,
                    checklist=["手部手指自然無骨折", "五官精緻無變形", "保留原本構圖氛圍"],
                    character_bible=session.get("character_bible", ""),
                    global_negative=cur_prefs.get("global_negative", ""),
                    round_index=int(ver.get("round_index") or 1),
                    use_expert_council=True,
                )
                if transient.cancel_event.is_set():
                    raise InterruptedError("細節修復已中止")
                new_record = self.store.update_version_critique(
                    session_id, new_ver_id, crit, promote_to_best=True
                )
                self.broker.publish(
                    session_id,
                    "critique_ready",
                    {
                        "version_id": new_ver_id,
                        "critique": crit,
                        "promoted": True,
                        "best_version_id": new_ver_id,
                        "best_score": crit.get("overall_score"),
                    },
                )
                score_note = f"（驗收評分：{crit.get('overall_score')}/100）"

            msg = self.store.append_message(
                session_id,
                "assistant",
                f"🩹 已保留原構圖並針對 R{ver.get('round_index', '?')} 執行低重繪 ADetailer 修手修臉！{score_note}",
                kind="summary",
                meta={
                    "version_id": new_ver_id,
                    "promoted": True,
                    "council": (crit.get("council") or []) if score_note else [],
                },
            )
            self.broker.publish(session_id, "chat_reply", {"message": msg})
            return new_record
        finally:
            with self._run_lock:
                if self._active_run is transient:
                    self._active_run = None

    def _emit(self, active: ActiveRun, event_type: str, **data: Any) -> None:
        if event_type == "stage_changed" and "stage" in data:
            active.mark_stage(str(data["stage"]))
        payload = {"run_id": active.run_id, **data}
        if event_type in {"stage_changed", "critique_ready", "loop_finished"}:
            payload["telemetry"] = active.telemetry_snapshot()
        self.broker.publish(active.session_id, event_type, payload)

    def _build_gen_request(
        self,
        req: RunRequest,
        *,
        pos: str,
        neg: str,
        mode: str = "txt2img",
        seed: int = -1,
        init_bytes: bytes | None = None,
        denoise: float = 0.55,
        fast_draft: bool = False,
        enable_hr: bool = False,
        auto_settings: dict[str, Any] | None = None,
    ) -> GenerationRequest:
        clean_pos, clean_neg = resolve_prompt_conflicts(pos, neg)
        eff_steps = min(int(req.steps), 16) if fast_draft else int(req.steps)
        eff_cfg = float(req.cfg_scale)
        eff_cfg_fix = bool(req.use_cfg_fix)
        eff_ad_models = list(req.adetailer_models or ["face_yolov8n.pt", "hand_yolov8n.pt"])
        couple_enabled = False
        couple_direction = "Horizontal"
        couple_global = ""
        couple_regions: list[str] = []

        if req.ai_auto_tune and isinstance(auto_settings, dict):
            if not fast_draft and auto_settings.get("steps"):
                eff_steps = max(18, min(36, int(auto_settings["steps"])))
            if auto_settings.get("cfg_scale"):
                eff_cfg = max(4.5, min(8.5, float(auto_settings["cfg_scale"])))
            if "use_cfg_fix" in auto_settings:
                eff_cfg_fix = bool(auto_settings["use_cfg_fix"])
            if auto_settings.get("adetailer_models"):
                eff_ad_models = list(auto_settings["adetailer_models"])
            couple_cfg = auto_settings.get("couple")
            if (
                mode == "txt2img"
                and isinstance(couple_cfg, dict)
                and len(couple_cfg.get("regions") or []) >= 2
            ):
                couple_enabled = True
                couple_direction = str(couple_cfg.get("direction") or "Horizontal")
                raw_global = str(couple_cfg.get("global") or clean_pos).strip()
                couple_global, _ = resolve_prompt_conflicts(raw_global, clean_neg)
                couple_regions = [
                    resolve_prompt_conflicts(str(r), clean_neg)[0]
                    for r in couple_cfg["regions"]
                    if str(r).strip()
                ]

        return GenerationRequest(
            positive_prompt=clean_pos,
            negative_prompt=clean_neg,
            width=int(req.width),
            height=int(req.height),
            steps=eff_steps,
            cfg_scale=eff_cfg,
            sampler=req.sampler,
            scheduler=req.scheduler,
            vae=req.vae,
            clip_skip=int(req.clip_skip),
            seed=int(seed),
            model=req.model,
            mode=mode,
            init_image_bytes=init_bytes,
            denoising_strength=float(denoise),
            use_adetailer=(False if fast_draft else bool(req.use_adetailer)),
            adetailer_models=eff_ad_models,
            enable_hr=enable_hr,
            hr_scale=float(req.hr_scale),
            hr_upscaler=req.hr_upscaler,
            hr_second_pass_steps=int(req.hr_steps),
            hr_denoising_strength=float(req.hr_denoise),
            use_cfg_fix=eff_cfg_fix,
            couple_enabled=couple_enabled,
            couple_direction=couple_direction,
            couple_global_prompt=couple_global,
            couple_region_prompts=couple_regions,
            loras=list(req.loras or []),
        )

    def _save_version(
        self,
        active: ActiveRun,
        req: RunRequest,
        *,
        round_idx: int,
        image_bytes: bytes,
        engine_name: str,
        model_name: str,
        seed: int,
        mode: str,
        pos: str,
        neg: str,
        parent_id: str | None = None,
        denoise: float = 1.0,
        is_best: bool = False,
        is_hq_final: bool = False,
        score: int | None = None,
        passed: bool | None = None,
        critique: dict[str, Any] | None = None,
        scene_title: str | None = None,
        prefix: str = "r",
        steps_override: int | None = None,
        cfg_override: float | None = None,
    ) -> tuple[dict[str, Any], bytes]:
        ver_id = f"ver_{uuid.uuid4().hex[:8]}"
        provenance = {
            "version_id": ver_id,
            "round_index": round_idx,
            "engine": engine_name,
            "model": model_name,
            "seed": seed,
            "positive_prompt": pos,
            "negative_prompt": neg,
            "scene_title": scene_title,
        }
        final_bytes = _embed_png_metadata(image_bytes, provenance)
        filename = self.store.save_image_bytes(active.session_id, final_bytes, prefix=f"{prefix}{round_idx}")
        with Image.open(io.BytesIO(final_bytes)) as im:
            w, h = im.size
        rec = {
            "version_id": ver_id,
            "run_id": active.run_id,
            "round_index": round_idx,
            "filename": filename,
            "image_url": f"/api/sessions/{active.session_id}/images/{filename}",
            "engine": engine_name,
            "model": model_name,
            "seed": seed,
            "steps": int(steps_override if steps_override is not None else req.steps),
            "cfg_scale": float(cfg_override if cfg_override is not None else req.cfg_scale),
            "width": w,
            "height": h,
            "mode": mode,
            "denoise": denoise,
            "positive_prompt": pos,
            "negative_prompt": neg,
            "parent_version_id": parent_id,
            "score": score,
            "passed": passed,
            "critique": critique,
            "is_best": is_best,
            "is_hq_final": is_hq_final,
            "scene_title": scene_title,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self.store.add_version(active.session_id, rec)
        self._emit(active, "version_created", version=rec)
        return rec, final_bytes

    @staticmethod
    def _adapt_prompt_for_model(pos_prompt: str, base_model: str, target_model: str) -> str:
        """Strip incompatible LoRA syntax and cross-family Pony quality tags when changing checkpoints."""
        cleaned = re.sub(r"<lora:[^>]+>", "", pos_prompt or "")
        tokens = [" ".join(t.strip().split()) for t in cleaned.split(",") if t.strip()]
        base_is_pony = "pony" in (base_model or "").lower()
        target_is_pony = "pony" in (target_model or "").lower()
        pony_tags = {
            "score_9",
            "score_8_up",
            "score_7_up",
            "score_6_up",
            "score_5_up",
            "score_4_up",
            "source_anime",
            "rating_safe",
            "rating_questionable",
            "rating_explicit",
        }
        if base_is_pony and not target_is_pony:
            tokens = [t for t in tokens if t.lower().strip("()").split(":")[0].strip() not in pony_tags]
        elif target_is_pony and not base_is_pony:
            existing_low = {t.lower().strip("()").split(":")[0].strip() for t in tokens}
            prefix = [p for p in ("score_9", "score_8_up", "score_7_up") if p not in existing_low]
            tokens = prefix + tokens
        return ", ".join(tokens)

    @staticmethod
    def _compute_refiner_dims(w: int, h: int, target_family: str) -> tuple[int, int]:
        """Keep aspect ratio and 8px alignment while clamping extreme sizes per model family."""
        max_side = 1280 if target_family == "sd15" else 1536
        cur_w = max(256, int(w or 832))
        cur_h = max(256, int(h or 1216))
        longest = max(cur_w, cur_h)
        if longest > max_side:
            scale = max_side / float(longest)
            cur_w = int(cur_w * scale)
            cur_h = int(cur_h * scale)
        aligned_w = max(256, (cur_w // 8) * 8)
        aligned_h = max(256, (cur_h // 8) * 8)
        return aligned_w, aligned_h

    def _run_phase2_refiner_batch(
        self,
        active: ActiveRun,
        req: RunRequest,
        engine: ImageEngine,
        items: list[tuple[str, dict[str, Any], bytes]],
        *,
        global_neg: str,
        promote_best: bool = True,
    ) -> tuple[list[tuple[str, dict[str, Any], bytes]], str]:
        """Switch checkpoint ONCE to req.refiner_model and batch-refine all settled panels via img2img."""
        ref_model = (req.refiner_model or "").strip()
        if not ref_model or not items:
            return items, ""
        base_model = str(items[0][1].get("model") or req.model or "")
        if models_match(ref_model, base_model):
            return items, ""
        if active.cancel_event.is_set():
            raise InterruptedError("二階段精描任務已中止")

        admitted, ram_msg, _ = check_resource_admission(self.min_free_ram_gb)
        if not admitted:
            raise RuntimeError(ram_msg)

        sid = req.session_id
        total = len(items)
        ref_denoise = max(0.15, min(0.65, float(req.refiner_denoise or 0.40)))
        target_family = infer_model_profile(ref_model)["family"]
        short_name = ref_model.split(" [")[0].strip()

        active.stage = "refining"
        self._emit(
            active,
            "stage_changed",
            stage="refining",
            round=total,
            max_rounds=total,
            label=f"✨ 第二階段批次精描（全場只切換 1 次模型 → {short_name}，共 {total} 張）…",
        )

        refined_items: list[tuple[str, dict[str, Any], bytes]] = []
        done_count = 0
        for idx, (label, base_ver, base_bytes) in enumerate(items, start=1):
            if active.cancel_event.is_set():
                raise InterruptedError("二階段精描任務已中止")
            self._emit(
                active,
                "stage_changed",
                stage="refining",
                round=idx,
                max_rounds=total,
                label=f"✨ 第二階段精描 {idx}/{total}：{short_name}（保留構圖、轉繪畫風）…",
            )
            rw, rh = self._compute_refiner_dims(
                int(base_ver.get("width") or req.width),
                int(base_ver.get("height") or req.height),
                target_family,
            )
            adapted_pos = self._adapt_prompt_for_model(
                str(base_ver.get("positive_prompt") or ""),
                str(base_ver.get("model") or base_model),
                ref_model,
            )
            neg_prompt = merge_tag_lists(
                str(base_ver.get("negative_prompt") or ""),
                DEFAULT_NEGATIVE_PROMPT,
                global_neg,
            )
            clean_pos, clean_neg = resolve_prompt_conflicts(adapted_pos, neg_prompt)
            ref_steps = max(16, min(32, int(req.steps)))
            ref_cfg = float(req.cfg_scale)
            ref_req = GenerationRequest(
                positive_prompt=clean_pos,
                negative_prompt=clean_neg,
                width=rw,
                height=rh,
                steps=ref_steps,
                cfg_scale=ref_cfg,
                sampler=req.sampler,
                scheduler=req.scheduler,
                vae="auto",
                clip_skip=0,
                seed=int(base_ver.get("seed") if base_ver.get("seed") not in (None, -1) else -1),
                model=ref_model,
                mode="img2img",
                init_image_bytes=base_bytes,
                denoising_strength=ref_denoise,
                use_adetailer=bool(req.use_adetailer),
                adetailer_models=list(req.adetailer_models or ["face_yolov8n.pt", "hand_yolov8n.pt"]),
                enable_hr=False,
                use_cfg_fix=bool(req.use_cfg_fix and ref_cfg > 7.5),
                couple_enabled=False,
                loras=[],
            )
            res = self._generate_with_progress(active, engine, ref_req)
            if active.cancel_event.is_set():
                raise InterruptedError("二階段精描任務已中止")
            r_ver, r_bytes = self._save_version(
                active,
                req,
                round_idx=int(base_ver.get("round_index") or idx),
                image_bytes=res.image_bytes,
                engine_name=res.engine,
                model_name=res.model or ref_model,
                seed=res.seed,
                mode="refiner_pass",
                pos=clean_pos,
                neg=clean_neg,
                parent_id=base_ver["version_id"],
                denoise=ref_denoise,
                is_best=promote_best,
                score=base_ver.get("score"),
                passed=base_ver.get("passed"),
                critique=base_ver.get("critique"),
                scene_title=base_ver.get("scene_title") or "🎨 二階段精描",
                prefix=f"ref{idx}",
                steps_override=ref_steps,
                cfg_override=ref_cfg,
            )
            refined_items.append((label, r_ver, r_bytes))
            done_count += 1

        if done_count > 0:
            note = f" 已切換 1 次模型至 `{short_name}` 完成 {done_count} 張二階段畫風精描（重繪 {ref_denoise:.2f}）！"
            msg = self.store.append_message(sid, "assistant", f"🎨{note}", kind="system")
            self._emit(active, "chat_reply", message=msg)
            return refined_items, note
        return refined_items, ""

    def _promote_to_hq_final(
        self,
        active: ActiveRun,
        req: RunRequest,
        engine: ImageEngine,
        best_ver: dict[str, Any],
    ) -> tuple[dict[str, Any], str]:
        try:
            active.stage = "deciding"
            self._emit(
                active,
                "stage_changed",
                stage="deciding",
                round=active.current_round,
                max_rounds=active.max_rounds,
                label=f"④ 定稿超解析高清化（{req.hr_upscaler} ×{req.hr_scale:g}）…",
            )
            src_bytes = self.store.get_image_path(active.session_id, best_ver["filename"]).read_bytes()
            up_res = engine.upscale_image(
                src_bytes,
                mode="extras",
                upscaler=req.hr_upscaler,
                scale=float(req.hr_scale),
            )
            if active.cancel_event.is_set():
                raise InterruptedError("任務已被使用者中止")
            hq_ver, _ = self._save_version(
                active,
                req,
                round_idx=best_ver["round_index"],
                image_bytes=up_res.image_bytes,
                engine_name=up_res.engine,
                model_name=up_res.model or best_ver["model"],
                seed=best_ver["seed"],
                mode="hq_final",
                pos=best_ver["positive_prompt"],
                neg=best_ver["negative_prompt"],
                parent_id=best_ver["version_id"],
                denoise=0.0,
                is_best=True,
                is_hq_final=True,
                score=best_ver.get("score"),
                passed=best_ver.get("passed"),
                critique=best_ver.get("critique"),
                prefix="hq",
            )
            return hq_ver, f" 已自動輸出高清完稿（{hq_ver['width']}×{hq_ver['height']}）！"
        except InterruptedError:
            raise
        except NotImplementedError:
            return best_ver, ""
        except Exception as exc:
            return best_ver, f"（高清放大略過：{exc}）"

    def _execute_run(self, active: ActiveRun, req: RunRequest) -> None:
        sid = req.session_id
        try:
            session = self.store.get_session(sid)
            self.store.append_message(
                sid,
                "user",
                req.message,
                kind=req.mode,
                meta={"has_reference_image": bool(req.reference_image_b64)},
            )
            self._emit(active, "run_started", mode=req.mode, engine_id=req.engine_id, max_rounds=active.max_rounds)

            if req.mode == "chat":
                active.stage = "chatting"
                self._emit(active, "stage_changed", stage="chatting", label="Gemma 美術導演思考回覆中…")
                if hasattr(self.llm, "chat_stream"):
                    chunks: list[str] = []
                    for delta in self.llm.chat_stream(
                        req.message,
                        history=session.get("messages", []),
                        character_bible=session.get("character_bible", ""),
                    ):
                        chunks.append(delta)
                        self._emit(active, "chat_delta", delta=delta)
                    reply = "".join(chunks)
                else:
                    reply = self.llm.chat(
                        req.message,
                        history=session.get("messages", []),
                        character_bible=session.get("character_bible", ""),
                    )
                if active.cancel_event.is_set():
                    raise InterruptedError("對話已被使用者中止")
                msg = self.store.append_message(sid, "assistant", reply, kind="chat")
                self._emit(active, "chat_reply", message=msg)
                self._emit(active, "loop_finished", status="completed", best_version_id=session.get("best_version_id"))
                return

            cur_prefs = self.prefs.get()
            global_neg = cur_prefs.get("global_negative", "")
            global_pos_prefix = cur_prefs.get("global_positive_prefix", "")

            base_request_text = (req.original_request or "").strip() or req.message
            ans_lines = "\n".join(
                f"- {str(a.get('question') or '確認項').strip()}：{str(a.get('answer') or '').strip()}"
                for a in (req.clarify_answers or [])
                if isinstance(a, dict) and str(a.get("answer") or "").strip()
            )
            effective_message = (
                f"{base_request_text}\n\n【創作者確認細節】\n{ans_lines}"
                if ans_lines
                else base_request_text
            )
            effective_req = replace(req, message=effective_message) if effective_message != req.message else req

            if (
                req.mode != "chat"
                and req.clarify_before_draw
                and not req.skip_clarify
                and not req.base_version_id
                and hasattr(self.llm, "clarify_before_draw")
            ):
                active.stage = "planning"
                self._emit(
                    active,
                    "stage_changed",
                    stage="planning",
                    label=f"❓ 導演正在檢查需求是否有疑問（第 {req.clarify_round + 1} 輪確認）…",
                )

                def _on_clarify_tokens(tok_n: int) -> None:
                    self._emit(
                        active,
                        "stage_changed",
                        stage="planning",
                        label=f"❓ 導演準備畫前選擇題中（已輸出 {tok_n} tokens）…",
                    )

                clar = self.llm.clarify_before_draw(
                    effective_message,
                    mode=req.mode,
                    scene_count=req.scene_count,
                    history=session.get("messages", []),
                    character_bible=session.get("character_bible", ""),
                    global_negative=global_neg,
                    clarify_round=req.clarify_round,
                    clarify_answers=req.clarify_answers,
                    on_progress=_on_clarify_tokens,
                )
                if active.cancel_event.is_set():
                    raise InterruptedError("畫前釐清已中止")
                if not clar.get("ready") and clar.get("questions"):
                    clar_msg = self.store.append_message(
                        sid,
                        "assistant",
                        clar.get("reply") or "開畫前有幾個細節想先跟你確認一下～",
                        kind="clarify_questions",
                        meta={
                            "questions": clar["questions"],
                            "clarify_round": req.clarify_round + 1,
                            "original_request": base_request_text,
                            "clarify_answers": list(req.clarify_answers or []),
                            "mode": req.mode,
                            "scene_count": req.scene_count,
                        },
                    )
                    self._emit(active, "chat_reply", message=clar_msg)
                    self._emit(
                        active,
                        "loop_finished",
                        status="awaiting_clarify",
                        best_version_id=session.get("best_version_id"),
                    )
                    return

            trending_tags: list[str] = []
            if cur_prefs.get("enable_web_tag_lookup", True):
                trending_tags = lookup_trending_hints(effective_message, limit=10)

            engine = self.engines[req.engine_id]
            if req.mode == "storyboard":
                self._run_storyboard(active, effective_req, session, engine, global_pos_prefix, global_neg, trending_tags)
                return

            active.stage = "planning"
            use_council = bool(req.use_expert_council) and hasattr(self.llm, "plan_with_expert_council")
            plan_label = "🏛 無審核 AI 專家會議討論中…" if use_council else "① Gemma 美術導演拆解需求與驗收條件…"
            self._emit(active, "stage_changed", stage="planning", label=plan_label)

            def _on_plan_tokens(tok_n: int) -> None:
                active.record_tokens(tok_n)
                prefix = "🏛 專家會議熱議中" if use_council else "① 導演思考中"
                self._emit(active, "stage_changed", stage="planning", label=f"{prefix}（已輸出 {tok_n} tokens）…")

            base_ver = None
            if req.base_version_id:
                base_ver = next((v for v in session.get("versions", []) if v.get("version_id") == req.base_version_id), None)
            elif session.get("best_version_id"):
                cand_best = self.store.get_best_version(sid)
                if cand_best and cand_best.get("mode") not in {"storyboard_sheet", "contact_sheet"}:
                    base_ver = cand_best

            force_gen = (req.mode in {"single", "tournament"}) or bool(req.base_version_id)
            if use_council:
                plan = self.llm.plan_with_expert_council(
                    effective_message,
                    history=session.get("messages", []),
                    character_bible=session.get("character_bible", ""),
                    global_negative=global_neg,
                    global_positive_prefix=global_pos_prefix,
                    trending_tags=trending_tags,
                    current_best_version=base_ver,
                    on_progress=_on_plan_tokens,
                )
            else:
                plan = self.llm.plan_generation(
                    effective_message,
                    history=session.get("messages", []),
                    character_bible=session.get("character_bible", ""),
                    global_negative=global_neg,
                    global_positive_prefix=global_pos_prefix,
                    trending_tags=trending_tags,
                    current_best_version=base_ver,
                    user_reference_image_b64=req.reference_image_b64,
                    force_generate=force_gen,
                    on_progress=_on_plan_tokens,
                )

            if active.cancel_event.is_set():
                raise InterruptedError("任務已被使用者中止")

            if plan["action"] == "chat":
                msg = self.store.append_message(sid, "assistant", plan["reply"], kind="chat")
                self._emit(active, "chat_reply", message=msg)
                self._emit(active, "loop_finished", status="completed", best_version_id=session.get("best_version_id"))
                return

            effective_pos = merge_tag_lists(global_pos_prefix, plan["positive_prompt"])
            effective_neg = merge_tag_lists(
                plan["negative_prompt"] or DEFAULT_NEGATIVE_PROMPT,
                DEFAULT_NEGATIVE_PROMPT,
                global_neg,
            )

            plan_msg = self.store.append_message(
                sid,
                "assistant",
                plan["reply"],
                kind="director_plan",
                meta={
                    "intent_summary": plan["intent_summary"],
                    "positive_prompt": effective_pos,
                    "negative_prompt": effective_neg,
                    "checklist": plan["checklist"],
                    "trending_tags": trending_tags,
                    "council": plan.get("council") or [],
                    "mode": plan["mode"],
                },
            )
            self._emit(active, "plan_ready", message=plan_msg, plan=plan)

            if not engine.check_health().online:
                raise RuntimeError(f"{engine.display_name} 目前離線，請先啟動繪圖引擎後再試！")

            if req.mode == "tournament":
                self._run_tournament(
                    active,
                    effective_req,
                    session,
                    engine,
                    effective_pos,
                    effective_neg,
                    global_pos_prefix=global_pos_prefix,
                    global_neg=global_neg,
                    checklist=plan["checklist"],
                )
                return

            llm_status = self.llm.status()
            vision_available = bool(llm_status.get("vision_enabled")) and req.mode in {"auto_loop", "single"}

            cur_pos = effective_pos
            cur_neg = effective_neg
            cur_mode = "img2img" if (req.base_version_id or plan["mode"] == "img2img") and base_ver is not None else "txt2img"
            cur_denoise = float(req.denoise if req.base_version_id else plan.get("denoise", 0.55))
            cur_seed = int(req.seed)
            parent_ver = base_ver if cur_mode == "img2img" else None

            best_ver: dict[str, Any] | None = None
            best_score: int = -1
            no_improve_streak = 0
            final_summary = ""
            aborted_early = False

            for round_idx in range(1, active.max_rounds + 1):
                if active.cancel_event.is_set():
                    raise InterruptedError("任務已被使用者中止")

                admitted, ram_msg, _ = check_resource_admission(self.min_free_ram_gb)
                if not admitted:
                    aborted_early = True
                    err_msg = self.store.append_message(sid, "assistant", f"⚠ {ram_msg}", kind="system")
                    self._emit(active, "chat_reply", message=err_msg)
                    break

                active.current_round = round_idx
                active.stage = "generating"
                self._emit(
                    active,
                    "stage_changed",
                    stage="generating",
                    round=round_idx,
                    max_rounds=active.max_rounds,
                    label=f"② 第 {round_idx}/{active.max_rounds} 輪：{engine.display_name} 快速算圖中…",
                )

                init_bytes: bytes | None = None
                if cur_mode == "img2img" and parent_ver is not None:
                    init_bytes = self.store.get_image_path(sid, parent_ver["filename"]).read_bytes()

                # Taguchi speed optimization: fast draft during exploration rounds when vision loop is active
                is_fast_draft = (
                    engine.engine_id == "sd_webui"
                    and vision_available
                    and req.mode == "auto_loop"
                    and req.hires_mode == "final_only"
                    and active.max_rounds > 1
                )
                defer_hr_to_refiner = bool(req.refiner_model.strip())
                use_hr_this_round = (
                    not defer_hr_to_refiner
                    and cur_mode == "txt2img"
                    and (
                        req.hires_mode == "always"
                        or (req.hires_mode == "final_only" and not vision_available)
                    )
                )

                gen_req = self._build_gen_request(
                    req,
                    pos=cur_pos,
                    neg=cur_neg,
                    mode=cur_mode,
                    seed=cur_seed,
                    init_bytes=init_bytes,
                    denoise=cur_denoise,
                    fast_draft=is_fast_draft,
                    enable_hr=use_hr_this_round,
                    auto_settings=plan.get("auto_settings"),
                )
                gen_result = self._generate_with_progress(active, engine, gen_req)

                version_record, final_bytes = self._save_version(
                    active,
                    req,
                    round_idx=round_idx,
                    image_bytes=gen_result.image_bytes,
                    engine_name=gen_result.engine,
                    model_name=gen_result.model,
                    seed=gen_result.seed,
                    mode=cur_mode,
                    pos=cur_pos,
                    neg=cur_neg,
                    parent_id=parent_ver["version_id"] if parent_ver else None,
                    denoise=cur_denoise if cur_mode == "img2img" else 1.0,
                    is_best=(best_ver is None and not vision_available),
                    steps_override=gen_req.steps,
                    cfg_override=gen_req.cfg_scale,
                )

                if not vision_available:
                    best_ver = version_record
                    final_summary = (
                        f"已完成繪製！（第 {round_idx} 輪，Seed `{gen_result.seed}`）。"
                        + ("目前 Gemma Vision 未啟用，由你直接檢視圖片並告訴我哪裡要修～" if req.mode == "auto_loop" else "")
                    )
                    break

                active.stage = "critiquing"
                crit_label = (
                    f"③ 第 {round_idx}/{active.max_rounds} 輪：動態專家團看圖驗收開會中…"
                    if req.use_expert_council
                    else f"③ 第 {round_idx}/{active.max_rounds} 輪：Gemma Vision 視覺驗收評分中…"
                )
                self._emit(
                    active,
                    "stage_changed",
                    stage="critiquing",
                    round=round_idx,
                    max_rounds=active.max_rounds,
                    label=crit_label,
                )
                def _on_critique_tokens(tok_n: int) -> None:
                    active.record_tokens(tok_n)
                    self._emit(
                        active,
                        "stage_changed",
                        stage="critiquing",
                        round=round_idx,
                        max_rounds=active.max_rounds,
                        label=f"③ 第 {round_idx}/{active.max_rounds} 輪看圖評分中（已輸出 {tok_n} tokens）…",
                    )

                critique = self.llm.critique_image(
                    final_bytes,
                    user_request=effective_message,
                    positive_prompt=cur_pos,
                    negative_prompt=cur_neg,
                    checklist=plan["checklist"],
                    character_bible=session.get("character_bible", ""),
                    global_negative=global_neg,
                    round_index=round_idx,
                    target_score=req.target_score,
                    use_expert_council=bool(req.use_expert_council),
                    on_progress=_on_critique_tokens,
                )

                score = int(critique.get("overall_score", 0))
                promoted = best_ver is None or score > best_score
                if promoted:
                    best_score = score
                    best_ver = self.store.update_version_critique(sid, version_record["version_id"], critique, promote_to_best=True)
                    no_improve_streak = 0
                    decision_note = f"刷新最佳紀錄（{score}/100）★"
                else:
                    self.store.update_version_critique(sid, version_record["version_id"], critique, promote_to_best=False)
                    no_improve_streak += 1
                    active.backtracks += 1
                    decision_note = f"分數 {score} 未超越最佳版（第 {best_ver['round_index']} 輪 {best_score}/100），觸發版本保護回溯"

                self._emit(
                    active,
                    "critique_ready",
                    version_id=version_record["version_id"],
                    critique=critique,
                    promoted=promoted,
                    best_version_id=best_ver["version_id"],
                    best_score=best_score,
                    decision_note=decision_note,
                )

                round_msg = self.store.append_message(
                    sid,
                    "assistant",
                    f"【第 {round_idx} 輪驗收：{score}/100｜{decision_note}】\n{critique.get('summary_zh', '')}",
                    kind="critique",
                    meta={
                        "version_id": version_record["version_id"],
                        "score": score,
                        "passed": critique.get("passed"),
                        "promoted": promoted,
                        "council": critique.get("council") or [],
                    },
                )
                self._emit(active, "chat_reply", message=round_msg)

                if critique.get("passed") and score >= req.target_score:
                    final_summary = f"✨ 第 {round_idx} 輪通過驗收（{score}/100）！已自動交付最佳版本。"
                    break
                if no_improve_streak >= 2:
                    final_summary = (
                        f"🛡 連續 {no_improve_streak} 輪未超越歷史最佳，已自動停止並回溯保留第 "
                        f"{best_ver['round_index']} 輪（{best_score}/100）。"
                    )
                    break
                if round_idx >= active.max_rounds:
                    if req.mode == "single":
                        final_summary = (
                            f"⚡ 單次出圖完成並已完成視覺驗收（{score}/100）。"
                            "如需多輪自動重畫修圖，可切換至「✦ 自動驗收」模式！"
                        )
                    else:
                        final_summary = (
                            f"🏁 已達迭代上限（{active.max_rounds} 輪），保留歷史最佳第 "
                            f"{best_ver['round_index']} 輪（{best_score}/100）。"
                        )
                    break

                active.stage = "deciding"
                anchor = best_ver
                cur_pos = merge_tag_lists(
                    global_pos_prefix,
                    str(critique.get("revised_positive_prompt") or anchor["positive_prompt"]),
                )
                cur_neg = merge_tag_lists(
                    str(critique.get("revised_negative_prompt") or anchor["negative_prompt"]),
                    DEFAULT_NEGATIVE_PROMPT,
                    global_neg,
                )
                strategy = critique.get("fix_strategy") or "refine_prompt"
                if strategy == "img2img_fix":
                    cur_mode = "img2img"
                    parent_ver = anchor
                    cur_denoise = float(critique.get("recommended_denoise") or 0.45)
                    cur_seed = -1
                else:
                    cur_mode = "txt2img"
                    parent_ver = None
                    cur_seed = -1

            if active.cancel_event.is_set():
                raise InterruptedError("任務已被使用者中止")

            if (
                not aborted_early
                and best_ver is not None
                and req.refiner_model.strip()
            ):
                base_bytes = self.store.get_image_path(sid, best_ver["filename"]).read_bytes()
                refined_list, ref_note = self._run_phase2_refiner_batch(
                    active,
                    req,
                    engine,
                    [("定稿", best_ver, base_bytes)],
                    global_neg=global_neg,
                    promote_best=True,
                )
                if refined_list:
                    best_ver = refined_list[0][1]
                    final_summary += ref_note

            if active.cancel_event.is_set():
                raise InterruptedError("任務已被使用者中止")

            should_hq = (
                not aborted_early
                and best_ver is not None
                and (
                    (req.refiner_model.strip() and req.hires_mode != "off")
                    or (vision_available and req.hires_mode == "final_only")
                )
            )
            if should_hq:
                best_ver, hq_note = self._promote_to_hq_final(active, req, engine, best_ver)
                final_summary += hq_note

            if final_summary:
                end_msg = self.store.append_message(sid, "assistant", final_summary, kind="summary")
                self._emit(active, "chat_reply", message=end_msg)

            self._emit(
                active,
                "loop_finished",
                status="completed",
                best_version_id=best_ver["version_id"] if best_ver else session.get("best_version_id"),
                best_score=best_score if best_score >= 0 else None,
            )

        except InterruptedError as exc:
            msg = self.store.append_message(sid, "assistant", f"⏹ {exc}", kind="system")
            self._emit(active, "chat_reply", message=msg)
            self._emit(active, "loop_finished", status="cancelled")
        except Exception as exc:
            err_msg = self.store.append_message(sid, "assistant", f"⚠ 執行中斷：{exc}", kind="error")
            self._emit(active, "chat_reply", message=err_msg)
            self._emit(active, "loop_finished", status="error", error=str(exc))
        finally:
            with self._run_lock:
                if self._active_run is active:
                    self._active_run = None

    def _critique_progress_cb(
        self,
        active: ActiveRun,
        *,
        round_idx: int,
        max_rounds: int,
        prefix: str,
    ):
        def _cb(tok_n: int) -> None:
            active.record_tokens(tok_n)
            self._emit(
                active,
                "stage_changed",
                stage="critiquing",
                round=round_idx,
                max_rounds=max_rounds,
                label=f"{prefix}（已輸出 {tok_n} tokens）…",
            )

        return _cb

    def _run_tournament(
        self,
        active: ActiveRun,
        req: RunRequest,
        session: dict[str, Any],
        engine: ImageEngine,
        pos: str,
        neg: str,
        *,
        global_pos_prefix: str = "",
        global_neg: str = "",
        checklist: list[str] | None = None,
    ) -> None:
        sid = req.session_id
        labels = ["A", "B", "C", "D"]
        candidates: list[tuple[str, dict[str, Any], bytes]] = []

        for idx, lbl in enumerate(labels, start=1):
            if active.cancel_event.is_set():
                raise InterruptedError("選秀任務已中止")
            admitted, ram_msg, _ = check_resource_admission(self.min_free_ram_gb)
            if not admitted:
                raise RuntimeError(ram_msg)

            active.current_round = idx
            active.stage = "generating"
            self._emit(
                active,
                "stage_changed",
                stage="generating",
                round=idx,
                max_rounds=4,
                label=f"② 選秀快畫候選 {lbl}（第 {idx}/4 張）…",
            )
            gen_req = self._build_gen_request(req, pos=pos, neg=neg, seed=-1, fast_draft=True)
            res = self._generate_with_progress(active, engine, gen_req)
            ver, raw_bytes = self._save_version(
                active,
                req,
                round_idx=idx,
                image_bytes=res.image_bytes,
                engine_name=res.engine,
                model_name=res.model,
                seed=res.seed,
                mode="tournament_candidate",
                pos=pos,
                neg=neg,
                is_best=(idx == 1),
                scene_title=f"候選 {lbl}",
                prefix=f"cand_{lbl}",
            )
            candidates.append((lbl, ver, raw_bytes))

        # Compose 2x2 contact sheet
        sheet_bytes = build_contact_sheet_bytes(
            [(f"候選 {lbl}", img_b) for lbl, _v, img_b in candidates],
            header_title="2×2 選秀大會 CONTACT SHEET",
        )
        sheet_ver, _ = self._save_version(
            active,
            req,
            round_idx=5,
            image_bytes=sheet_bytes,
            engine_name=req.engine_id,
            model_name=candidates[0][1]["model"],
            seed=-1,
            mode="contact_sheet",
            pos=pos,
            neg=neg,
            scene_title="2×2 選秀總表",
            prefix="sheet",
        )

        vision_on = bool(self.llm.status().get("vision_enabled"))
        winner_lbl = "A"
        winner_ver = candidates[0][1]
        winner_bytes = candidates[0][2]
        reason = "未啟用視覺評審，暫以候選 A 為代表，你可以點擊底片條任意挑最香的那張！"
        best_score = -1

        if vision_on:
            active.stage = "critiquing"
            self._emit(
                active,
                "stage_changed",
                stage="critiquing",
                round=4,
                max_rounds=4,
                label="③ Gemma Vision 單次評選 A/B/C/D 選秀冠軍中…",
            )
            pick = self.llm.pick_best_from_grid(sheet_bytes, user_request=req.message, labels=labels)
            winner_lbl = pick["winner"]
            reason = pick["reason_zh"]
            for lbl, ver, raw_b in candidates:
                sc = pick["scores"].get(lbl)
                if sc is not None:
                    self.store.update_version_critique(
                        sid,
                        ver["version_id"],
                        {"overall_score": int(sc), "passed": False, "summary_zh": f"選秀候選 {lbl}"},
                        promote_to_best=(lbl == winner_lbl),
                    )
                    ver["score"] = int(sc)
                if lbl == winner_lbl:
                    winner_ver = ver
                    winner_bytes = raw_b
            self.store.select_best_version(sid, winner_ver["version_id"])
            self._emit(active, "best_changed", version_id=winner_ver["version_id"])

            # Detailed automatic visual critique on the tournament winner
            char_bible = session.get("character_bible", "")
            crit_checklist = list(checklist or [])
            self._emit(
                active,
                "stage_changed",
                stage="critiquing",
                round=4,
                max_rounds=4,
                label=(
                    f"③ 動態專家團看圖驗收選秀冠軍 {winner_lbl}…"
                    if req.use_expert_council
                    else f"③ Gemma Vision 深度驗收選秀冠軍 {winner_lbl}…"
                ),
            )
            last_crit = self.llm.critique_image(
                winner_bytes,
                user_request=req.message,
                positive_prompt=winner_ver["positive_prompt"],
                negative_prompt=winner_ver["negative_prompt"],
                checklist=crit_checklist,
                character_bible=char_bible,
                global_negative=global_neg,
                round_index=1,
                target_score=req.target_score,
                use_expert_council=bool(req.use_expert_council),
                on_progress=self._critique_progress_cb(
                    active, round_idx=4, max_rounds=4, prefix=f"③ 冠軍 {winner_lbl} 驗收中"
                ),
            )
            best_score = int(last_crit.get("overall_score", 0))
            winner_ver = self.store.update_version_critique(
                sid, winner_ver["version_id"], last_crit, promote_to_best=True
            )
            self._emit(
                active,
                "critique_ready",
                version_id=winner_ver["version_id"],
                critique=last_crit,
                promoted=True,
                best_version_id=winner_ver["version_id"],
                best_score=best_score,
                decision_note=f"選秀冠軍 {winner_lbl} 驗收 {best_score}/100",
            )
            win_msg = self.store.append_message(
                sid,
                "assistant",
                f"【選秀冠軍 {winner_lbl} 驗收：{best_score}/100】\n{last_crit.get('summary_zh', '')}",
                kind="critique",
                meta={
                    "version_id": winner_ver["version_id"],
                    "score": best_score,
                    "passed": last_crit.get("passed"),
                    "promoted": True,
                    "council": last_crit.get("council") or [],
                },
            )
            self._emit(active, "chat_reply", message=win_msg)

            # Polish loop if champion hasn't met target score yet
            max_polish = max(0, min(MAX_ITERATIONS_CAP, int(req.max_iterations)) - 1)
            no_improve_streak = 0
            if not (last_crit.get("passed") and best_score >= req.target_score):
                for polish_idx in range(1, max_polish + 1):
                    if active.cancel_event.is_set():
                        raise InterruptedError("選秀精修任務已中止")
                    admitted, ram_msg, _ = check_resource_admission(self.min_free_ram_gb)
                    if not admitted:
                        raise RuntimeError(ram_msg)

                    cur_pos = merge_tag_lists(
                        global_pos_prefix,
                        str(last_crit.get("revised_positive_prompt") or winner_ver["positive_prompt"]),
                    )
                    cur_neg = merge_tag_lists(
                        str(last_crit.get("revised_negative_prompt") or winner_ver["negative_prompt"]),
                        DEFAULT_NEGATIVE_PROMPT,
                        global_neg,
                    )
                    strategy = last_crit.get("fix_strategy") or "refine_prompt"
                    use_img2img = strategy == "img2img_fix"
                    cur_mode = "img2img" if use_img2img else "txt2img"
                    cur_denoise = float(last_crit.get("recommended_denoise") or 0.45)

                    active.stage = "generating"
                    self._emit(
                        active,
                        "stage_changed",
                        stage="generating",
                        round=4,
                        max_rounds=4,
                        label=f"② 冠軍 {winner_lbl} 精修重繪第 {polish_idx}/{max_polish} 輪…",
                    )
                    gen_req = self._build_gen_request(
                        req,
                        pos=cur_pos,
                        neg=cur_neg,
                        mode=cur_mode,
                        seed=-1,
                        init_bytes=winner_bytes if use_img2img else None,
                        denoise=cur_denoise,
                        fast_draft=False,
                    )
                    p_res = self._generate_with_progress(active, engine, gen_req)
                    p_ver, p_bytes = self._save_version(
                        active,
                        req,
                        round_idx=5 + polish_idx,
                        image_bytes=p_res.image_bytes,
                        engine_name=p_res.engine,
                        model_name=p_res.model,
                        seed=p_res.seed,
                        mode="tournament_polish",
                        pos=cur_pos,
                        neg=cur_neg,
                        parent_id=winner_ver["version_id"] if use_img2img else None,
                        denoise=cur_denoise if use_img2img else 1.0,
                        is_best=False,
                        scene_title=f"冠軍精修 R{polish_idx}",
                        prefix=f"polish{polish_idx}",
                        steps_override=gen_req.steps,
                        cfg_override=gen_req.cfg_scale,
                    )

                    active.stage = "critiquing"
                    self._emit(
                        active,
                        "stage_changed",
                        stage="critiquing",
                        round=4,
                        max_rounds=4,
                        label=(
                            f"③ 動態專家團驗收冠軍精修 R{polish_idx}…"
                            if req.use_expert_council
                            else f"③ 冠軍精修 R{polish_idx} 視覺驗收中…"
                        ),
                    )
                    crit = self.llm.critique_image(
                        p_bytes,
                        user_request=req.message,
                        positive_prompt=cur_pos,
                        negative_prompt=cur_neg,
                        checklist=crit_checklist,
                        character_bible=char_bible,
                        global_negative=global_neg,
                        round_index=polish_idx + 1,
                        target_score=req.target_score,
                        use_expert_council=bool(req.use_expert_council),
                        on_progress=self._critique_progress_cb(
                            active, round_idx=4, max_rounds=4, prefix=f"③ 冠軍精修 R{polish_idx} 驗收中"
                        ),
                    )
                    score = int(crit.get("overall_score", 0))
                    promoted = score > best_score
                    if promoted:
                        best_score = score
                        winner_bytes = p_bytes
                        winner_ver = self.store.update_version_critique(
                            sid, p_ver["version_id"], crit, promote_to_best=True
                        )
                        no_improve_streak = 0
                        note = f"刷新冠軍紀錄（{score}/100）★"
                        self._emit(active, "best_changed", version_id=winner_ver["version_id"])
                    else:
                        self.store.update_version_critique(
                            sid, p_ver["version_id"], crit, promote_to_best=False
                        )
                        no_improve_streak += 1
                        active.backtracks += 1
                        note = f"分數 {score} 未超越冠軍（{best_score}/100），保護回溯"

                    self._emit(
                        active,
                        "critique_ready",
                        version_id=p_ver["version_id"],
                        critique=crit,
                        promoted=promoted,
                        best_version_id=winner_ver["version_id"],
                        best_score=best_score,
                        decision_note=note,
                    )
                    p_msg = self.store.append_message(
                        sid,
                        "assistant",
                        f"【冠軍精修 R{polish_idx}：{score}/100｜{note}】\n{crit.get('summary_zh', '')}",
                        kind="critique",
                        meta={
                            "version_id": p_ver["version_id"],
                            "score": score,
                            "passed": crit.get("passed"),
                            "promoted": promoted,
                            "council": crit.get("council") or [],
                        },
                    )
                    self._emit(active, "chat_reply", message=p_msg)

                    last_crit = crit
                    if crit.get("passed") and score >= req.target_score:
                        break
                    if no_improve_streak >= 2:
                        break

        if active.cancel_event.is_set():
            raise InterruptedError("選秀任務已中止")

        ref_note = ""
        if req.refiner_model.strip():
            refined_list, ref_note = self._run_phase2_refiner_batch(
                active,
                req,
                engine,
                [(winner_lbl, winner_ver, winner_bytes)],
                global_neg=global_neg,
                promote_best=True,
            )
            if refined_list:
                winner_ver = refined_list[0][1]
                winner_bytes = refined_list[0][2]

        if active.cancel_event.is_set():
            raise InterruptedError("選秀任務已中止")

        summary = (
            f"🏆 2×2 選秀結果：選出 **候選 {winner_lbl}**（自動驗收 {best_score}/100）！\n{reason}"
            if vision_on and best_score >= 0
            else f"🏆 2×2 選秀結果：選出 **候選 {winner_lbl}**！\n{reason}"
        )
        if ref_note:
            summary += ref_note
        if req.hires_mode != "off":
            winner_ver, hq_note = self._promote_to_hq_final(active, req, engine, winner_ver)
            summary += hq_note

        end_msg = self.store.append_message(
            sid,
            "assistant",
            summary,
            kind="summary",
            meta={"version_id": winner_ver["version_id"], "promoted": True, "sheet_version_id": sheet_ver["version_id"]},
        )
        self._emit(active, "chat_reply", message=end_msg)
        self._emit(active, "loop_finished", status="completed", best_version_id=winner_ver["version_id"])

    def _run_storyboard(
        self,
        active: ActiveRun,
        req: RunRequest,
        session: dict[str, Any],
        engine: ImageEngine,
        global_pos_prefix: str,
        global_neg: str,
        trending_tags: list[str],
    ) -> None:
        sid = req.session_id
        active.stage = "planning"
        use_council = bool(req.use_expert_council)
        plan_label = (
            f"🏛 專家會議正為連環故事企劃 {req.scene_count} 幕分鏡…"
            if use_council
            else f"① Gemma 故事導演拆解 {req.scene_count} 幕連環分鏡…"
        )
        self._emit(active, "stage_changed", stage="planning", label=plan_label)

        def _on_sb_tokens(tok_n: int) -> None:
            active.record_tokens(tok_n)
            prefix = "🏛 連環故事專家會議討論中" if use_council else "① 故事分鏡編劇中"
            self._emit(active, "stage_changed", stage="planning", label=f"{prefix}（已輸出 {tok_n} tokens）…")

        sb = self.llm.plan_storyboard(
            req.message,
            scene_count=req.scene_count,
            character_bible=session.get("character_bible", ""),
            global_negative=global_neg,
            global_positive_prefix=global_pos_prefix,
            trending_tags=trending_tags,
            use_expert_council=use_council,
            on_progress=_on_sb_tokens,
        )
        if active.cancel_event.is_set():
            raise InterruptedError("連環分鏡任務已中止")
        latest_session = self.store.get_session(sid)
        existing_bible = (latest_session.get("character_bible") or "").strip()
        effective_bible = existing_bible or str(sb.get("character_anchor") or "").strip()
        if effective_bible and not existing_bible:
            self.store.update_character_bible(sid, effective_bible)
            self._emit(active, "character_updated", character_bible=effective_bible)

        plan_msg = self.store.append_message(
            sid,
            "assistant",
            f"📖 《{sb['story_title']}》\n{sb['reply']}",
            kind="director_plan",
            meta={
                "positive_prompt": sb["scenes"][0]["positive_prompt"],
                "checklist": [f"第{s['scene_no']}幕：{s['title']}" for s in sb["scenes"]],
                "trending_tags": trending_tags,
                "council": sb.get("council") or [],
                "character_anchor": effective_bible,
            },
        )
        self._emit(active, "chat_reply", message=plan_msg)

        if not engine.check_health().online:
            raise RuntimeError(f"{engine.display_name} 目前離線，請先啟動繪圖引擎後再試！")

        vision_on = bool(self.llm.status().get("vision_enabled"))
        max_per_scene = max(1, min(MAX_ITERATIONS_CAP, int(req.max_iterations))) if vision_on else 1
        char_bible = effective_bible

        panels: list[tuple[str, dict[str, Any], bytes]] = []
        total = len(sb["scenes"])
        for sc in sb["scenes"]:
            idx = sc["scene_no"]
            active.current_round = idx
            cur_pos = merge_tag_lists(global_pos_prefix, char_bible, sc["positive_prompt"])
            cur_neg = merge_tag_lists(sc["negative_prompt"], DEFAULT_NEGATIVE_PROMPT, global_neg)
            cur_mode = "txt2img"
            cur_denoise = 0.45
            parent_ver: dict[str, Any] | None = None
            scene_best_ver: dict[str, Any] | None = None
            scene_best_bytes = b""
            scene_best_score = -1
            no_improve_streak = 0

            scene_checklist = [
                f"第{idx}幕：{sc['title']}",
                sc.get("caption_zh") or sc["title"],
                "角色外貌一致且手部臉部無崩壞",
            ]
            scene_req_text = f"{req.message}（第 {idx} 幕【{sc['title']}】：{sc.get('caption_zh', '')}）"

            for attempt in range(1, max_per_scene + 1):
                if active.cancel_event.is_set():
                    raise InterruptedError("連環分鏡任務已中止")
                admitted, ram_msg, _ = check_resource_admission(self.min_free_ram_gb)
                if not admitted:
                    raise RuntimeError(ram_msg)

                active.stage = "generating"
                attempt_suffix = f"（第 {attempt}/{max_per_scene} 輪）" if vision_on and max_per_scene > 1 else ""
                self._emit(
                    active,
                    "stage_changed",
                    stage="generating",
                    round=idx,
                    max_rounds=total,
                    label=f"② 繪製分鏡 {idx}/{total}：{sc['title']}{attempt_suffix}…",
                )
                use_hr = (
                    (not bool(req.refiner_model.strip()))
                    and cur_mode == "txt2img"
                    and req.hires_mode == "always"
                )
                gen_req = self._build_gen_request(
                    req,
                    pos=cur_pos,
                    neg=cur_neg,
                    mode=cur_mode,
                    seed=-1,
                    init_bytes=scene_best_bytes if (cur_mode == "img2img" and parent_ver is not None) else None,
                    denoise=cur_denoise,
                    fast_draft=False,
                    enable_hr=use_hr,
                    auto_settings=sc.get("auto_settings"),
                )
                res = self._generate_with_progress(active, engine, gen_req)

                ver, raw_bytes = self._save_version(
                    active,
                    req,
                    round_idx=idx,
                    image_bytes=res.image_bytes,
                    engine_name=res.engine,
                    model_name=res.model,
                    seed=res.seed,
                    mode="storyboard_panel",
                    pos=cur_pos,
                    neg=cur_neg,
                    parent_id=parent_ver["version_id"] if parent_ver else None,
                    denoise=cur_denoise if cur_mode == "img2img" else 1.0,
                    is_best=(idx == 1 and attempt == 1 and not vision_on),
                    scene_title=f"{idx}. {sc['title']}" if attempt == 1 else f"{idx}. {sc['title']} (試{attempt})",
                    prefix=f"scene{idx}_a{attempt}",
                    steps_override=gen_req.steps,
                    cfg_override=gen_req.cfg_scale,
                )

                if not vision_on:
                    scene_best_ver = ver
                    scene_best_bytes = raw_bytes
                    break

                active.stage = "critiquing"
                self._emit(
                    active,
                    "stage_changed",
                    stage="critiquing",
                    round=idx,
                    max_rounds=total,
                    label=(
                        f"③ 分鏡 {idx}/{total} 第 {attempt} 輪：動態專家團驗收開會中…"
                        if req.use_expert_council
                        else f"③ 分鏡 {idx}/{total} 第 {attempt} 輪：Gemma Vision 自動驗收中…"
                    ),
                )
                critique = self.llm.critique_image(
                    raw_bytes,
                    user_request=scene_req_text,
                    positive_prompt=cur_pos,
                    negative_prompt=cur_neg,
                    checklist=scene_checklist,
                    character_bible=char_bible,
                    global_negative=global_neg,
                    round_index=attempt,
                    target_score=req.target_score,
                    use_expert_council=bool(req.use_expert_council),
                    on_progress=self._critique_progress_cb(
                        active, round_idx=idx, max_rounds=total, prefix=f"③ 分鏡 {idx}/{total} 驗收中"
                    ),
                )
                score = int(critique.get("overall_score", 0))
                promoted = scene_best_ver is None or score > scene_best_score
                if promoted:
                    scene_best_score = score
                    scene_best_bytes = raw_bytes
                    scene_best_ver = self.store.update_version_critique(
                        sid, ver["version_id"], critique, promote_to_best=False
                    )
                    no_improve_streak = 0
                    note = f"刷新本幕最佳（{score}/100）★"
                else:
                    self.store.update_version_critique(
                        sid, ver["version_id"], critique, promote_to_best=False
                    )
                    no_improve_streak += 1
                    active.backtracks += 1
                    note = f"分數 {score} 未超越本幕最佳（{scene_best_score}/100），回溯保留較佳版"

                assert scene_best_ver is not None
                self._emit(
                    active,
                    "critique_ready",
                    version_id=ver["version_id"],
                    critique=critique,
                    promoted=promoted,
                    best_version_id=scene_best_ver["version_id"],
                    best_score=scene_best_score,
                    decision_note=note,
                )
                sc_crit_msg = self.store.append_message(
                    sid,
                    "assistant",
                    f"【第 {idx} 幕・試畫 {attempt} 驗收：{score}/100｜{note}】\n{critique.get('summary_zh', '')}",
                    kind="critique",
                    meta={
                        "version_id": ver["version_id"],
                        "score": score,
                        "passed": critique.get("passed"),
                        "promoted": promoted,
                        "council": critique.get("council") or [],
                    },
                )
                self._emit(active, "chat_reply", message=sc_crit_msg)

                if critique.get("passed") and score >= req.target_score:
                    break
                if no_improve_streak >= 2 or attempt >= max_per_scene:
                    break

                active.stage = "deciding"
                cur_pos = merge_tag_lists(
                    global_pos_prefix,
                    char_bible,
                    str(critique.get("revised_positive_prompt") or scene_best_ver["positive_prompt"]),
                )
                cur_neg = merge_tag_lists(
                    str(critique.get("revised_negative_prompt") or scene_best_ver["negative_prompt"]),
                    DEFAULT_NEGATIVE_PROMPT,
                    global_neg,
                )
                strategy = critique.get("fix_strategy") or "refine_prompt"
                if strategy == "img2img_fix":
                    cur_mode = "img2img"
                    parent_ver = scene_best_ver
                    cur_denoise = float(critique.get("recommended_denoise") or 0.45)
                else:
                    cur_mode = "txt2img"
                    parent_ver = None

            assert scene_best_ver is not None
            panel_label = f"{idx}. {sc['title']} ({scene_best_score})" if vision_on else f"{idx}. {sc['title']}"
            panels.append((panel_label, scene_best_ver, scene_best_bytes))
            score_tag = f"（已自動驗收定稿 {scene_best_score}/100）" if vision_on else ""
            sc_msg = self.store.append_message(
                sid,
                "assistant",
                f"🎬 第 {idx} 幕【{sc['title']}】{score_tag}：{sc['caption_zh']}",
                kind="summary",
                meta={"version_id": scene_best_ver["version_id"], "promoted": False},
            )
            self._emit(active, "chat_reply", message=sc_msg)

        if active.cancel_event.is_set():
            raise InterruptedError("連環分鏡任務已中止")
        if req.refiner_model.strip() and panels:
            panels, _sb_ref_note = self._run_phase2_refiner_batch(
                active,
                req,
                engine,
                panels,
                global_neg=global_neg,
                promote_best=False,
            )
        if active.cancel_event.is_set():
            raise InterruptedError("連環分鏡任務已中止")

        # Build overall storyboard sheet with adaptive grid layout
        if total <= 4:
            sheet_cols, cell_w, cell_h = 2, 440, 620
        elif total <= 9:
            sheet_cols, cell_w, cell_h = 3, 360, 500
        else:
            sheet_cols, cell_w, cell_h = 4, 300, 420

        sheet_bytes = build_contact_sheet_bytes(
            [(lbl, b) for lbl, _v, b in panels],
            cell_width=cell_w,
            cell_height=cell_h,
            columns=sheet_cols,
            header_title=f"STORYBOARD · {sb['story_title']}",
        )
        sheet_ver, _ = self._save_version(
            active,
            req,
            round_idx=total + 1,
            image_bytes=sheet_bytes,
            engine_name=req.engine_id,
            model_name=panels[0][1]["model"],
            seed=-1,
            mode="storyboard_sheet",
            pos="",
            neg="",
            is_best=True,
            scene_title="故事分鏡總覽",
            prefix="story_sheet",
        )
        end_msg = self.store.append_message(
            sid,
            "assistant",
            f"📖 《{sb['story_title']}》全 {total} 幕拍攝殺青！已整理出連環分鏡總覽圖。",
            kind="summary",
            meta={"version_id": sheet_ver["version_id"], "promoted": True},
        )
        self._emit(active, "chat_reply", message=end_msg)
        self._emit(active, "loop_finished", status="completed", best_version_id=sheet_ver["version_id"])

    def _generate_with_progress(
        self,
        active: ActiveRun,
        engine: ImageEngine,
        gen_req: GenerationRequest,
    ) -> Any:
        done_flag = threading.Event()

        def poll_loop() -> None:
            while not done_flag.wait(0.8):
                if active.cancel_event.is_set():
                    break
                prog = engine.get_progress()
                self._emit(active, "engine_progress", round=active.current_round, **prog)

        poller = threading.Thread(target=poll_loop, daemon=True)
        poller.start()
        try:
            active.record_model_use(gen_req.model)
            res = engine.generate(gen_req, cancel_event=active.cancel_event)
            if active.cancel_event.is_set():
                raise InterruptedError("生成已取消")
            active.record_model_use(res.model)
            return res
        finally:
            done_flag.set()
            poller.join(timeout=2.2)
