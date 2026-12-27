"""Stable Diffusion WebUI (Forge / A1111) engine adapter with smart Forge auto-tuning."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any
import requests

from core.settings import AD_PRESETS
from webui.config import SD_WEBUI_DIR, SD_WEBUI_TIMEOUT, SD_WEBUI_URL
from webui.generation_info import inline_loras
from .base import EngineStatus, GenerationRequest, GenerationResult, ImageEngine
from webui.storyboard_cast import build_scene_region_prompts

_SDXL_KEYWORDS = (
    "xl",
    "pony",
    "illustrious",
    "animagine",
    "noobai",
    "oneobsession",
    "kuroneko",
    "waiillustr",
    "wai_illustr",
    "wai-illustr",
    "anima_pencil",
)
_WAI_WORD_RE = re.compile(r"(?:^|[_\-\s/\\])wai(?:[_\-\s]|illustr|$)", re.IGNORECASE)
_CKPT_EXT_RE = re.compile(r"\.(safetensors|ckpt|pt|bin)$", re.IGNORECASE)


def _clean_model_name(name: str) -> str:
    return (name or "").split(" [")[0].strip().lower()


def _strip_ckpt_ext(name: str) -> str:
    return _CKPT_EXT_RE.sub("", name)


def models_match(a: str, b: str) -> bool:
    """Compare two checkpoint identifiers safely; empty strings and version decimals never false-match."""
    ca = _clean_model_name(a).replace("\\", "/")
    cb = _clean_model_name(b).replace("\\", "/")
    if not ca or not cb:
        return False
    na = _strip_ckpt_ext(ca)
    nb = _strip_ckpt_ext(cb)
    if na == nb:
        return True
    # Only compare bare filenames when at least one side omitted directory prefix
    if "/" not in na or "/" not in nb:
        return na.rsplit("/", 1)[-1] == nb.rsplit("/", 1)[-1]
    return False


def _vae_conflicts_with_family(modules: list[str], family: str) -> bool:
    """Detect whether currently loaded VAE modules belong to an incompatible model family."""
    for mod in modules or []:
        low = str(mod or "").lower()
        if not low:
            continue
        is_xl_vae = any(k in low for k in ("sdxl", "xl", "pony", "illustrious", "noob", "animagine"))
        is_sd15_vae = (not is_xl_vae) and any(
            k in low for k in ("anime", "sd15", "vae-ft", "kl-f8", "orangemix", "anything", "clearvae", "blessed", "pastel")
        )
        if family == "sd15" and is_xl_vae:
            return True
        if family == "sdxl" and is_sd15_vae:
            return True
    return False


def infer_model_profile(model_name: str) -> dict[str, Any]:
    """Infer model family and recommended VAE / Clip Skip from checkpoint filename."""
    low = (model_name or "").lower()
    is_sdxl = any(k in low for k in _SDXL_KEYWORDS) or bool(_WAI_WORD_RE.search(low))
    if is_sdxl:
        if any(k in low for k in ("pony", "illustrious", "noobai", "oneobsession", "waiillustr", "wai_illustr", "wai-illustr")) or bool(
            _WAI_WORD_RE.search(low)
        ):
            clip_skip = 2
        else:
            clip_skip = 1
        return {
            "family": "sdxl",
            "recommended_vae_keyword": "sdxl_vae",
            "recommended_clip_skip": clip_skip,
        }
    return {
        "family": "sd15",
        "recommended_vae_keyword": "anime.vae",
        "recommended_clip_skip": 2,
    }


def append_loras_to_prompt(prompt: str, loras: list[dict[str, Any]]) -> str:
    """Append selected LoRA tags (<lora:name:weight>) safely if not already present."""
    base = (prompt or "").strip()
    additions: list[str] = []
    low_base = base.lower()
    for item in loras or []:
        if not isinstance(item, dict):
            continue
        name = re.sub(r"[<>:\r\n,]+", "", str(item.get("name") or "")).strip()
        if not name:
            continue
        if f"<lora:{name.lower()}:" in low_base:
            continue
        try:
            weight = max(0.05, min(1.5, float(item.get("weight", 0.7))))
        except (TypeError, ValueError):
            weight = 0.7
        additions.append(f"<lora:{name}:{weight:.2f}>")
    if not additions:
        return base
    return f"{base}, {', '.join(additions)}" if base else ", ".join(additions)


class SDWebUIEngine(ImageEngine):
    engine_id = "sd_webui"
    display_name = "SD WebUI (Forge/A1111)"

    def __init__(
        self,
        base_url: str = SD_WEBUI_URL,
        webui_dir: Path = SD_WEBUI_DIR,
        timeout: int = SD_WEBUI_TIMEOUT,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_url = f"{self.base_url}/sdapi/v1"
        self.webui_dir = Path(webui_dir)
        self.timeout = timeout
        self._caps_lock = threading.Lock()
        self._caps_cache: tuple[float, dict[str, Any]] = (0.0, {})

    def _can_launch(self) -> bool:
        return (self.webui_dir / "webui-user.bat").is_file()

    def _get_json(self, path: str, timeout: float = 4.0) -> Any | None:
        try:
            r = requests.get(f"{self.base_url}{path}", timeout=timeout)
            if r.ok:
                return r.json()
        except Exception:
            pass
        return None

    def get_capabilities(self, force: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        with self._caps_lock:
            if not force and self._caps_cache[1] and (now - self._caps_cache[0]) < 15.0:
                return self._caps_cache[1]

        modules_probe = self._get_json("/sdapi/v1/sd-modules")
        modules_raw = modules_probe or []
        vaes: list[dict[str, str]] = []
        for item in modules_raw:
            if isinstance(item, dict) and item.get("model_name"):
                vaes.append(
                    {
                        "name": str(item["model_name"]),
                        "filename": str(item.get("filename") or item["model_name"]),
                    }
                )

        upscalers_probe = self._get_json("/sdapi/v1/upscalers")
        upscalers_raw = upscalers_probe or []
        upscalers = [
            str(u.get("name"))
            for u in upscalers_raw
            if isinstance(u, dict) and u.get("name") and u.get("name") != "None"
        ]

        schedulers_raw = self._get_json("/sdapi/v1/schedulers") or []
        schedulers = [
            str(s.get("label") or s.get("name"))
            for s in schedulers_raw
            if isinstance(s, dict) and (s.get("label") or s.get("name"))
        ]

        loras_raw = self._get_json("/sdapi/v1/loras") or []
        loras = [
            str(l.get("name") or l.get("alias"))
            for l in loras_raw
            if isinstance(l, dict) and (l.get("name") or l.get("alias"))
        ]

        ad_raw = self._get_json("/adetailer/v1/ad_model") or {}
        ad_models = [str(m) for m in (ad_raw.get("ad_model") or [])]

        scripts_probe = self._get_json("/sdapi/v1/scripts")
        scripts_raw = scripts_probe or {}
        txt_scripts = [str(s).lower() for s in (scripts_raw.get("txt2img") or [])]
        img_scripts = [str(s).lower() for s in (scripts_raw.get("img2img") or [])]

        forge_couple_script = next(
            (s for s in (scripts_raw.get("txt2img") or []) if "forge couple" in str(s).lower()),
            None,
        )
        forge_couple_img_script = next(
            (s for s in (scripts_raw.get("img2img") or []) if "forge couple" in str(s).lower()),
            None,
        )
        caps = {
            "vaes": vaes,
            "upscalers": upscalers,
            "schedulers": schedulers or ["Automatic", "Karras", "Uniform", "Exponential", "SGM Uniform"],
            "loras": loras,
            "adetailer_models": ad_models,
            "has_cfg_fix": any("dynamicthresholding" in s or "dynamic thresholding" in s for s in txt_scripts),
            "has_sd_upscale": any("sd upscale" in s for s in img_scripts),
            "has_forge_couple": bool(forge_couple_script),
            "forge_couple_script": str(forge_couple_script) if forge_couple_script else "forge couple",
            "has_forge_couple_img2img": bool(forge_couple_img_script),
        }
        any_probed_online = any(p is not None for p in (modules_probe, upscalers_probe, scripts_probe))
        if any_probed_online:
            with self._caps_lock:
                self._caps_cache = (time.monotonic(), caps)
        return caps

    def check_health(self) -> EngineStatus:
        try:
            r = requests.get(f"{self.api_url}/options", timeout=0.8)
            if not r.ok:
                return EngineStatus(
                    engine_id=self.engine_id,
                    display_name=self.display_name,
                    online=False,
                    url=self.base_url,
                    can_launch=self._can_launch(),
                    error=f"HTTP {r.status_code}",
                )
            opts = r.json() if r.content else {}
            active_model = opts.get("sd_model_checkpoint") or None
            models = self.list_models()
            caps = self.get_capabilities()
            caps["current_vae_modules"] = opts.get("forge_additional_modules") or []
            caps["current_clip_skip"] = int(float(opts.get("CLIP_stop_at_last_layers") or 1))
            if active_model:
                caps["active_profile"] = infer_model_profile(str(active_model))
            return EngineStatus(
                engine_id=self.engine_id,
                display_name=self.display_name,
                online=True,
                url=self.base_url,
                models=models,
                active_model=active_model,
                can_launch=self._can_launch(),
                capabilities=caps,
            )
        except requests.RequestException as exc:
            return EngineStatus(
                engine_id=self.engine_id,
                display_name=self.display_name,
                online=False,
                url=self.base_url,
                can_launch=self._can_launch(),
                error=str(exc),
            )

    def list_models(self) -> list[str]:
        try:
            r = requests.get(f"{self.api_url}/sd-models", timeout=8)
            r.raise_for_status()
            items = r.json()
            names: list[str] = []
            for item in items:
                title = item.get("title") or item.get("model_name") or item.get("filename")
                if title:
                    names.append(str(title))
            return names
        except Exception:
            return []

    def _resolve_vae_filename(self, vae_choice: str, target_model: str, vaes: list[dict[str, str]]) -> str | None:
        if not vaes or vae_choice == "none":
            return None
        if vae_choice and vae_choice != "auto":
            low = vae_choice.lower()
            for v in vaes:
                if low == v["name"].lower() or low == v["filename"].lower() or low in v["name"].lower():
                    return v["filename"]
            return None

        profile = infer_model_profile(target_model)
        kw = profile["recommended_vae_keyword"].lower()
        for v in vaes:
            if kw in v["name"].lower() or kw in v["filename"].lower():
                return v["filename"]
        return None

    def _ensure_model_and_modules(
        self, req: GenerationRequest, cancel_event: Any | None = None
    ) -> tuple[str, str | None, int]:
        opt_resp = requests.get(f"{self.api_url}/options", timeout=5)
        if not opt_resp.ok:
            raise RuntimeError(f"無法讀取 SD WebUI options（HTTP {opt_resp.status_code}）")
        opts = opt_resp.json()
        current_model = str(opts.get("sd_model_checkpoint", ""))
        requested_model = (req.model or "").strip()

        model_needs_change = bool(requested_model) and not models_match(requested_model, current_model)

        target_model = requested_model if model_needs_change else current_model
        profile = infer_model_profile(target_model)

        caps = self.get_capabilities()
        vaes = caps.get("vaes") or []
        desired_vae_file = self._resolve_vae_filename(req.vae, target_model, vaes)
        desired_clip_skip = int(req.clip_skip) if int(req.clip_skip or 0) in (1, 2, 3, 4) else int(profile["recommended_clip_skip"])

        update_payload: dict[str, Any] = {}
        if model_needs_change:
            update_payload["sd_model_checkpoint"] = requested_model

        current_modules = list(opts.get("forge_additional_modules") or [])
        if req.vae == "none":
            if current_modules:
                update_payload["forge_additional_modules"] = []
        elif desired_vae_file:
            if current_modules != [desired_vae_file]:
                update_payload["forge_additional_modules"] = [desired_vae_file]
        elif current_modules and _vae_conflicts_with_family(current_modules, profile["family"]):
            # Clear stale opposite-architecture VAE (e.g. sdxl_vae when switching to SD1.5)
            update_payload["forge_additional_modules"] = []

        current_clip = int(float(opts.get("CLIP_stop_at_last_layers") or 1))
        if current_clip != desired_clip_skip:
            update_payload["CLIP_stop_at_last_layers"] = desired_clip_skip

        if update_payload:
            try:
                post_resp = requests.post(f"{self.api_url}/options", json=update_payload, timeout=15)
                if not post_resp.ok:
                    raise RuntimeError(
                        f"SD WebUI 切換設定失敗 HTTP {post_resp.status_code}: {post_resp.text[:200]}"
                    )
            except requests.exceptions.ReadTimeout:
                pass

        if model_needs_change:
            deadline = time.monotonic() + 240.0
            first_poll = True
            while time.monotonic() < deadline:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("生成已取消")
                time.sleep(0.4 if first_poll else 1.2)
                first_poll = False
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("生成已取消")
                try:
                    poll_resp = requests.get(f"{self.api_url}/options", timeout=5)
                    if not poll_resp.ok:
                        continue
                    cur_opts = poll_resp.json()
                    cur_val = str(cur_opts.get("sd_model_checkpoint", ""))
                    if models_match(requested_model, cur_val):
                        return cur_val, desired_vae_file, desired_clip_skip
                except requests.RequestException:
                    pass
            raise RuntimeError(f"SD WebUI 切換模型逾時：{requested_model}")

        return target_model, desired_vae_file, desired_clip_skip

    def _build_adetailer_args(self, req: GenerationRequest, avail: set[str]) -> list[Any] | None:
        if not req.use_adetailer:
            return None

        requested_models = req.adetailer_models or ["face_yolov8n.pt", "hand_yolov8n.pt"]
        slots: list[dict[str, Any]] = []
        for model_name in requested_models[:4]:
            if avail and model_name not in avail:
                continue
            preset_key = (
                "face" if "face" in model_name
                else "hand" if "hand" in model_name
                else "person" if "person" in model_name
                else "world"
            )
            preset = AD_PRESETS.get(preset_key, {})
            slots.append(
                {
                    "ad_model": model_name,
                    "ad_tab_enable": True,
                    "ad_prompt": preset.get("ad_prompt", ""),
                    "ad_negative_prompt": preset.get("ad_negative_prompt", ""),
                    "ad_confidence": 0.35,
                    "ad_mask_k": 2 if preset_key == "hand" else 1,
                    "ad_denoising_strength": float(preset.get("ad_denoising_strength", 0.38)),
                    "ad_inpaint_only_masked": True,
                    "ad_inpaint_only_masked_padding": 48 if preset_key == "hand" else 32,
                }
            )
        if not slots:
            return None
        # Forge ADetailer signature: [Enable(bool), SkipImg2Img(bool), slot1, slot2, ...]
        return [True, False, *slots]

    @staticmethod
    def _build_forge_couple_args(req: GenerationRequest) -> list[Any]:
        """Build exact positional args for sd-forge-couple Basic mode (Global First Line + \\n regions)."""
        direction = "Vertical" if str(req.couple_direction).lower().startswith("v") else "Horizontal"
        return [
            True,         # enable
            False,        # disable_hr
            "Basic",      # mode
            "\n",         # separator
            direction,    # direction
            "First Line", # background
            0.5,          # background_weight
            [],           # mapping
            "None",       # common_parser
            False,        # common_debug
            False,        # def_in_prompt
        ]

    @staticmethod
    def _build_forge_advanced_args(mappings: list[list[float]]) -> list[Any]:
        """Build sd-forge-couple API arguments for Advanced normalized rectangles."""
        return [
            True, False, "Advanced", "\n", None, None, None, mappings,
            "None", False, False, None, None, None, None, None, None,
        ]

    def get_progress(self) -> dict[str, Any]:
        try:
            r = requests.get(f"{self.api_url}/progress?skip_current_image=true", timeout=2.0)
            if not r.ok:
                return {"progress": 0.0, "step": 0, "total_steps": 0, "state": "idle"}
            data = r.json()
            state = data.get("state") or {}
            job_count = int(state.get("job_count", 0))
            job_no = int(state.get("job_no", 0))
            step = int(state.get("sampling_step", 0))
            return {
                "progress": round(float(data.get("progress", 0.0)) * 100.0, 1),
                "step": step,
                "total_steps": int(state.get("sampling_steps", 0)),
                "job_no": job_no,
                "job_count": job_count,
                "job": str(state.get("job") or ""),
                "eta_relative": round(float(data.get("eta_relative", 0.0)), 1) if step > 0 else 0.0,
                "state": "running" if job_count > 0 else "idle",
            }
        except Exception:
            return {"progress": 0.0, "step": 0, "total_steps": 0, "state": "offline"}

    def generate(self, req: GenerationRequest, cancel_event: Any | None = None) -> GenerationResult:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("生成已取消")

        active_model, active_vae, active_clip_skip = self._ensure_model_and_modules(
            req, cancel_event=cancel_event
        )
        caps = self.get_capabilities()
        avail_ad = set(caps.get("adetailer_models") or [])

        alwayson: dict[str, Any] = {}
        ad_args = self._build_adetailer_args(req, avail_ad)
        if ad_args:
            alwayson["ADetailer"] = {"args": ad_args}

        if req.use_cfg_fix and caps.get("has_cfg_fix"):
            alwayson["DynamicThresholding (CFG-Fix) Integrated"] = {
                "args": [True, 7.0, 0.995, "Half Cosine Up", 4.0, "Half Cosine Up", 4.0, 1.0]
            }

        final_prompt = append_loras_to_prompt(req.positive_prompt, req.loras)
        regions = [r.strip() for r in (req.couple_region_prompts or []) if str(r).strip()]
        role_prompts, role_mappings = build_scene_region_prompts(req.scene_cast, req.scene_placements)
        has_role_locks = bool(role_prompts)
        if has_role_locks:
            if not caps.get("has_forge_couple"):
                raise RuntimeError("角色位置鎖定需要安裝並啟用 sd-forge-couple；已停止生成，避免靜默失去角色分區。")
            if req.mode == "img2img" and not caps.get("has_forge_couple_img2img"):
                raise RuntimeError("目前 SD WebUI 未回報 Forge Couple img2img 腳本；角色位置鎖定不支援此 img2img 請求。")
            script_key = caps.get("forge_couple_script") or "forge couple"
            # Advanced requires one prompt line per rectangle and coverage of the entire canvas.
            # The shared line covers the background while the other lines are scoped to their actors.
            mappings = [[0.0, 1.0, 0.0, 1.0, 0.5], *role_mappings]
            alwayson[script_key] = {"args": self._build_forge_advanced_args(mappings)}
            final_prompt = "\n".join(" ".join(line.splitlines()).strip() for line in [final_prompt, *role_prompts])
        if (
            not has_role_locks
            and
            req.couple_enabled
            and len(regions) >= 2
            and caps.get("has_forge_couple")
        ):
            script_key = caps.get("forge_couple_script") or "forge couple"
            alwayson[script_key] = {"args": self._build_forge_couple_args(req)}
            global_part = append_loras_to_prompt(
                (req.couple_global_prompt or req.positive_prompt).strip(), req.loras
            )
            final_prompt = "\n".join([global_part, *regions])

        common_payload: dict[str, Any] = {
            "prompt": final_prompt,
            "negative_prompt": req.negative_prompt,
            "width": req.width,
            "height": req.height,
            "steps": req.steps,
            "cfg_scale": req.cfg_scale,
            "sampler_name": req.sampler,
            "scheduler": req.scheduler or "Automatic",
            "seed": req.seed,
            "alwayson_scripts": alwayson,
        }

        if req.mode == "img2img" and req.init_image_bytes:
            endpoint = f"{self.api_url}/img2img"
            init_b64 = base64.b64encode(req.init_image_bytes).decode("ascii")
            payload = {
                **common_payload,
                "init_images": [init_b64],
                "denoising_strength": req.denoising_strength,
            }
        else:
            endpoint = f"{self.api_url}/txt2img"
            payload = dict(common_payload)
            if req.enable_hr:
                upscalers = caps.get("upscalers") or []
                upscaler = req.hr_upscaler
                if upscalers and upscaler not in upscalers:
                    upscaler = upscalers[0]
                payload.update(
                    {
                        "enable_hr": True,
                        "hr_scale": max(1.1, min(2.5, float(req.hr_scale))),
                        "hr_upscaler": upscaler,
                        "hr_second_pass_steps": max(1, int(req.hr_second_pass_steps)),
                        "denoising_strength": max(0.15, min(0.75, float(req.hr_denoising_strength))),
                    }
                )

        resp = requests.post(endpoint, json=payload, timeout=self.timeout)
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("生成已取消")
        if resp.status_code != 200:
            raise RuntimeError(f"SD WebUI 回傳錯誤 HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        images = data.get("images") or []
        if not images:
            raise RuntimeError("SD WebUI 未回傳任何圖片")

        image_bytes = base64.b64decode(images[0])
        info_raw = data.get("info", "{}")
        try:
            info = json.loads(info_raw) if isinstance(info_raw, str) else (info_raw or {})
        except Exception:
            info = {}

        raw_seed = info.get("seed")
        try:
            used_seed = int(raw_seed) if raw_seed is not None else (int(req.seed) if req.seed is not None and int(req.seed) >= 0 else -1)
        except (TypeError, ValueError):
            used_seed = -1
        infotexts = info.get("infotexts") or []
        infotext = str(infotexts[0]) if infotexts else ""
        if has_role_locks and (
            "forge_couple_mode: advanced" not in infotext.lower() or "forge_couple: error" in infotext.lower()
        ):
            raise RuntimeError("Forge 回傳的生成資訊未確認 Advanced 角色分區，請檢查 Forge Couple 狀態。")
        model = active_model or req.model
        recorded_regions = [
            {**placement, "prompt": line, "bounds": rect}
            for placement, line, rect in zip(req.scene_placements, final_prompt.splitlines()[1:], role_mappings)
        ]
        return GenerationResult(
            image_bytes=image_bytes,
            seed=used_seed,
            model=model,
            engine=self.engine_id,
            infotext=infotext,
            metadata={
                "info": info,
                "vae": active_vae,
                "clip_skip": active_clip_skip,
                "enable_hr": bool(req.enable_hr and req.mode != "img2img"),
                "generation": {
                    "source": "engine_request",
                    "model": model,
                    "model_hash": info.get("sd_model_hash"),
                    "seed": used_seed,
                    "steps": payload["steps"],
                    "cfg_scale": payload["cfg_scale"],
                    "sampler": payload["sampler_name"],
                    "scheduler": payload["scheduler"],
                    "positive_prompt": payload["prompt"],
                    "negative_prompt": payload["negative_prompt"],
                    "loras": inline_loras(payload["prompt"]),
                    "regions": recorded_regions,
                },
            },
        )

    def upscale_image(
        self,
        image_bytes: bytes,
        *,
        mode: str = "extras",
        upscaler: str = "R-ESRGAN 4x+ Anime6B",
        scale: float = 2.0,
        denoise: float = 0.35,
        positive_prompt: str = "",
        negative_prompt: str = "",
        sampler: str = "Euler a",
        steps: int = 20,
        cfg_scale: float = 5.5,
    ) -> GenerationResult:
        caps = self.get_capabilities()
        upscalers = caps.get("upscalers") or []
        chosen_upscaler = upscaler
        if upscalers and chosen_upscaler not in upscalers:
            chosen_upscaler = next((u for u in upscalers if "anime" in u.lower()), upscalers[0])

        img_b64 = base64.b64encode(image_bytes).decode("ascii")
        opts = self._get_json("/sdapi/v1/options") or {}
        active_model = str(opts.get("sd_model_checkpoint") or "")

        if mode == "sd_upscale":
            payload = {
                "init_images": [img_b64],
                "prompt": positive_prompt,
                "negative_prompt": negative_prompt,
                "steps": max(8, int(steps)),
                "cfg_scale": float(cfg_scale),
                "sampler_name": sampler,
                "denoising_strength": max(0.15, min(0.6, float(denoise))),
                "script_name": "SD upscale",
                "script_args": ["", 64, chosen_upscaler, float(scale)],
            }
            resp = requests.post(f"{self.api_url}/img2img", json=payload, timeout=self.timeout)
            if resp.status_code != 200:
                raise RuntimeError(f"SD 放大失敗 HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            out_bytes = base64.b64decode(data["images"][0])
            return GenerationResult(
                image_bytes=out_bytes,
                seed=-1,
                model=active_model,
                engine=self.engine_id,
                metadata={"upscale_mode": "sd_upscale", "upscaler": chosen_upscaler, "scale": scale},
            )

        # Fast super-resolution via /sdapi/v1/extra-single-image
        payload = {
            "resize_mode": 0,
            "upscaling_resize": max(1.1, min(4.0, float(scale))),
            "upscaler_1": chosen_upscaler,
            "image": img_b64,
        }
        resp = requests.post(f"{self.api_url}/extra-single-image", json=payload, timeout=self.timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"超解析放大失敗 HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        out_bytes = base64.b64decode(data["image"])
        return GenerationResult(
            image_bytes=out_bytes,
            seed=-1,
            model=active_model,
            engine=self.engine_id,
            metadata={"upscale_mode": "extras", "upscaler": chosen_upscaler, "scale": scale},
        )

    def interrupt(self) -> bool:
        try:
            r = requests.post(f"{self.api_url}/interrupt", timeout=4)
            return r.ok
        except Exception:
            return False

    def launch_local(self) -> tuple[bool, str]:
        bat = self.webui_dir / "webui-user.bat"
        if not bat.is_file():
            return False, f"找不到 SD WebUI 啟動檔：{bat}"
        creationflags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        subprocess.Popen(
            ["cmd", "/c", str(bat)],
            cwd=str(self.webui_dir),
            creationflags=creationflags,
        )
        return True, f"已開啟新視窗啟動 SD WebUI ({bat})，冷啟動可能需要 20～60 秒。"
