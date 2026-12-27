"""ComfyUI API engine adapter supporting txt2img and img2img workflows."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import random
import subprocess
import time
from typing import Any
import uuid
import requests

from webui.config import COMFYUI_PORTABLE_DIR, COMFYUI_URL
from webui.generation_info import comfy_generation
from .base import EngineStatus, GenerationRequest, GenerationResult, ImageEngine
from .sd_webui import infer_model_profile, models_match
from webui.storyboard_cast import build_scene_region_prompts

SAMPLER_MAP: dict[str, tuple[str, str]] = {
    "euler a": ("euler_ancestral", "normal"),
    "euler_ancestral": ("euler_ancestral", "normal"),
    "euler": ("euler", "normal"),
    "dpm++ 2m": ("dpmpp_2m", "karras"),
    "dpm++ 2m karras": ("dpmpp_2m", "karras"),
    "dpm++ 2m sde": ("dpmpp_2m_sde", "karras"),
    "dpm++ sde": ("dpmpp_sde", "karras"),
    "ddim": ("ddim", "ddim_uniform"),
}


_SCHEDULER_MAP: dict[str, str] = {
    "karras": "karras",
    "uniform": "simple",
    "exponential": "exponential",
    "sgm uniform": "sgm_uniform",
    "normal": "normal",
    "ddim_uniform": "ddim_uniform",
}


def map_sampler_and_scheduler(sampler_name: str, scheduler_name: str = "") -> tuple[str, str]:
    key = (sampler_name or "Euler a").strip().lower()
    sampler, default_sched = SAMPLER_MAP.get(key, ("euler_ancestral", "normal"))
    sch_key = (scheduler_name or "").strip().lower()
    if sch_key and sch_key != "automatic":
        return sampler, _SCHEDULER_MAP.get(sch_key, default_sched)
    return sampler, default_sched


class ComfyUIEngine(ImageEngine):
    engine_id = "comfyui"
    display_name = "ComfyUI"

    def __init__(
        self,
        base_url: str = COMFYUI_URL,
        portable_dir: Path = COMFYUI_PORTABLE_DIR,
        timeout: int = 360,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.portable_dir = Path(portable_dir)
        self.timeout = timeout
        self._client_id = f"project_ero_{uuid.uuid4().hex[:8]}"

    def _launch_bat(self) -> Path:
        fast_bat = self.portable_dir / "run_nvidia_gpu.bat"
        return fast_bat

    def _can_launch(self) -> bool:
        return self._launch_bat().is_file()

    def check_health(self) -> EngineStatus:
        try:
            r = requests.get(f"{self.base_url}/system_stats", timeout=0.8)
            if not r.ok:
                return EngineStatus(
                    engine_id=self.engine_id,
                    display_name=self.display_name,
                    online=False,
                    url=self.base_url,
                    can_launch=self._can_launch(),
                    error=f"HTTP {r.status_code}",
                )
            models = self.list_models()
            loras = self.list_loras()
            return EngineStatus(
                engine_id=self.engine_id,
                display_name=self.display_name,
                online=True,
                url=self.base_url,
                models=models,
                active_model=models[0] if models else None,
                can_launch=self._can_launch(),
                capabilities={"loras": loras},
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
            r = requests.get(f"{self.base_url}/object_info/CheckpointLoaderSimple", timeout=6)
            r.raise_for_status()
            data = r.json()
            node = data.get("CheckpointLoaderSimple") or {}
            req = (node.get("input") or {}).get("required") or {}
            ckpt = req.get("ckpt_name") or []
            if ckpt and isinstance(ckpt[0], list):
                return [str(x) for x in ckpt[0]]
            return []
        except Exception:
            return []

    def list_loras(self) -> list[str]:
        try:
            r = requests.get(f"{self.base_url}/object_info/LoraLoader", timeout=5)
            r.raise_for_status()
            data = r.json()
            node = data.get("LoraLoader") or {}
            req = (node.get("input") or {}).get("required") or {}
            names = req.get("lora_name") or []
            if names and isinstance(names[0], list):
                return [str(x) for x in names[0]]
            return []
        except Exception:
            return []

    def get_progress(self) -> dict[str, Any]:
        try:
            r = requests.get(f"{self.base_url}/queue", timeout=2.5)
            if not r.ok:
                return {"progress": 0.0, "step": 0, "total_steps": 0, "state": "idle"}
            data = r.json()
            running = data.get("queue_running") or []
            pending = data.get("queue_pending") or []
            return {
                "progress": 50.0 if running else 0.0,
                "step": 0,
                "total_steps": 0,
                "queue_running": len(running),
                "queue_pending": len(pending),
                "state": "running" if running else "idle",
            }
        except Exception:
            return {"progress": 0.0, "step": 0, "total_steps": 0, "state": "offline"}

    def _upload_image(self, image_bytes: bytes) -> str:
        fname = f"atelier_ref_{uuid.uuid4().hex[:8]}.png"
        files = {"image": (fname, image_bytes, "image/png")}
        data = {"overwrite": "true", "type": "input"}
        r = requests.post(f"{self.base_url}/upload/image", files=files, data=data, timeout=30)
        r.raise_for_status()
        res = r.json()
        return str(res.get("name") or fname)

    def build_workflow(
        self,
        req: GenerationRequest,
        ckpt_name: str,
        seed: int,
        uploaded_image_name: str | None = None,
        available_loras: list[str] | None = None,
    ) -> dict[str, Any]:
        sampler_name, scheduler = map_sampler_and_scheduler(req.sampler, req.scheduler)
        is_img2img = req.mode == "img2img" and bool(uploaded_image_name)

        workflow: dict[str, Any] = {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": ckpt_name},
            },
        }

        model_ref: list[Any] = ["1", 0]
        clip_ref: list[Any] = ["1", 1]
        avail = list(available_loras or [])

        for idx, item in enumerate(req.loras or []):
            if not isinstance(item, dict):
                continue
            raw_name = str(item.get("name") or "").strip()
            if not raw_name:
                continue
            matched = raw_name
            if avail and raw_name not in avail:
                hit = next((a for a in avail if raw_name.lower() in a.lower()), None)
                if hit:
                    matched = hit
            elif not matched.lower().endswith(".safetensors") and not matched.lower().endswith(".pt"):
                matched = f"{matched}.safetensors"
            try:
                weight = max(0.05, min(1.5, float(item.get("weight", 0.7))))
            except (TypeError, ValueError):
                weight = 0.7

            node_id = f"lora_{idx}"
            workflow[node_id] = {
                "class_type": "LoraLoader",
                "inputs": {
                    "lora_name": matched,
                    "strength_model": weight,
                    "strength_clip": weight,
                    "model": model_ref,
                    "clip": clip_ref,
                },
            }
            model_ref = [node_id, 0]
            clip_ref = [node_id, 1]

        if req.clip_skip and int(req.clip_skip) in (1, 2, 3, 4):
            workflow["clip_skip"] = {
                "class_type": "CLIPSetLastLayer",
                "inputs": {
                    "stop_at_clip_layer": -abs(int(req.clip_skip)),
                    "clip": clip_ref,
                },
            }
            clip_ref = ["clip_skip", 0]

        workflow["2"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": req.positive_prompt, "clip": clip_ref},
        }
        workflow["3"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": req.negative_prompt, "clip": clip_ref},
        }

        scene_prompts, scene_mappings = build_scene_region_prompts(req.scene_cast, req.scene_placements)
        positive_ref: list[Any] = ["2", 0]
        if scene_prompts:
            for idx, (prompt, rect) in enumerate(zip(scene_prompts, scene_mappings)):
                encode_id = f"scene_encode_{idx}"
                area_id = f"scene_area_{idx}"
                combine_id = f"scene_combine_{idx}"
                x1, x2, y1, y2, strength = rect
                # ConditioningSetArea uses pixel units; snap to latent-aligned 8px
                # boundaries so all three/six cells remain non-overlapping.
                x = int(req.width * x1 // 8) * 8
                y = int(req.height * y1 // 8) * 8
                x_end = int(req.width * x2 // 8) * 8
                y_end = int(req.height * y2 // 8) * 8
                width = max(8, x_end - x)
                height = max(8, y_end - y)
                workflow[encode_id] = {
                    "class_type": "CLIPTextEncode",
                    "inputs": {"text": prompt, "clip": clip_ref},
                }
                workflow[area_id] = {
                    "class_type": "ConditioningSetArea",
                    "inputs": {
                        "conditioning": [encode_id, 0],
                        "width": width,
                        "height": height,
                        "x": x,
                        "y": y,
                        "strength": float(strength),
                    },
                }
                workflow[combine_id] = {
                    "class_type": "ConditioningCombine",
                    "inputs": {"conditioning_1": positive_ref, "conditioning_2": [area_id, 0]},
                }
                positive_ref = [combine_id, 0]

        if is_img2img:
            workflow["4"] = {
                "class_type": "LoadImage",
                "inputs": {"image": uploaded_image_name},
            }
            workflow["4_scale"] = {
                "class_type": "ImageScale",
                "inputs": {
                    "image": ["4", 0],
                    "upscale_method": "lanczos",
                    "width": int(req.width),
                    "height": int(req.height),
                    "crop": "disabled",
                },
            }
            workflow["5"] = {
                "class_type": "VAEEncode",
                "inputs": {"pixels": ["4_scale", 0], "vae": ["1", 2]},
            }
            latent_ref = ["5", 0]
            denoise = float(req.denoising_strength)
        else:
            workflow["4"] = {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": int(req.width), "height": int(req.height), "batch_size": 1},
            }
            latent_ref = ["4", 0]
            denoise = 1.0

        workflow["6"] = {
            "class_type": "KSampler",
            "inputs": {
                "seed": int(seed),
                "steps": int(req.steps),
                "cfg": float(req.cfg_scale),
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "denoise": denoise,
                "model": model_ref,
                "positive": positive_ref,
                "negative": ["3", 0],
                "latent_image": latent_ref,
            },
        }
        workflow["7"] = {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["6", 0], "vae": ["1", 2]},
        }
        workflow["8"] = {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "ProjectEro_Atelier", "images": ["7", 0]},
        }
        return workflow

    def generate(self, req: GenerationRequest, cancel_event: Any | None = None) -> GenerationResult:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("生成已取消")

        models = self.list_models()
        ckpt = req.model.strip() if req.model else ""
        if ckpt:
            if models and ckpt not in models:
                matched = next((m for m in models if models_match(ckpt, m)), None)
                if not matched:
                    raise RuntimeError(f"ComfyUI 找不到指定模型：{ckpt}")
                ckpt = matched
        else:
            if not models:
                raise RuntimeError("ComfyUI 找不到可用 Checkpoint 模型，請確認 extra_model_paths.yaml 或 checkpoints 目錄。")
            ckpt = models[0]

        seed = int(req.seed) if req.seed is not None and int(req.seed) >= 0 else random.randint(1, 2**31 - 1)
        uploaded_name: str | None = None
        if req.mode == "img2img" and req.init_image_bytes:
            uploaded_name = self._upload_image(req.init_image_bytes)

        avail_loras = self.list_loras() if req.loras else []
        eff_req = req
        if not req.clip_skip:
            eff_req = replace(req, clip_skip=int(infer_model_profile(ckpt)["recommended_clip_skip"]))
        workflow = self.build_workflow(
            eff_req,
            ckpt_name=ckpt,
            seed=seed,
            uploaded_image_name=uploaded_name,
            available_loras=avail_loras,
        )
        resp = requests.post(
            f"{self.base_url}/prompt",
            json={"prompt": workflow, "client_id": self._client_id},
            timeout=30,
        )
        if not resp.ok:
            raise RuntimeError(f"ComfyUI /prompt 拒絕工作流 ({resp.status_code}): {resp.text[:300]}")
        prompt_id = resp.json().get("prompt_id")
        if not prompt_id:
            raise RuntimeError("ComfyUI 未回傳 prompt_id")

        deadline = time.monotonic() + self.timeout
        history_entry: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                self.interrupt()
                raise InterruptedError("生成已取消")
            remaining = deadline - time.monotonic()
            try:
                h = requests.get(
                    f"{self.base_url}/history/{prompt_id}",
                    timeout=max(0.1, min(10.0, remaining)),
                )
            except requests.RequestException:
                # ComfyUI may temporarily stop answering while loading or freeing a
                # checkpoint. Keep polling the same prompt until its overall deadline.
                delay = min(0.8, max(0.0, deadline - time.monotonic()))
                if cancel_event is not None and hasattr(cancel_event, "wait"):
                    cancel_event.wait(delay)
                else:
                    time.sleep(delay)
                continue
            if h.ok:
                payload = h.json()
                if prompt_id in payload:
                    history_entry = payload[prompt_id]
                    status_info = history_entry.get("status") or {}
                    if status_info.get("status_str") == "error":
                        raise RuntimeError(f"ComfyUI 執行失敗：{json.dumps(status_info, ensure_ascii=False)}")
                    if history_entry.get("outputs"):
                        break
            time.sleep(0.8)

        if not history_entry or not history_entry.get("outputs"):
            raise TimeoutError(f"ComfyUI 生成逾時（prompt_id={prompt_id}）")

        image_meta: dict[str, Any] | None = None
        for node_out in history_entry["outputs"].values():
            imgs = node_out.get("images") or []
            if imgs:
                image_meta = imgs[0]
                break

        if not image_meta:
            raise RuntimeError("ComfyUI 完成執行但未找到輸出圖片")

        view_resp = requests.get(
            f"{self.base_url}/view",
            params={
                "filename": image_meta["filename"],
                "subfolder": image_meta.get("subfolder", ""),
                "type": image_meta.get("type", "output"),
            },
            timeout=30,
        )
        view_resp.raise_for_status()
        return GenerationResult(
            image_bytes=view_resp.content,
            seed=seed,
            model=ckpt,
            engine=self.engine_id,
            infotext=f"ComfyUI prompt_id={prompt_id}, ckpt={ckpt}, seed={seed}",
            metadata={
                "prompt_id": prompt_id,
                "workflow": workflow,
                "generation": {
                    "source": "engine_request",
                    **comfy_generation(workflow, placements=req.scene_placements),
                },
            },
        )

    def interrupt(self) -> bool:
        try:
            r = requests.post(f"{self.base_url}/interrupt", timeout=4)
            return r.ok
        except Exception:
            return False

    def launch_local(self) -> tuple[bool, str]:
        bat = self._launch_bat()
        if not bat.is_file():
            return False, f"找不到 ComfyUI 啟動檔：{bat}"
        creationflags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        subprocess.Popen(
            ["cmd", "/c", str(bat)],
            cwd=str(self.portable_dir),
            creationflags=creationflags,
        )
        return True, f"已開啟新視窗啟動 ComfyUI ({bat})，請稍候約 15～40 秒連線。"
