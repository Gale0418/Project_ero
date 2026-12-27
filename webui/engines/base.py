"""Abstract image generation engine interface and shared dataclasses."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GenerationRequest:
    positive_prompt: str
    negative_prompt: str = ""
    width: int = 832
    height: int = 1216
    steps: int = 26
    cfg_scale: float = 5.5
    sampler: str = "Euler a"
    scheduler: str = "Automatic"
    seed: int = -1
    model: str = ""
    vae: str = "auto"
    clip_skip: int = 0
    mode: str = "txt2img"  # "txt2img" or "img2img"
    init_image_bytes: bytes | None = None
    denoising_strength: float = 0.55
    use_adetailer: bool = True
    adetailer_models: list[str] = field(
        default_factory=lambda: ["face_yolov8n.pt", "hand_yolov8n.pt"]
    )
    enable_hr: bool = False
    hr_scale: float = 1.5
    hr_upscaler: str = "R-ESRGAN 4x+ Anime6B"
    hr_second_pass_steps: int = 15
    hr_denoising_strength: float = 0.45
    use_cfg_fix: bool = False
    couple_enabled: bool = False
    couple_direction: str = "Horizontal"
    couple_global_prompt: str = ""
    couple_region_prompts: list[str] = field(default_factory=list)
    # Named scene roles use per-character conditioning regions. Each item is a
    # normalized {id, name, appearance} record plus a placement reference.
    scene_cast: list[dict[str, Any]] = field(default_factory=list)
    scene_placements: list[dict[str, Any]] = field(default_factory=list)
    loras: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class GenerationResult:
    image_bytes: bytes
    seed: int
    model: str
    engine: str
    infotext: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EngineStatus:
    engine_id: str
    display_name: str
    online: bool
    url: str
    models: list[str] = field(default_factory=list)
    active_model: str | None = None
    can_launch: bool = False
    capabilities: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine_id": self.engine_id,
            "display_name": self.display_name,
            "online": self.online,
            "url": self.url,
            "models": self.models,
            "active_model": self.active_model,
            "can_launch": self.can_launch,
            "capabilities": self.capabilities,
            "error": self.error,
        }


class ImageEngine(ABC):
    engine_id: str
    display_name: str

    @abstractmethod
    def check_health(self) -> EngineStatus:
        raise NotImplementedError

    @abstractmethod
    def list_models(self) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def get_progress(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def generate(self, req: GenerationRequest, cancel_event: Any | None = None) -> GenerationResult:
        raise NotImplementedError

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
        raise NotImplementedError(f"{self.display_name} 尚未支援獨立放大操作")

    @abstractmethod
    def interrupt(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def launch_local(self) -> tuple[bool, str]:
        raise NotImplementedError
