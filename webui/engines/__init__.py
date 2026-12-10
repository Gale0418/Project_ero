"""Image generation engine adapters (SD WebUI + ComfyUI)."""

from .base import EngineStatus, GenerationRequest, GenerationResult, ImageEngine
from .comfyui import ComfyUIEngine
from .sd_webui import SDWebUIEngine

__all__ = [
    "EngineStatus",
    "GenerationRequest",
    "GenerationResult",
    "ImageEngine",
    "SDWebUIEngine",
    "ComfyUIEngine",
]
