"""Idempotent helper to map D:\\AI\\webui models into ComfyUI via extra_model_paths.yaml."""

from __future__ import annotations

from pathlib import Path
import sys

DEFAULT_COMFYUI_DIR = Path(r"D:\AI\ComfyUI\ComfyUI_windows_portable\ComfyUI")
DEFAULT_WEBUI_DIR = Path(r"D:\AI\webui")

YAML_TEMPLATE = """# Auto-configured by Project Ero Atelier (non-destructive shared models)
a1111_shared:
    base_path: {webui_path}
    checkpoints: models/Stable-diffusion
    configs: models/Stable-diffusion
    vae: models/VAE
    loras: |
        models/Lora
        models/LyCORIS
    upscale_models: |
        models/ESRGAN
        models/RealESRGAN
    embeddings: embeddings
    hypernetworks: models/hypernetworks
    controlnet: models/ControlNet
"""


def setup_shared_models(
    comfyui_dir: Path = DEFAULT_COMFYUI_DIR,
    webui_dir: Path = DEFAULT_WEBUI_DIR,
    overwrite: bool = False,
) -> tuple[bool, str]:
    target = comfyui_dir / "extra_model_paths.yaml"
    if not comfyui_dir.is_dir():
        return False, f"ComfyUI directory not found: {comfyui_dir}"
    if not webui_dir.is_dir():
        return False, f"SD WebUI directory not found: {webui_dir}"
    if target.exists() and not overwrite:
        return True, f"Skipped: {target} already exists"

    content = YAML_TEMPLATE.format(webui_path=webui_dir.as_posix() + "/")
    target.write_text(content, encoding="utf-8", newline="\n")
    return True, f"Created {target} -> {webui_dir}"


if __name__ == "__main__":
    ok, msg = setup_shared_models()
    print(msg)
    sys.exit(0 if ok else 1)
