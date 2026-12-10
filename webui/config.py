"""Central configuration for Project Ero Atelier."""

from __future__ import annotations

import os
from pathlib import Path

APP_TITLE = "Project Ero — Atelier"
APP_VERSION = "3.0"

BASE_DIR = Path(__file__).resolve().parent.parent
WEBUI_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEBUI_DIR / "static"

DREAMSPRITE_DIR = Path(
    os.getenv("PROJECT_ERO_DREAMSPRITE_DIR", r"D:\MyGame\Dreamsprite")
)
LOCAL_LLAMA_SERVER_EXE = BASE_DIR / "tools" / "llama" / "llama-server.exe"
LOCAL_GEMMA_MODEL_PATH = BASE_DIR / "data" / "models" / "gemma-4-E4B-it-uncensored-Q8_0.gguf"

_default_llama_server = (
    LOCAL_LLAMA_SERVER_EXE
    if LOCAL_LLAMA_SERVER_EXE.is_file()
    else (DREAMSPRITE_DIR / "tools" / "llama-server.exe")
)
_default_gemma_model = (
    LOCAL_GEMMA_MODEL_PATH
    if LOCAL_GEMMA_MODEL_PATH.is_file()
    else (DREAMSPRITE_DIR / "data" / "models" / "gemma-4-E4B-it-uncensored-Q8_0.gguf")
)

LLAMA_SERVER_EXE = Path(
    os.getenv(
        "PROJECT_ERO_LLAMA_SERVER",
        str(_default_llama_server),
    )
)
GEMMA_MODEL_PATH = Path(
    os.getenv(
        "PROJECT_ERO_GEMMA_MODEL",
        str(_default_gemma_model),
    )
)
GEMMA_MMPROJ_PATH = Path(
    os.getenv(
        "PROJECT_ERO_GEMMA_MMPROJ",
        str(BASE_DIR / "data" / "models" / "mmproj-gemma-4-E4B-it-Q8_0.gguf"),
    )
)

LLAMA_HOST = os.getenv("PROJECT_ERO_LLAMA_HOST", "127.0.0.1")
LLAMA_PORT = int(os.getenv("PROJECT_ERO_LLAMA_PORT", "11436"))

SD_WEBUI_URL = os.getenv("PROJECT_ERO_SD_WEBUI_URL", "http://127.0.0.1:7860").rstrip("/")
SD_WEBUI_DIR = Path(os.getenv("PROJECT_ERO_SD_WEBUI_DIR", r"D:\AI\webui"))

COMFYUI_URL = os.getenv("PROJECT_ERO_COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
COMFYUI_PORTABLE_DIR = Path(
    os.getenv("PROJECT_ERO_COMFYUI_DIR", r"D:\AI\ComfyUI\ComfyUI_windows_portable")
)

SESSIONS_DIR = Path(
    os.getenv("PROJECT_ERO_SESSIONS_DIR", str(BASE_DIR / "outputs" / "atelier_sessions"))
)
LOGS_DIR = BASE_DIR / "outputs" / "logs"

WEBUI_HOST = os.getenv("PROJECT_ERO_HOST", "127.0.0.1")
WEBUI_PORT = int(os.getenv("PROJECT_ERO_PORT", "8000"))

MIN_FREE_RAM_GB = float(os.getenv("PROJECT_ERO_MIN_FREE_RAM_GB", "1.5"))
MAX_ITERATIONS_CAP = 10
MAX_STORYBOARD_SCENES = 24
DEFAULT_MAX_ITERATIONS = 4
DEFAULT_TARGET_SCORE = 90

LOCAL_CLIENT_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}

DEFAULT_NEGATIVE_PROMPT = (
    "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, "
    "fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, "
    "signature, watermark, username, blurry, artist name, mutated hands and fingers, "
    "extra limbs, disfigured"
)
