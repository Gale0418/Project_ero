"""Read-only plugin & built-in Forge extension advisor (never auto-downloads or executes)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import requests

from .config import SD_WEBUI_DIR

BUILTIN_HIGHLIGHTS: list[dict[str, str]] = [
    {
        "id": "sd_forge_controlnet",
        "name": "ControlNet Integrated",
        "status": "已內建於 Forge",
        "desc": "支援 OpenPose、Canny、Inpaint 與 Union SDXL 鎖定姿勢構圖（你本機已有 xinsir-openpose 與 union 模型）。",
    },
    {
        "id": "sd_forge_ipadapter",
        "name": "IP-Adapter (Forge 內建)",
        "status": "已內建於 Forge",
        "desc": "以參考圖維持人物畫風與臉部一致性，不需額外安裝外掛。",
    },
    {
        "id": "sd_forge_multidiffusion",
        "name": "MultiDiffusion / Tiled Diffusion",
        "status": "已內建於 Forge",
        "desc": "低顯存分塊生成超大解析度圖，3060 12GB 也能穩定出超清海報。",
    },
    {
        "id": "sd_forge_dynamic_thresholding",
        "name": "Dynamic Thresholding (CFG-Fix)",
        "status": "已內建於 Forge",
        "desc": "高 CFG 防過曝與色彩飽和度修正（已在 Atelier 右側開關支援）。",
    },
    {
        "id": "sd_forge_freeu",
        "name": "FreeU Integrated",
        "status": "已內建於 Forge",
        "desc": "免訓練改善細節紋理與光影層次。",
    },
]

CURATED_GITHUB_RECOMMENDATIONS: list[dict[str, Any]] = [
    {
        "name": "Bing-su/adetailer",
        "stars": 5000,
        "installed": True,
        "summary": "自動偵測並重繪臉部、手部與人物細節（你已安裝）。",
        "url": "https://github.com/Bing-su/adetailer",
    },
    {
        "name": "DominikDoom/a1111-sd-webui-tagcomplete",
        "stars": 3000,
        "installed": True,
        "summary": "Danbooru / e621 自動補全標籤神器（你已安裝）。",
        "url": "https://github.com/DominikDoom/a1111-sd-webui-tagcomplete",
    },
    {
        "name": "lllyasviel/sd-forge-layerdiffuse",
        "stars": 4200,
        "installed": False,
        "summary": "生成真正帶透明背景 Alpha 通道的立繪與素材，做遊戲超方便。",
        "url": "https://github.com/lllyasviel/sd-forge-layerdiffuse",
    },
    {
        "name": "hako-mikan/sd-webui-regional-prompter",
        "stars": 2700,
        "installed": False,
        "summary": "分區域指定提示詞，雙人構圖不串色、不混裝。",
        "url": "https://github.com/hako-mikan/sd-webui-regional-prompter",
    },
    {
        "name": "Haoming02/sd-forge-couple",
        "stars": 700,
        "installed": False,
        "summary": "Forge 專用的雙人／多人分區提示詞外掛，輕量快速。",
        "url": "https://github.com/Haoming02/sd-forge-couple",
    },
]


def list_local_extensions(webui_dir: Path = SD_WEBUI_DIR) -> dict[str, list[str]]:
    ext_dir = Path(webui_dir) / "extensions"
    builtin_dir = Path(webui_dir) / "extensions-builtin"
    installed = sorted([d.name for d in ext_dir.iterdir() if d.is_dir()]) if ext_dir.is_dir() else []
    builtin = sorted([d.name for d in builtin_dir.iterdir() if d.is_dir()]) if builtin_dir.is_dir() else []
    return {"installed": installed, "builtin": builtin}


def search_recommended_plugins(
    query: str = "",
    *,
    limit: int = 8,
    webui_dir: Path = SD_WEBUI_DIR,
) -> dict[str, Any]:
    local = list_local_extensions(webui_dir)
    installed_low = {x.lower() for x in local["installed"]}

    q = (query or "").strip()
    remote_hits: list[dict[str, Any]] = []
    if q:
        try:
            search_q = f"{q} (sd-webui OR sd-forge OR comfyui OR stable-diffusion-webui) in:name,description"
            resp = requests.get(
                "https://api.github.com/search/repositories",
                params={"q": search_q, "sort": "stars", "order": "desc", "per_page": max(5, min(20, limit * 2))},
                headers={"Accept": "application/vnd.github+json", "User-Agent": "ProjectEroAtelier/3.5"},
                timeout=4.0,
            )
            if resp.ok:
                sd_markers = ("webui", "forge", "comfy", "diffusion", "sdxl", "lora", "adetailer", "controlnet")
                for item in resp.json().get("items") or []:
                    full_name = str(item.get("full_name") or "")
                    desc = str(item.get("description") or "")
                    combined = f"{full_name} {desc}".lower()
                    if not any(m in combined for m in sd_markers):
                        continue
                    repo_short = full_name.split("/")[-1].lower()
                    remote_hits.append(
                        {
                            "name": full_name,
                            "stars": int(item.get("stargazers_count") or 0),
                            "installed": repo_short in installed_low,
                            "summary": desc[:140],
                            "url": str(item.get("html_url") or ""),
                        }
                    )
                    if len(remote_hits) >= limit:
                        break
        except Exception:
            pass

    if not remote_hits:
        q_low = q.lower()
        curated = [
            {
                **c,
                "installed": c["name"].split("/")[-1].lower() in installed_low or c["installed"],
            }
            for c in CURATED_GITHUB_RECOMMENDATIONS
            if not q_low or q_low in c["name"].lower() or q_low in c["summary"].lower()
        ]
        remote_hits = curated[:limit]

    return {
        "local_extensions": local["installed"],
        "builtin_highlights": BUILTIN_HIGHLIGHTS,
        "recommendations": remote_hits,
    }
