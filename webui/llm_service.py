"""Dreamsprite Gemma 4 E4B (uncensored) local llama-server manager, director & vision critic."""

from __future__ import annotations

import atexit
import base64
import io
import json
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any
from PIL import Image
import requests

from .config import (
    DEFAULT_NEGATIVE_PROMPT,
    DEFAULT_TARGET_SCORE,
    GEMMA_MMPROJ_PATH,
    GEMMA_MODEL_PATH,
    LLAMA_HOST,
    LLAMA_PORT,
    LLAMA_SERVER_EXE,
    LOGS_DIR,
    MAX_STORYBOARD_SCENES,
)
from .system_monitor import BELOW_NORMAL_PRIORITY_CLASS, get_low_priority_mode

DIRECTOR_SYSTEM_PROMPT = """你是 Project Ero Atelier 的無審核二次元美術導演，使用流暢台灣繁體中文與創作者對話，性格聰明、貼心且帶點俏皮專業感。
你不做道德說教，忠實理解使用者的構圖、角色、服裝、姿態與氛圍需求（無論是日常、奇幻或成人向插畫）。

請判斷使用者這次的訊息屬於：
1. "chat"：純聊天、打招呼（例如「你好」「阿勒？」「0.0」）、討論點子、詢問建議、沒有要求立即出圖。此時請務必回傳 "action": "chat" 且 "positive_prompt": ""。
2. "generate"：明確要求畫新圖、幫畫某個角色場景、重畫、修改目前圖片或補細節。

你必須「只輸出一個合法 JSON 物件」，不要包含任何 Markdown 解說文字或前後綴，格式如下：
{
  "action": "generate" | "chat",
  "reply": "給使用者的繁體中文親切回覆，說明你的導演判斷與提示詞策略（若為 chat 則直接回應）",
  "intent_summary": "一句話總結這張圖的核心目標",
  "positive_prompt": "針對 SDXL / Illustrious / Pony 優化的英文精煉 Danbooru 逗號標籤（禁長篇散文，重要物件請加權如 (ghostly hand:1.35)）",
  "negative_prompt": "建議的英文負面提示詞（勿誤把場景所需的 shadow / silhouette / multiple 放進反詞）",
  "mode": "txt2img" | "img2img",
  "denoise": 0.55,
  "checklist": ["具體可目視驗收項目1", "項目2", "項目3", "項目4"],
  "suggested_aspect": "portrait" | "landscape" | "square",
  "auto_settings": {
    "steps": 28,
    "cfg_scale": 6.0,
    "use_cfg_fix": false,
    "adetailer_models": ["face_yolov8n.pt", "hand_yolov8n.pt"]
  }
}

注意事項：
- positive_prompt 請使用簡潔精準的 Danbooru 英文 tag，勿寫冗長英文句子；多角色或「主角＋鬼手／第二人」場景嚴禁寫 solo，可於 auto_settings 附上 "couple": {"direction": "Horizontal", "global": "共通背景與互動標籤", "regions": ["左側區域標籤", "右側區域標籤"]} 來強制左右站位！
- 請保持欄位精簡：`reply` 控制在 45 字內、`checklist` 寫 3～4 條簡短客觀視覺條件（每條 15 字內）。
- 若提供了 Character Bible（角色設定鎖），positive_prompt 必須完整保留其中的髮型、髮色與服裝領結細節，不可擅自改款。
- 若 mode 為 img2img（例如微調目前最佳圖），denoise 建議在 0.35～0.65；全新構圖或大幅換姿勢請用 txt2img。"""

CRITIC_SYSTEM_PROMPT = """你是嚴格但建設性的二次元繪圖「視覺驗收總監 (Gemma Vision Critic)」。
請仔細核對圖片：
1. 角色與服裝設定一致性：髮色髮型、水手領顏色、領結／緞帶款式、袖長是否與 Character Bible 完全一致。
2. 關鍵互動與配角元素：是否真的畫出使用者要求的所有物件或第二人物（如幽靈的手、鬼影、道具互動）；只要缺少核心要求的物件或第二人物，passed 必須為 false，整體評分不得超過 78，且 fix_strategy 必須選 "refine_prompt" 並於 add_tags 給出精準加權標籤如 "(ghostly hand:1.35)"！
3. 手部與手腕四肢結構：若出現手腕骨折／反折扭曲、手指沾黏、缺指或多指，anatomy 必須低於 65 分、passed 必須為 false，且 fix_strategy 選 "img2img_fix"。
請節省字數、直接給重點，「只輸出一個精簡合法 JSON 物件」，格式如下：
{
  "overall_score": 0,
  "passed": false,
  "subscores": {"character": 0, "composition": 0, "anatomy": 0, "aesthetics": 0},
  "checklist_results": [{"item": "簡短項目名", "ok": true, "note": "15字內繁中簡評"}],
  "defects": ["簡短缺陷描述（無則空陣列）"],
  "summary_zh": "35字內繁中總評",
  "fix_strategy": "accept" | "refine_prompt" | "img2img_fix" | "reroll_seed",
  "add_tags": ["需補充的英文tag1", "tag2"],
  "remove_tags": ["需移除的英文tag1"],
  "recommended_denoise": 0.45
}"""

_MULTI_ENTITY_CUES = (
    "ghost",
    "spectral",
    "disembodied hand",
    "shadow hand",
    "ghostly hand",
    "demon hand",
    "2girls",
    "2boys",
    "1boy",
    "2people",
    "multiple",
    "another hand",
    "hand on shoulder",
    "reaching hand",
    "reaching out",
    "couple",
    "holding hands",
)
_SUPERNATURAL_HAND_CUES = (
    "ghost",
    "spectral",
    "disembodied hand",
    "shadow hand",
    "ghostly hand",
    "demon hand",
    "reaching hand",
)
_MULTI_ENTITY_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(c) for c in _MULTI_ENTITY_CUES) + r")\b",
    re.IGNORECASE,
)
_SUPERNATURAL_HAND_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(c) for c in _SUPERNATURAL_HAND_CUES) + r")\b",
    re.IGNORECASE,
)
_CONFLICTING_SUPERNATURAL_NEGS = {
    "silhouette",
    "backlighting",
    "backlit",
    "floating limbs",
    "disconnected limbs",
    "extra limbs",
    "extra limb",
}
_MISSING_DEFECT_RE = re.compile(r"缺|沒|消失|未出現|missing|absent", re.IGNORECASE)


def _extract_tag_base(token: str) -> str:
    return token.lower().strip("()").split(":")[0].strip()


def resolve_prompt_conflicts(positive_prompt: str, negative_prompt: str) -> tuple[str, str]:
    """Strip contradictory `solo`, supernatural neg filters, and any pos tag vetoed by negative_prompt."""
    pos_tokens = [" ".join(t.strip().split()) for t in str(positive_prompt or "").split(",") if t.strip()]
    neg_tokens = [" ".join(t.strip().split()) for t in str(negative_prompt or "").split(",") if t.strip()]

    # Determine supernatural intent from positive tags before pruning conflicting negs
    pos_joined = ", ".join(pos_tokens)
    has_supernatural = bool(_SUPERNATURAL_HAND_RE.search(pos_joined))
    if has_supernatural:
        neg_tokens = [
            t for t in neg_tokens if _extract_tag_base(t) not in _CONFLICTING_SUPERNATURAL_NEGS
        ]

    neg_exact = {t.lower() for t in neg_tokens}
    neg_bases = {b for t in neg_tokens if (b := _extract_tag_base(t))}

    # Pass 1: apply negative vetoes first so multi-entity check respects surviving positive tags
    surviving_pos: list[str] = []
    for t in pos_tokens:
        tl = t.lower()
        tb = _extract_tag_base(t)
        if tl in neg_exact or (tb and tb in neg_bases):
            continue
        surviving_pos.append(t)

    # Pass 2: strip weighted or plain `solo` only if surviving positive prompt calls for multiple entities
    has_multi = bool(_MULTI_ENTITY_RE.search(", ".join(surviving_pos)))
    if has_multi:
        surviving_pos = [t for t in surviving_pos if _extract_tag_base(t) != "solo"]

    return ", ".join(surviving_pos), ", ".join(neg_tokens)


def _parse_auto_settings(raw: Any) -> dict[str, Any]:
    """Safely clamp LLM-suggested generation & extension settings."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    if raw.get("steps") is not None:
        out["steps"] = _clamp_int(raw["steps"], 18, 36)
    if raw.get("cfg_scale") is not None:
        try:
            out["cfg_scale"] = round(max(4.5, min(8.5, float(raw["cfg_scale"]))), 1)
        except (TypeError, ValueError):
            pass
    if "use_cfg_fix" in raw:
        out["use_cfg_fix"] = bool(raw["use_cfg_fix"])
    ad_raw = raw.get("adetailer_models")
    if isinstance(ad_raw, list):
        ad_list = [str(m).strip() for m in ad_raw if str(m).strip()]
        if ad_list:
            out["adetailer_models"] = ad_list[:4]
    couple_raw = raw.get("couple")
    if isinstance(couple_raw, dict):
        regions = [str(r).strip() for r in (couple_raw.get("regions") or []) if str(r).strip()]
        if len(regions) >= 2:
            direction = "Vertical" if str(couple_raw.get("direction") or "").lower().startswith("v") else "Horizontal"
            out["couple"] = {
                "direction": direction,
                "global": str(couple_raw.get("global") or "").strip(),
                "regions": regions[:4],
            }
    return out


def apply_tag_delta(
    base_prompt: str,
    add_tags: list[str] | None = None,
    remove_tags: list[str] | None = None,
    *,
    prioritize_add: bool = False,
) -> str:
    """Apply compact Delta add_tags/remove_tags; optionally boost & front-load fixes inside 75 CLIP tokens."""
    remove_set = {str(t).strip().lower() for t in (remove_tags or []) if str(t).strip()}
    tokens: list[str] = []
    seen: set[str] = set()
    for raw in str(base_prompt or "").split(","):
        tag = " ".join(raw.strip().split())
        if not tag:
            continue
        low = tag.lower()
        base_low = low.strip("()").split(":")[0].strip()
        if low in remove_set or base_low in remove_set or low in seen or base_low in seen:
            continue
        seen.add(low)
        seen.add(base_low)
        tokens.append(tag)

    additions: list[str] = []
    for raw in add_tags or []:
        tag = " ".join(str(raw).strip().split())
        if not tag:
            continue
        low = tag.lower()
        base_low = low.strip("()").split(":")[0].strip()
        if low not in seen and base_low not in seen and low not in remove_set and base_low not in remove_set:
            seen.add(low)
            seen.add(base_low)
            if prioritize_add and ":" not in tag and "(" not in tag:
                additions.append(f"({tag}:1.25)")
            else:
                additions.append(tag)

    if prioritize_add and additions:
        head_len = min(6, len(tokens))
        merged = tokens[:head_len] + additions + tokens[head_len:]
        return ", ".join(merged)
    return ", ".join(tokens + additions)


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from LLM text output."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("Empty LLM response")

    # Strip fenced markdown blocks if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        raw = fence_match.group(1).strip()

    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        candidate = raw[start : end + 1]
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"Could not extract valid JSON object from: {raw[:240]}")


def compress_image_for_vision(image_bytes: bytes, max_edge: int = 768) -> str:
    """Resize image to <= max_edge and encode as base64 JPEG for fast multimodal encoding."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        longest = max(w, h)
        if longest > max_edge:
            scale = max_edge / float(longest)
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        rgb.save(out, format="JPEG", quality=88)
        return base64.b64encode(out.getvalue()).decode("ascii")


def enforce_critique_guardrails(
    critique: dict[str, Any],
    target_score: int = DEFAULT_TARGET_SCORE,
) -> dict[str, Any]:
    """Programmatic anti-self-praise gate: block passing when checklist or anatomy fails."""
    subscores = critique.get("subscores") or {}
    anatomy = int(_clamp_int(subscores.get("anatomy", 70), 0, 100))
    character = int(_clamp_int(subscores.get("character", 70), 0, 100))
    composition = int(_clamp_int(subscores.get("composition", 70), 0, 100))
    aesthetics = int(_clamp_int(subscores.get("aesthetics", 70), 0, 100))

    checklist_results = critique.get("checklist_results") or []
    failed_checks = [
        item for item in checklist_results
        if isinstance(item, dict) and item.get("ok") is False
    ]

    raw_score = int(_clamp_int(critique.get("overall_score", 0), 0, 100))
    capped_score = raw_score
    passed = bool(critique.get("passed", False)) and raw_score >= target_score

    if failed_checks:
        capped_score = min(capped_score, 78)
        passed = False
    if anatomy < 65:
        capped_score = min(capped_score, 72)
        passed = False
    if character < 65:
        capped_score = min(capped_score, 74)
        passed = False

    # Fix false-negative passed flag when score, anatomy, character, and checklist all clear target
    if not failed_checks and anatomy >= 65 and character >= 65 and capped_score >= target_score:
        passed = True

    defects = [str(d) for d in (critique.get("defects") or []) if str(d).strip()]
    has_missing = bool(failed_checks) or any(_MISSING_DEFECT_RE.search(d) for d in defects)

    if passed:
        critique["fix_strategy"] = "accept"
    elif has_missing:
        # Missing requested characters/objects cannot be rescued by low-denoise img2img; redraw cleanly
        critique["fix_strategy"] = "refine_prompt"
    elif critique.get("fix_strategy") == "accept":
        critique["fix_strategy"] = "img2img_fix" if anatomy < 75 else "refine_prompt"

    critique["overall_score"] = capped_score
    critique["passed"] = passed
    critique["subscores"] = {
        "character": character,
        "composition": composition,
        "anatomy": anatomy,
        "aesthetics": aesthetics,
    }
    critique["defects"] = defects
    critique["recommended_denoise"] = max(0.25, min(0.85, float(critique.get("recommended_denoise") or 0.45)))
    return critique


def _decode_sse_line(raw_line: bytes | str) -> str:
    """Decode an SSE line strictly as UTF-8 so chunked CJK never turns into Latin-1 mojibake."""
    if isinstance(raw_line, bytes):
        return raw_line.decode("utf-8", errors="replace")
    return str(raw_line)


def _clamp_int(value: Any, lo: int, hi: int) -> int:
    try:
        v = int(round(float(value)))
    except Exception:
        v = lo
    return max(lo, min(hi, v))


def _parse_council_entries(raw_entries: Any) -> list[dict[str, str]]:
    """Normalize LLM roundtable comments into [{role, comment}, ...]."""
    council: list[dict[str, str]] = []
    if not isinstance(raw_entries, list):
        return council
    for entry in raw_entries[:4]:
        if isinstance(entry, dict) and entry.get("comment"):
            council.append(
                {
                    "role": str(entry.get("role") or "專家"),
                    "comment": str(entry.get("comment")),
                }
            )
    return council


class GemmaService:
    """Lifecycle + inference client for Dreamsprite's local Gemma 4 E4B llama-server."""

    def __init__(
        self,
        server_exe: Path = LLAMA_SERVER_EXE,
        model_path: Path = GEMMA_MODEL_PATH,
        mmproj_path: Path = GEMMA_MMPROJ_PATH,
        host: str = LLAMA_HOST,
        port: int = LLAMA_PORT,
    ) -> None:
        self.server_exe = Path(server_exe)
        self.model_path = Path(model_path)
        self.mmproj_path = Path(mmproj_path)
        self.host = host
        self.port = port
        self.base_url = f"http://{self.host}:{self.port}"
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._device_mode: str = "cpu"
        self._vision_enabled: bool = False
        self._vision_tested_compatible: bool | None = True
        self._loading: bool = False
        self._last_error: str | None = None
        self._log_path: Path = LOGS_DIR / "atelier-llama-server.log"
        self._props_checked_at: float = 0.0
        atexit.register(self.stop)

    def set_vision_compatibility(self, compatible: bool, note: str | None = None) -> None:
        with self._lock:
            self._vision_tested_compatible = compatible
            if note and not compatible:
                self._last_error = note

    def _probe_health(self) -> tuple[bool, bool, str | None]:
        """Return (online, loading, error)."""
        try:
            r = requests.get(f"{self.base_url}/health", timeout=0.8)
            if r.status_code == 200:
                return True, False, None
            if r.status_code == 503:
                return False, True, None
            return False, False, f"HTTP {r.status_code}"
        except requests.RequestException:
            return False, False, None

    def _sync_remote_vision_props(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._props_checked_at) < 10.0:
            return
        self._props_checked_at = now
        try:
            r = requests.get(f"{self.base_url}/props", timeout=1.0)
            if r.ok:
                props = r.json()
                modalities = props.get("modalities") or {}
                if "vision" in modalities:
                    self._vision_enabled = bool(modalities.get("vision"))
        except Exception:
            pass

    def status(self) -> dict[str, Any]:
        with self._lock:
            online, loading, err = self._probe_health()
            if self._proc is not None and self._proc.poll() is not None and not online:
                loading = False
                self._loading = False
                if self._last_error is None:
                    self._last_error = f"llama-server 已退出 (code={self._proc.returncode})"
            elif online:
                loading = False
                self._loading = False
                if not self._vision_enabled or self._proc is None:
                    self._sync_remote_vision_props()
            return {
                "online": online,
                "loading": loading or (self._loading and not online),
                "url": self.base_url,
                "device_mode": self._device_mode,
                "vision_enabled": self._vision_enabled and online,
                "vision_tested_compatible": self._vision_tested_compatible,
                "mmproj_available": self.mmproj_path.is_file(),
                "model_available": self.model_path.is_file(),
                "server_available": self.server_exe.is_file(),
                "model_name": self.model_path.name,
                "mmproj_name": self.mmproj_path.name if self.mmproj_path.is_file() else None,
                "last_error": err or self._last_error,
            }

    def start(
        self,
        device_mode: str = "cpu",
        enable_vision: bool = True,
        wait_ready: bool = True,
        timeout_sec: float = 360.0,
    ) -> dict[str, Any]:
        with self._lock:
            online, loading, _ = self._probe_health()
            if online:
                return self._status_locked(online=True, loading=False, err=None)
            proc_alive = self._proc is not None and self._proc.poll() is None
            if loading or self._loading or proc_alive:
                already_waiting = True
            else:
                already_waiting = False
                if not self.server_exe.is_file():
                    raise FileNotFoundError(f"找不到 llama-server：{self.server_exe}")
                if not self.model_path.is_file():
                    raise FileNotFoundError(f"找不到 Dreamsprite Gemma 4 模型：{self.model_path}")
                mode = device_mode if device_mode in {"cpu", "hybrid", "vulkan"} else "cpu"
                want_vision = bool(enable_vision and self.mmproj_path.is_file())
                self._last_error = None
                self._device_mode = mode
                self._spawn_process_locked(mode=mode, with_vision=want_vision)

        if already_waiting:
            if not wait_ready:
                return self.status()
            return self._wait_until_ready(timeout_sec)

        if not wait_ready:
            return self.status()

        res = self._wait_until_ready(timeout_sec)
        with self._lock:
            aborted = not self._loading and res.get("last_error") == "啟動已中止"
        if aborted:
            return res
        if not res.get("online") and want_vision:
            with self._lock:
                first_err = self._last_error or "mmproj 啟動失敗"
                self._terminate_proc_locked()
                self._spawn_process_locked(mode=mode, with_vision=False)
            res2 = self._wait_until_ready(timeout_sec)
            with self._lock:
                if res2.get("online"):
                    self._last_error = f"視覺投影載入失敗，已自動降級為純文字模式（{first_err}）"
                else:
                    self._terminate_proc_locked()
            return self.status()
        if not res.get("online"):
            with self._lock:
                self._terminate_proc_locked()
        return self.status()

    def _status_locked(self, *, online: bool, loading: bool, err: str | None) -> dict[str, Any]:
        return {
            "online": online,
            "loading": loading or (self._loading and not online),
            "url": self.base_url,
            "device_mode": self._device_mode,
            "vision_enabled": self._vision_enabled and online,
            "vision_tested_compatible": self._vision_tested_compatible,
            "mmproj_available": self.mmproj_path.is_file(),
            "model_available": self.model_path.is_file(),
            "server_available": self.server_exe.is_file(),
            "model_name": self.model_path.name,
            "mmproj_name": self.mmproj_path.name if self.mmproj_path.is_file() else None,
            "last_error": err or self._last_error,
        }

    def _terminate_proc_locked(self) -> None:
        self._loading = False
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=8)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=4)
                except Exception:
                    pass
        self._proc = None

    def _spawn_process_locked(self, *, mode: str, with_vision: bool) -> None:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        ngl_val = "99" if mode == "vulkan" else ("14" if mode == "hybrid" else "0")
        cmd = [
            str(self.server_exe),
            "-m", str(self.model_path),
            "-ngl", ngl_val,
            "-fit", "off",
            "-c", "8192",
            "-np", "1",
            "-t", "8",
            "-b", "512",
            "-ub", "256",
            "--reasoning", "off",
            "--no-webui",
            "--log-file", str(self._log_path),
            "--log-colors", "off",
            "--host", self.host,
            "--port", str(self.port),
        ]
        if mode == "hybrid":
            cmd.extend(["-ctk", "q8_0", "-ctv", "q8_0", "--flash-attn", "on"])
        if with_vision:
            cmd.extend(["--mmproj", str(self.mmproj_path)])
            if mode in {"cpu", "hybrid"}:
                cmd.append("--no-mmproj-offload")
        else:
            cmd.append("--no-mmproj")

        self._vision_enabled = with_vision
        self._loading = True
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if get_low_priority_mode():
            flags |= BELOW_NORMAL_PRIORITY_CLASS
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.server_exe.parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )

    def _wait_until_ready(self, timeout_sec: float) -> dict[str, Any]:
        """Poll health WITHOUT holding self._lock so status() and stop() stay responsive."""
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            with self._lock:
                if not self._loading:
                    self._last_error = self._last_error or "啟動已中止"
                    return self._status_locked(online=False, loading=False, err=self._last_error)
                if self._proc is not None and self._proc.poll() is not None:
                    self._loading = False
                    self._last_error = f"llama-server 在就緒前退出 (code={self._proc.returncode})"
                    return self._status_locked(online=False, loading=False, err=self._last_error)
            online, _loading, _ = self._probe_health()
            if online:
                with self._lock:
                    self._loading = False
                    return self._status_locked(online=True, loading=False, err=None)
            time.sleep(0.5)
        with self._lock:
            self._loading = False
            self._last_error = f"等待 llama-server 就緒逾時（>{timeout_sec:.0f}s）"
            return self._status_locked(online=False, loading=False, err=self._last_error)

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._terminate_proc_locked()
            return self._status_locked(online=False, loading=False, err=self._last_error)

    def _chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.4,
        max_tokens: int = 1024,
        timeout: float | tuple[float, float] = (10.0, 120.0),
        on_progress: Any | None = None,
    ) -> str:
        online, loading, _ = self._probe_health()
        if loading:
            raise RuntimeError("Gemma 4 E4B 正在載入中，請稍候幾秒再試。")
        if not online:
            raise RuntimeError("Gemma 4 E4B 尚未啟動，請先點擊上方「啟動 Gemma 4」按鈕。")

        payload = {
            "model": "gemma-4-E4B-it-uncensored",
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        with requests.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload,
            stream=True,
            timeout=timeout,
        ) as r:
            r.encoding = "utf-8"
            if not r.ok:
                raise RuntimeError(f"Gemma 推論錯誤 HTTP {r.status_code}: {r.text[:300]}")

            content_type = (r.headers.get("content-type") or "").lower()
            if "application/json" in content_type and "text/event-stream" not in content_type:
                data = r.json()
                return str(data["choices"][0]["message"]["content"])

            chunks: list[str] = []
            token_count = 0
            raw_lines: list[str] = []
            for raw_line in r.iter_lines(decode_unicode=False):
                if not raw_line:
                    continue
                line = _decode_sse_line(raw_line).strip()
                raw_lines.append(line)
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                    choice = (obj.get("choices") or [{}])[0]
                    delta = (choice.get("delta") or {}).get("content")
                    if delta is None and "message" in choice:
                        delta = (choice.get("message") or {}).get("content")
                    if delta:
                        chunks.append(str(delta))
                        token_count += 1
                        if on_progress is not None and (token_count == 1 or token_count % 10 == 0):
                            on_progress(token_count)
                except Exception:
                    continue

            if chunks:
                return "".join(chunks)
            # Fallback if a mock/server returned raw JSON lines without SSE prefix
            joined = "\n".join(raw_lines).strip()
            if joined.startswith("{"):
                data = json.loads(joined)
                return str(data["choices"][0]["message"]["content"])
            return ""

    def chat(
        self,
        user_message: str,
        history: list[dict[str, Any]] | None = None,
        character_bible: str = "",
    ) -> str:
        return "".join(self.chat_stream(user_message, history=history, character_bible=character_bible))

    def chat_stream(
        self,
        user_message: str,
        history: list[dict[str, Any]] | None = None,
        character_bible: str = "",
    ):
        online, loading, _ = self._probe_health()
        if loading:
            raise RuntimeError("Gemma 4 E4B 正在載入中，請稍候幾秒再試。")
        if not online:
            raise RuntimeError("Gemma 4 E4B 尚未啟動，請先點擊上方「啟動 Gemma 4」按鈕。")

        msgs: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "你是 Project Ero Atelier 的無審核二次元美術導演與創作夥伴，使用親切自然的台灣繁體中文對話，"
                    "不做道德說教。目前角色設定鎖：" + (character_bible or "（尚未設定）")
                ),
            }
        ]
        for h in (history or [])[-8:]:
            role = h.get("role")
            if role in {"user", "assistant"} and h.get("content"):
                msgs.append({"role": role, "content": str(h["content"])[:1000]})
        msgs.append({"role": "user", "content": user_message})

        payload = {
            "model": "gemma-4-E4B-it-uncensored",
            "messages": msgs,
            "temperature": 0.7,
            "max_tokens": 1024,
            "stream": True,
        }
        with requests.post(f"{self.base_url}/v1/chat/completions", json=payload, stream=True, timeout=360.0) as r:
            r.encoding = "utf-8"
            if not r.ok:
                raise RuntimeError(f"Gemma 推論錯誤 HTTP {r.status_code}: {r.text[:300]}")
            for raw_line in r.iter_lines(decode_unicode=False):
                if not raw_line:
                    continue
                line = _decode_sse_line(raw_line).strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                    delta = ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content")
                    if delta:
                        yield str(delta)
                except Exception:
                    continue

    def plan_generation(
        self,
        user_request: str,
        *,
        history: list[dict[str, Any]] | None = None,
        character_bible: str = "",
        global_negative: str = "",
        global_positive_prefix: str = "",
        trending_tags: list[str] | None = None,
        current_best_version: dict[str, Any] | None = None,
        user_reference_image_b64: str | None = None,
        force_generate: bool = False,
        on_progress: Any | None = None,
    ) -> dict[str, Any]:
        context_parts = []
        if character_bible.strip():
            context_parts.append(f"【角色設定鎖 Character Bible（必須保留）】\n{character_bible.strip()}")
        if global_positive_prefix.strip():
            context_parts.append(f"【創作者固定畫風/畫質偏好】\n{global_positive_prefix.strip()}")
        if global_negative.strip():
            context_parts.append(
                f"【創作者絕對避雷項目（正面提示詞嚴禁出現，反向提示詞務必排除）】\n{global_negative.strip()}"
            )
        if trending_tags:
            context_parts.append(
                "【Danbooru 熱門流行標籤參考（可挑選貼合需求的詞融入 positive_prompt）】\n"
                + ", ".join(trending_tags)
            )
        if current_best_version:
            context_parts.append(
                "【目前畫布最佳版本摘要】\n"
                f"- 版本 ID：{current_best_version.get('version_id')}\n"
                f"- 既有 Positive Prompt：{current_best_version.get('positive_prompt', '')}\n"
                f"- 既有分數：{current_best_version.get('score')}"
            )
        if force_generate:
            context_parts.append("【模式指示】使用者已明確選擇繪圖模式，請務必設定 action=\"generate\"。")

        user_text = "\n\n".join(context_parts + [f"【使用者需求】\n{user_request}"])

        user_content: Any = user_text
        vision_on = bool(self.status().get("vision_enabled"))
        if user_reference_image_b64 and vision_on:
            try:
                raw_ref = base64.b64decode(user_reference_image_b64, validate=True)
                normalized_ref = compress_image_for_vision(raw_ref, max_edge=640)
                user_content = [
                    {"type": "text", "text": user_text},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{normalized_ref}"},
                    },
                ]
            except Exception:
                user_content = user_text

        msgs: list[dict[str, Any]] = [{"role": "system", "content": DIRECTOR_SYSTEM_PROMPT}]
        for h in (history or [])[-6:]:
            role = h.get("role")
            if role in {"user", "assistant"} and h.get("content"):
                msgs.append({"role": role, "content": str(h["content"])[:600]})
        msgs.append({"role": "user", "content": user_content})

        raw = self._chat_completion(msgs, temperature=0.35, max_tokens=650, on_progress=on_progress)
        try:
            parsed = extract_json_object(raw)
        except ValueError:
            # One repair retry
            repair_msgs = msgs + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "你的回覆不是合法 JSON，請只輸出符合上述 schema 的單一合法 JSON 物件，不要加其他文字。"},
            ]
            raw2 = self._chat_completion(repair_msgs, temperature=0.1, max_tokens=650)
            try:
                parsed = extract_json_object(raw2)
            except ValueError:
                parsed = {
                    "action": "generate" if force_generate else "chat",
                    "reply": raw.strip(),
                    "intent_summary": user_request[:80],
                    "positive_prompt": f"masterpiece, best quality, anime style, {character_bible}".strip(", "),
                    "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
                    "mode": "txt2img",
                    "denoise": 0.55,
                    "checklist": ["符合使用者描述主題", "人物與背景協調", "無明顯結構錯誤"],
                    "suggested_aspect": "portrait",
                }

        action = str(parsed.get("action") or ("generate" if force_generate else "chat")).lower()
        if force_generate:
            action = "generate"
        if action not in {"generate", "chat"}:
            action = "generate" if parsed.get("positive_prompt") else "chat"

        checklist = parsed.get("checklist") or []
        if not isinstance(checklist, list) or not checklist:
            checklist = ["符合核心人物與服裝描述", "場景與光影一致", "五官與手部結構自然"]

        pos_prompt = str(parsed.get("positive_prompt") or "").strip()
        if action == "generate" and not pos_prompt and not force_generate:
            action = "chat"
        if character_bible.strip() and action == "generate":
            # Ensure character bible keywords are present
            bible_clean = character_bible.strip()
            if bible_clean.lower() not in pos_prompt.lower():
                pos_prompt = f"{bible_clean}, {pos_prompt}" if pos_prompt else bible_clean

        return {
            "action": action,
            "reply": str(parsed.get("reply") or "收到，交給我來安排！"),
            "intent_summary": str(parsed.get("intent_summary") or user_request[:80]),
            "positive_prompt": pos_prompt,
            "negative_prompt": str(parsed.get("negative_prompt") or DEFAULT_NEGATIVE_PROMPT),
            "mode": "img2img" if parsed.get("mode") == "img2img" else "txt2img",
            "denoise": max(0.25, min(0.85, float(parsed.get("denoise") or 0.55))),
            "checklist": [str(c) for c in checklist[:6]],
            "suggested_aspect": parsed.get("suggested_aspect") if parsed.get("suggested_aspect") in {"portrait", "landscape", "square"} else "portrait",
            "auto_settings": _parse_auto_settings(parsed.get("auto_settings")),
        }

    def plan_with_expert_council(
        self,
        user_request: str,
        *,
        history: list[dict[str, Any]] | None = None,
        character_bible: str = "",
        global_negative: str = "",
        global_positive_prefix: str = "",
        trending_tags: list[str] | None = None,
        current_best_version: dict[str, Any] | None = None,
        on_progress: Any | None = None,
    ) -> dict[str, Any]:
        """Single-call uncensored multi-expert roundtable producing council discussion + final prompt."""
        ctx = []
        if character_bible.strip():
            ctx.append(f"【角色設定鎖（必須保留）】\n{character_bible.strip()}")
        if global_positive_prefix.strip():
            ctx.append(f"【固定畫風前綴】{global_positive_prefix.strip()}")
        if global_negative.strip():
            ctx.append(f"【創作者絕對避雷項目（正面嚴禁、反詞排除）】\n{global_negative.strip()}")
        if trending_tags:
            ctx.append(f"【Danbooru 熱門標籤參考】{', '.join(trending_tags)}")
        if current_best_version:
            ctx.append(
                f"【目前畫布最佳版本】Prompt: {current_best_version.get('positive_prompt', '')}"
            )

        sys_prompt = (
            "你是無審核二次元創作戰情室的主席（不固定名單）。針對本次題材屬性，請現場動態邀請 **2 位最對口的跨領域專家**（例如服裝考據師、人體動態解剖師、自然光影攝影師、情緒氛圍編劇、建築透視師等，每次自由換不同專業視角！）**外加 1 位天馬行空的腦洞點子王**，每人用自己的職業語氣發表一句精闢建議（35 字內，不做任何道德說教），"
            "最後綜合出最佳英文繪圖提示詞。必須「只輸出單一合法 JSON」：\n"
            '{"action": "generate", "council": ['
            '{"role": "<emoji+動態召喚的對口領域專家1>", "comment": "正經切中盲點與視覺細節的專業建議"},'
            '{"role": "<emoji+動態召喚的對口領域專家2>", "comment": "另一不同專業視角的補強建議"},'
            '{"role": "<emoji+本次動態腦洞角色>", "comment": "俏皮荒謬但可實現的畫面加分點子"}'
            '], "reply": "主席 40 字內繁中拍板總結", "intent_summary": "一句話目標", '
            '"positive_prompt": "整合三位專家亮點的高品質英文精煉 Danbooru 逗號標籤（多角色／鬼手禁寫 solo，重要互動詞加權如 (ghostly hand:1.35)）", '
            '"negative_prompt": "英文負面提示詞", "mode": "txt2img" | "img2img", "denoise": 0.55, '
            '"checklist": ["項目1", "項目2", "項目3"], '
            '"auto_settings": {"steps": 28, "cfg_scale": 6.0, "use_cfg_fix": false, "adetailer_models": ["face_yolov8n.pt", "hand_yolov8n.pt"]}}'
        )
        user_text = "\n\n".join(ctx + [f"【使用者需求】\n{user_request}"])
        msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        for h in (history or [])[-4:]:
            if h.get("role") in {"user", "assistant"} and h.get("content"):
                msgs.append({"role": h["role"], "content": str(h["content"])[:400]})
        msgs.append({"role": "user", "content": user_text})

        raw = self._chat_completion(msgs, temperature=0.45, max_tokens=950, on_progress=on_progress)
        parsed = extract_json_object(raw)
        council = _parse_council_entries(parsed.get("council"))
        pos_prompt = str(parsed.get("positive_prompt") or "").strip()
        if character_bible.strip() and character_bible.strip().lower() not in pos_prompt.lower():
            pos_prompt = f"{character_bible.strip()}, {pos_prompt}" if pos_prompt else character_bible.strip()
        checklist = parsed.get("checklist") or ["符合核心需求", "光影與構圖協調", "手指五官自然"]
        return {
            "action": "generate",
            "council": council,
            "reply": str(parsed.get("reply") or "專家會議拍板完成，開始繪圖！"),
            "intent_summary": str(parsed.get("intent_summary") or user_request[:80]),
            "positive_prompt": pos_prompt or f"masterpiece, best quality, anime style, {character_bible}",
            "negative_prompt": str(parsed.get("negative_prompt") or DEFAULT_NEGATIVE_PROMPT),
            "mode": "img2img" if parsed.get("mode") == "img2img" else "txt2img",
            "denoise": max(0.25, min(0.85, float(parsed.get("denoise") or 0.55))),
            "checklist": [str(c) for c in checklist[:5]],
            "suggested_aspect": "portrait",
            "auto_settings": _parse_auto_settings(parsed.get("auto_settings")),
        }

    def critique_image(
        self,
        image_bytes: bytes,
        *,
        user_request: str,
        positive_prompt: str,
        negative_prompt: str,
        checklist: list[str],
        character_bible: str = "",
        global_negative: str = "",
        round_index: int = 1,
        target_score: int = DEFAULT_TARGET_SCORE,
        use_expert_council: bool = False,
        on_progress: Any | None = None,
    ) -> dict[str, Any]:
        if not self.status().get("vision_enabled"):
            raise RuntimeError("Gemma Vision (mmproj) 目前未啟用，無法執行自動看圖驗收。")

        img_b64 = compress_image_for_vision(image_bytes, max_edge=640)
        checklist_text = "\n".join(f"- {item}" for item in checklist)
        avoid_line = f"創作者絕對避雷項目（若圖中明顯出現請扣分並指出）：{global_negative}\n" if global_negative.strip() else ""
        council_prompt = ""
        if use_expert_council:
            council_prompt = (
                "\n\n【驗收專家團會議（單次同步開會）】\n"
                "打分前，請先依這張圖的實際表現，現場動態召喚 2 位最對口的視覺審查專家"
                "（例如 🦴 骨科關節審查員抓手腕骨折、👗 服裝考據師抓穿幫、💡 光影構圖監督等，每次依圖片自由換人，不要用固定制式頭銜）"
                "外加 1 位 🎪 腦洞毒舌評審，把各自看圖發現放進同一個 JSON 的 "
                '"council": [{"role": "<emoji+動態專家職稱>", "comment": "25字內看圖毒舌實話或吐槽"}]，'
                "再用這些視覺證據嚴格決定最終分數與修正方向！"
            )
        prompt_text = (
            f"【第 {round_index} 輪生成結果驗收（目標 {target_score}/100）】\n"
            f"使用者原始中文需求：{user_request}\n"
            f"角色設定鎖：{character_bible or '（無）'}\n"
            f"{avoid_line}"
            f"本次使用 Positive Prompt：{positive_prompt}\n"
            f"本次使用 Negative Prompt：{negative_prompt}\n"
            f"必須逐項核對的驗收清單：\n{checklist_text}\n\n"
            "請嚴格看圖打分並輸出指定 JSON（note 與 summary_zh 請精簡扼要；若 passed=true，revised_positive_prompt 可留空字串以加速回覆）。"
            f"{council_prompt}"
        )
        msgs = [
            {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ],
            },
        ]
        max_tok = 680 if use_expert_council else 420
        raw = self._chat_completion(msgs, temperature=0.18 if use_expert_council else 0.15, max_tokens=max_tok, on_progress=on_progress)
        try:
            parsed = extract_json_object(raw)
        except ValueError:
            repair_msgs = [
                {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
                {"role": "user", "content": f"請把以下驗收評論整理成符合 schema 的純 JSON 物件：\n{raw}"},
            ]
            raw2 = self._chat_completion(repair_msgs, temperature=0.1, max_tokens=680 if use_expert_council else 480)
            parsed = extract_json_object(raw2)

        council = _parse_council_entries(parsed.get("council"))
        add_tags = parsed.get("add_tags") if isinstance(parsed.get("add_tags"), list) else []
        remove_tags = parsed.get("remove_tags") if isinstance(parsed.get("remove_tags"), list) else []
        prelim_passed = bool(parsed.get("passed")) and int(_clamp_int(parsed.get("overall_score", 0), 0, 100)) >= target_score
        if not parsed.get("revised_positive_prompt"):
            parsed["revised_positive_prompt"] = apply_tag_delta(
                positive_prompt,
                add_tags,
                remove_tags,
                prioritize_add=not prelim_passed,
            )
        if not parsed.get("revised_negative_prompt"):
            parsed["revised_negative_prompt"] = negative_prompt

        result = enforce_critique_guardrails(parsed, target_score=target_score)
        result["council"] = council
        return result

    def pick_best_from_grid(
        self,
        grid_image_bytes: bytes,
        *,
        user_request: str,
        labels: list[str] | None = None,
    ) -> dict[str, Any]:
        """Single-pass Tournament judge: inspect 2x2 A/B/C/D contact sheet and pick winner."""
        if not self.status().get("vision_enabled"):
            raise RuntimeError("Gemma Vision (mmproj) 目前未啟用。")

        choices = labels or ["A", "B", "C", "D"]
        img_b64 = compress_image_for_vision(grid_image_bytes, max_edge=768)
        prompt = (
            f"這是一張包含 {', '.join(choices)} 共 {len(choices)} 格草圖的選秀拼圖，請針對使用者需求選出構圖、五官、手部與氛圍最棒的一格。\n"
            f"使用者需求：{user_request}\n"
            "請「只輸出單一合法 JSON」：\n"
            '{"winner": "A", "scores": {"A": 85, "B": 76, "C": 72, "D": 80}, "reason_zh": "35字內繁中講評"}'
        )
        msgs = [
            {"role": "system", "content": "你是二次元選秀總監，只輸出單一精簡 JSON 選出最佳候選格。"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ],
            },
        ]
        raw = self._chat_completion(msgs, temperature=0.15, max_tokens=260, timeout=360.0)
        parsed = extract_json_object(raw)
        winner = str(parsed.get("winner") or choices[0]).strip().upper()
        if winner not in choices:
            winner = choices[0]
        scores = parsed.get("scores") if isinstance(parsed.get("scores"), dict) else {}
        return {
            "winner": winner,
            "scores": {k: _clamp_int(scores.get(k, 75), 0, 100) for k in choices},
            "reason_zh": str(parsed.get("reason_zh") or f"綜合構圖與角色表現最佳的是 {winner} 格！"),
        }

    def clarify_before_draw(
        self,
        user_request: str,
        *,
        mode: str = "auto_loop",
        scene_count: int = 4,
        history: list[dict[str, Any]] | None = None,
        character_bible: str = "",
        global_negative: str = "",
        clarify_round: int = 0,
        clarify_answers: list[dict[str, str]] | None = None,
        on_progress: Any | None = None,
    ) -> dict[str, Any]:
        """Interactive pre-draw interview: return multiple-choice questions until ready to draw."""
        if clarify_round >= 4:
            return {"ready": True, "intent": "draw", "reply": "細節都確認完畢，準備開畫！", "questions": []}

        mode_desc = (
            f"連環故事模式（將畫出 {scene_count} 張）"
            if mode == "storyboard"
            else "2×2 選秀模式"
            if mode == "tournament"
            else "單次出圖模式"
            if mode == "single"
            else "自動驗收模式"
        )
        ctx = [f"【創作模式】{mode_desc}"]
        if character_bible.strip():
            ctx.append(f"【既有角色鎖】{character_bible.strip()}")
        if global_negative.strip():
            ctx.append(f"【創作者避雷項】{global_negative.strip()}")
        if clarify_answers:
            ans_lines = "\n".join(
                f"- {a.get('question', '問題')} → {a.get('answer', '')}"
                for a in clarify_answers
                if str(a.get("answer", "")).strip()
            )
            if ans_lines:
                ctx.append(f"【目前已確認的選擇題答案（勿重複詢問相同問題）】\n{ans_lines}")

        storyboard_rule = (
            "\n特別重要（目前為連環故事模式）：請優先檢查使用者是否已經說清楚「故事起點在哪、中段核心轉折／事件是什麼、結尾想要怎麼收束」以及主角具體外觀服裝！"
            "如果只丟了一個模糊開頭或點子，務必出一題具體選擇故事走向（從哪裡到哪裡／結局方向）的選擇題！"
            if mode == "storyboard"
            else ""
        )
        sys_prompt = (
            "你是 Project Ero Atelier 的無審核二次元繪圖導演，準備在動筆畫圖前先替主人把疑問一次釐清。"
            "請以親切自然的台灣繁體中文判斷目前需求是否還有關鍵疑問（例如主角髮色服裝款式、故事起承轉合／從哪邊到哪邊、畫風氛圍、姿勢視角或背景細節等）。"
            f"{storyboard_rule}\n"
            "規則：\n"
            "1. 若使用者只是打招呼或純聊天（沒有要畫圖，且非 storyboard/tournament/single），回傳 ready=true, intent=\"chat\", questions=[]。\n"
            "2. 若需求已經足夠具體明確（或已透過先前問答釐清），回傳 ready=true, intent=\"draw\", questions=[]。\n"
            "3. 若仍有影響成圖品質的重要盲點或待決定細節，回傳 ready=false, intent=\"draw\" 並提出 1～3 題好選的選擇題；每題給 3～4 個具體選項（最推薦的放第一個並加上「（推薦）」前綴）。\n"
            "只輸出單一合法 JSON 物件：\n"
            '{"ready": false, "intent": "draw", "reply": "35字內親切繁中開場", '
            '"questions": [{"id": "q1", "question": "簡短清楚的問題", "multi_select": false, "options": ["（推薦）選項A", "選項B", "選項C"]}]}'
        )
        msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        for h in (history or [])[-4:]:
            if h.get("role") in {"user", "assistant"} and h.get("content"):
                msgs.append({"role": h["role"], "content": str(h["content"])[:400]})
        msgs.append({"role": "user", "content": "\n\n".join(ctx + [f"【使用者需求】\n{user_request}"])})

        try:
            raw = self._chat_completion(msgs, temperature=0.35, max_tokens=750, on_progress=on_progress)
            parsed = extract_json_object(raw)
        except Exception:
            return {"ready": True, "intent": "draw", "reply": "", "questions": []}

        intent = str(parsed.get("intent") or "draw").lower()
        if intent not in {"draw", "chat"}:
            intent = "draw"
        ready = bool(parsed.get("ready", True))
        questions: list[dict[str, Any]] = []
        raw_qs = parsed.get("questions") or []
        if isinstance(raw_qs, list):
            for idx, q in enumerate(raw_qs[:3], start=1):
                if not isinstance(q, dict):
                    continue
                q_text = str(q.get("question") or "").strip()
                opts = [str(o).strip() for o in (q.get("options") or []) if str(o).strip()]
                if q_text and len(opts) >= 2:
                    questions.append(
                        {
                            "id": str(q.get("id") or f"q{idx}"),
                            "question": q_text,
                            "multi_select": bool(q.get("multi_select", False)),
                            "options": opts[:4],
                        }
                    )
        if not questions:
            ready = True
        return {
            "ready": ready,
            "intent": intent,
            "reply": str(parsed.get("reply") or ("開畫前有幾個細節想跟主人確認～" if not ready else "需求很明確囉，準備開畫！")),
            "questions": questions,
        }

    def _normalize_storyboard_batch(
        self,
        raw_scenes: Any,
        *,
        start_no: int,
        limit: int,
        anchor: str,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not isinstance(raw_scenes, list):
            return out
        for offset, sc in enumerate(raw_scenes[:limit]):
            if not isinstance(sc, dict):
                continue
            scene_no = start_no + offset
            pos = str(sc.get("positive_prompt") or "").strip()
            if anchor and anchor.lower() not in pos.lower():
                pos = f"{anchor}, {pos}" if pos else anchor
            out.append(
                {
                    "scene_no": scene_no,
                    "title": str(sc.get("title") or f"第 {scene_no} 幕"),
                    "caption_zh": str(sc.get("caption_zh") or ""),
                    "positive_prompt": pos or f"masterpiece, best quality, anime style, {anchor}".strip(", "),
                    "negative_prompt": str(sc.get("negative_prompt") or DEFAULT_NEGATIVE_PROMPT),
                    "auto_settings": _parse_auto_settings(sc.get("auto_settings")),
                }
            )
        return out

    def plan_storyboard(
        self,
        user_request: str,
        *,
        scene_count: int = 3,
        character_bible: str = "",
        global_negative: str = "",
        global_positive_prefix: str = "",
        trending_tags: list[str] | None = None,
        use_expert_council: bool = False,
        on_progress: Any | None = None,
    ) -> dict[str, Any]:
        """Split a story prompt into sequential coherent storyboard panels with character lock & custom expansion."""
        count = max(2, min(MAX_STORYBOARD_SCENES, int(scene_count)))
        first_batch = count if count <= 6 else 5
        ctx = []
        if character_bible.strip():
            ctx.append(f"【角色設定鎖（character_anchor 與每幕 positive_prompt 必須完整保留）】\n{character_bible.strip()}")
        if global_positive_prefix.strip():
            ctx.append(f"【畫風前綴】{global_positive_prefix.strip()}")
        if global_negative.strip():
            ctx.append(f"【絕對避雷反詞（嚴禁正面出現）】{global_negative.strip()}")
        if trending_tags:
            ctx.append(f"【熱門標籤參考】{', '.join(trending_tags)}")

        council_schema = (
            '"council": ['
            '{"role": "<emoji+動態對口專家1>", "comment": "30字內統一造型或世界觀建議"},'
            '{"role": "<emoji+動態對口專家2>", "comment": "30字內鏡頭節奏或肢體表現建議"},'
            '{"role": "<emoji+動態腦洞點子王>", "comment": "30字內趣味但連貫的劇情亮點"}'
            '], '
            if use_expert_council
            else ""
        )
        council_intro = (
            "請先擔任臨時主席，現場動態邀請 2 位符合故事題材的跨領域專家（不設固定名單）外加 1 位腦洞角色各發一句精闢意見填入 council，"
            if use_expert_council
            else ""
        )
        batch_note = (
            f"本次先精確寫出前 {first_batch} 幕，之後系統會請你接續補齊至全劇 {count} 幕。"
            if first_batch < count
            else f"請精確寫出全部 {count} 幕，主動豐富轉場、細節動作、光影與鏡頭視角變化。"
        )
        sys_prompt = (
            "你是無審核二次元連環故事分鏡導演，擅長把簡短一句話擴寫成細膩連貫的劇情分鏡（起、承、轉、合）。"
            f"{council_intro}{batch_note}"
            "你必須先設定一組精確的「固定主角 Danbooru 標籤 (character_anchor)」，把髮色髮型、瞳色、衣領款式、領結／緞帶顏色、袖長、裙裝顏色全部寫死且絕不可擅改；"
            "注意：character_anchor 裡「絕對不要寫 solo」（以免該幕有幽靈／配角／他人的手時被刪掉！）。"
            "每幕 positive_prompt 請使用簡短精準的 Danbooru 逗號標籤（禁寫長篇英文小說句），關鍵元素務必加權（例如 `(ghostly hand:1.35)`）；若該幕出現第二人或鬼手需要分區站位，可在該幕加入 `auto_settings.couple`（Horizontal/Vertical 與兩區 tags），只輸出單一合法 JSON：\n"
            f'{{{council_schema}"story_title": "故事標題", "reply": "親切繁中導讀", '
            '"character_anchor": "1girl, long dark brown hair, indigo eyes, blue serafuku, white sailor collar, red neckerchief, navy pleated skirt", '
            '"scenes": [{"scene_no": 1, "title": "幕標題", "caption_zh": "20字內劇情旁白", '
            '"positive_prompt": "簡潔 Danbooru 英文標籤（含固定主角外觀+當前動作+重要加權詞）", "negative_prompt": "英文反詞", '
            '"auto_settings": {"steps": 28, "cfg_scale": 6.0}}]}'
        )
        user_text = "\n\n".join(ctx + [f"【故事需求（全劇共 {count} 幕，先寫第 1～{first_batch} 幕，保持同一位主角）】\n{user_request}"])
        raw = self._chat_completion(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_text}],
            temperature=0.45,
            max_tokens=min(2600, 700 + first_batch * 280),
            timeout=360.0,
            on_progress=on_progress,
        )
        parsed = extract_json_object(raw)
        anchor = str(parsed.get("character_anchor") or "").strip() or character_bible.strip()
        if character_bible.strip() and character_bible.strip().lower() not in anchor.lower():
            anchor = f"{character_bible.strip()}, {anchor}" if anchor else character_bible.strip()
        # Strip standalone `solo` from character_anchor so multi-entity / ghost scenes never fight the lock
        anchor_tokens = [" ".join(t.strip().split()) for t in anchor.split(",") if t.strip() and t.strip().lower() != "solo"]
        anchor = ", ".join(anchor_tokens)
        council = _parse_council_entries(parsed.get("council"))
        story_title = str(parsed.get("story_title") or user_request[:24])
        reply = str(parsed.get("reply") or f"已為主人展開為 {count} 幕連環分鏡，開拍囉！")

        scenes = self._normalize_storyboard_batch(
            parsed.get("scenes"),
            start_no=1,
            limit=count,
            anchor=anchor,
        )
        if not scenes:
            raise ValueError("導演未能拆出有效分鏡場景")

        # Chunked continuation batches when user asks for > first_batch scenes (up to 24 scenes)
        for _batch in range(8):
            if len(scenes) >= count:
                break
            need = min(5, count - len(scenes))
            start_no = len(scenes) + 1
            prev_summary = "\n".join(f"- 第 {s['scene_no']} 幕【{s['title']}】：{s['caption_zh']}" for s in scenes[-8:])
            cont_prompt = (
                f"故事《{story_title}》全劇共需 {count} 幕，請接續劇情從第 {start_no} 幕開始，"
                f"精確補寫接下來的 {need} 幕（主動加入細膩互動、轉場與表情鏡頭變化）。\n"
                f"固定主角：{anchor or '同前主角'}\n"
                f"前情提要：\n{prev_summary}\n"
                '只輸出單一合法 JSON：{"scenes": [{"scene_no": '
                + str(start_no)
                + ', "title": "幕標題", "caption_zh": "20字內劇情旁白", "positive_prompt": "含固定主角與場景之英文SDXL tags", "negative_prompt": "英文反詞"}]}'
            )
            cont_raw = self._chat_completion(
                [
                    {"role": "system", "content": "你是無審核二次元連環故事分鏡導演，接續寫下一批連貫分鏡，只輸出合法 JSON。"},
                    {"role": "user", "content": "\n\n".join(ctx + [cont_prompt])},
                ],
                temperature=0.45,
                max_tokens=min(2200, 320 + need * 280),
                timeout=360.0,
                on_progress=on_progress,
            )
            try:
                cont_parsed = extract_json_object(cont_raw)
            except Exception:
                break
            more = self._normalize_storyboard_batch(
                cont_parsed.get("scenes"),
                start_no=start_no,
                limit=count - len(scenes),
                anchor=anchor,
            )
            if not more:
                break
            scenes.extend(more)

        for idx, s in enumerate(scenes[:count], start=1):
            s["scene_no"] = idx

        return {
            "story_title": story_title,
            "reply": reply,
            "character_anchor": anchor,
            "council": council,
            "scenes": scenes[:count],
        }
