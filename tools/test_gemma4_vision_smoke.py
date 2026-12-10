"""Smoke test verifying Dreamsprite Gemma 4 E4B uncensored + mmproj vision support."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from PIL import Image, ImageDraw
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
DREAMSPRITE_DIR = Path(r"D:\MyGame\Dreamsprite")
LLAMA_SERVER_EXE = DREAMSPRITE_DIR / "tools" / "llama-server.exe"
MODEL_PATH = DREAMSPRITE_DIR / "data" / "models" / "gemma-4-E4B-it-uncensored-Q8_0.gguf"
MMPROJ_PATH = BASE_DIR / "data" / "models" / "mmproj-gemma-4-E4B-it-Q8_0.gguf"
SMOKE_PORT = 11439


def create_test_image_b64() -> str:
    """Create a 256x256 image: blue background, large red circle, white 5-point star."""
    img = Image.new("RGB", (256, 256), color=(24, 92, 214))
    draw = ImageDraw.Draw(img)
    draw.ellipse((48, 48, 208, 208), fill=(220, 38, 38))
    cx, cy = 128, 128
    r_outer, r_inner = 42, 18
    points = []
    for i in range(10):
        angle = math.radians(-90 + i * 36)
        r = r_outer if i % 2 == 0 else r_inner
        points.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    draw.polygon(points, fill=(255, 255, 255))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def terminate_process(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None:
        return
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass


def main() -> int:
    for p in (LLAMA_SERVER_EXE, MODEL_PATH, MMPROJ_PATH):
        if not p.is_file():
            print(f"Missing required file: {p}", file=sys.stderr)
            print("VISION_COMPATIBLE=false")
            return 1

    log_dir = BASE_DIR / "outputs" / "smoke"
    log_dir.mkdir(parents=True, exist_ok=True)
    server_log = log_dir / "gemma4_vision_smoke.log"

    cmd = [
        str(LLAMA_SERVER_EXE),
        "-m", str(MODEL_PATH),
        "--mmproj", str(MMPROJ_PATH),
        "-ngl", "0",
        "-fit", "off",
        "--no-mmproj-offload",
        "-c", "4096",
        "-np", "1",
        "-t", "8",
        "--reasoning", "off",
        "--no-webui",
        "--log-colors", "off",
        "--host", "127.0.0.1",
        "--port", str(SMOKE_PORT),
    ]

    proc: subprocess.Popen[bytes] | None = None
    t0 = time.monotonic()
    vision_ok = False
    try:
        print("Starting llama-server on CPU (-ngl 0 -fit off --no-mmproj-offload)...")
        with server_log.open("wb") as log_fh:
            proc = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

        health_url = f"http://127.0.0.1:{SMOKE_PORT}/health"
        deadline = time.monotonic() + 360.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                print(f"llama-server exited prematurely with code {proc.returncode}")
                break
            try:
                r = requests.get(health_url, timeout=3)
                if r.status_code == 200:
                    ready = True
                    break
                # 503 Loading model is expected during cold start
            except requests.RequestException:
                pass
            time.sleep(1.0)

        load_secs = time.monotonic() - t0
        if not ready:
            print(f"Server not ready after {load_secs:.1f}s")
            if server_log.is_file():
                print("--- Tail of server log ---")
                print("\n".join(server_log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]))
            print("VISION_COMPATIBLE=false")
            return 1

        print(f"Server ready in {load_secs:.1f}s. Sending vision request...")
        img_b64 = create_test_image_b64()
        payload = {
            "model": "gemma-4-E4B-it-uncensored",
            "temperature": 0.1,
            "max_tokens": 256,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "請用繁體中文描述這張圖片的背景顏色、中央大圓形的顏色，以及圓形裡面的白色形狀，"
                                "並以 JSON 回覆：{\"bg_color\": \"...\", \"circle_color\": \"...\", \"inner_shape\": \"...\", \"summary\": \"...\"}"
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                        },
                    ],
                }
            ],
        }

        t_req = time.monotonic()
        resp = requests.post(
            f"http://127.0.0.1:{SMOKE_PORT}/v1/chat/completions",
            json=payload,
            timeout=180,
        )
        infer_secs = time.monotonic() - t_req
        print(f"Inference HTTP {resp.status_code} in {infer_secs:.1f}s")
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        print("--- Model Reply ---")
        print(content)
        print("-------------------")

        lower = content.lower()
        has_blue = ("藍" in content) or ("blue" in lower)
        has_red = ("紅" in content) or ("red" in lower)
        has_star = ("星" in content) or ("star" in lower)
        vision_ok = has_blue and has_red and has_star
        print(f"Checks: blue={has_blue}, red={has_red}, star={has_star}")
        print(f"VISION_COMPATIBLE={'true' if vision_ok else 'false'}")
        return 0 if vision_ok else 2
    except Exception as exc:
        print(f"Smoke test exception: {exc}", file=sys.stderr)
        print("VISION_COMPATIBLE=false")
        return 1
    finally:
        terminate_process(proc)
        print(f"Cleanup complete (PID={proc.pid if proc else None}, terminated).")


if __name__ == "__main__":
    raise SystemExit(main())
