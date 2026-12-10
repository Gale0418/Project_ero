"""Download Gemma 4 E4B mmproj-Q8_0 GGUF with resume and atomic promotion."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import requests

MMPROJ_URL = (
    "https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF/resolve/main/"
    "mmproj-gemma-4-E4B-it-Q8_0.gguf"
)
BASE_DIR = Path(__file__).resolve().parent.parent
TARGET_PATH = BASE_DIR / "data" / "models" / "mmproj-gemma-4-E4B-it-Q8_0.gguf"


def download_mmproj(url: str = MMPROJ_URL, target: Path = TARGET_PATH) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size > 100 * 1024 * 1024:
        print(f"Already downloaded: {target} ({target.stat().st_size:,} bytes)")
        return target

    part_path = target.with_suffix(target.suffix + ".part")

    # Probe total length via HEAD / range
    expected_total: int | None = None
    head_resp = requests.head(url, allow_redirects=True, timeout=30)
    head_resp.raise_for_status()
    if "content-length" in head_resp.headers:
        expected_total = int(head_resp.headers["content-length"])

    existing_size = part_path.stat().st_size if part_path.is_file() else 0
    if expected_total is not None and existing_size == expected_total and existing_size > 0:
        os.replace(part_path, target)
        print(f"Promoted complete part file: {target} ({existing_size:,} bytes)")
        return target
    if expected_total is not None and existing_size > expected_total:
        part_path.unlink(missing_ok=True)
        existing_size = 0

    headers = {}
    mode = "wb"
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"
        mode = "ab"

    print(f"Downloading {url}")
    print(f" -> {part_path} (resume from {existing_size:,} bytes, expected {expected_total})")
    with requests.get(url, headers=headers, stream=True, allow_redirects=True, timeout=60) as resp:
        if resp.status_code == 416:
            part_path.unlink(missing_ok=True)
            return download_mmproj(url=url, target=target)
        resp.raise_for_status()
        if resp.status_code == 200 and existing_size > 0:
            # Server ignored Range; restart cleanly
            mode = "wb"
            existing_size = 0
            if "content-length" in resp.headers:
                expected_total = int(resp.headers["content-length"])

        written = existing_size
        last_pct = -1
        with part_path.open(mode) as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                fh.write(chunk)
                written += len(chunk)
                if expected_total:
                    pct = int(written * 100 / expected_total)
                    if pct != last_pct and (pct % 10 == 0 or pct == 100):
                        print(f"Progress: {pct}% ({written / (1024 * 1024):.1f} / {expected_total / (1024 * 1024):.1f} MB)")
                        last_pct = pct

    actual_size = part_path.stat().st_size
    if expected_total is not None and actual_size != expected_total:
        raise RuntimeError(
            f"Incomplete download: expected {expected_total} bytes, got {actual_size} bytes"
        )
    if actual_size < 100 * 1024 * 1024:
        raise RuntimeError(f"Downloaded file unexpectedly small: {actual_size} bytes")

    os.replace(part_path, target)
    print(f"Download complete: {target} ({actual_size:,} bytes)")
    return target


if __name__ == "__main__":
    try:
        download_mmproj()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
