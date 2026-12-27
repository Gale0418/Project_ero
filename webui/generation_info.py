"""Read submitted prompts from an existing generation's PNG metadata."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from PIL import Image


_PARAMETER = re.compile(r'(?:^|, )([^:,\n]+): ("(?:[^"\\]|\\.)*"|[^,\n]*)')
_LORA = re.compile(r"<lora:([^:>]+):([^>]+)>", re.IGNORECASE)


def inline_loras(prompt: str) -> list[dict[str, str]]:
    return [{"name": name, "weight": weight} for name, weight in _LORA.findall(prompt)]


def comfy_generation(workflow: dict[str, Any], *, placements: list[dict[str, Any]]) -> dict[str, Any]:
    sampler = workflow["6"]["inputs"]
    return {
        "model": workflow["1"]["inputs"]["ckpt_name"],
        "positive_prompt": workflow["2"]["inputs"]["text"],
        "negative_prompt": workflow["3"]["inputs"]["text"],
        "seed": sampler["seed"],
        "steps": sampler["steps"],
        "cfg_scale": sampler["cfg"],
        "sampler": sampler["sampler_name"],
        "scheduler": sampler["scheduler"],
        "loras": [
            {"name": node["inputs"]["lora_name"], "weight": node["inputs"]["strength_model"]}
            for node in workflow.values() if node["class_type"] == "LoraLoader"
        ],
        "regions": [
            {
                **(placements[i] if i < len(placements) else {"position": f"區域 {i + 1}"}),
                "prompt": node["inputs"]["text"],
                "bounds": {
                    k: workflow[f"scene_area_{i}"]["inputs"][k]
                    for k in ("x", "y", "width", "height")
                },
            }
            for i, node in enumerate(
                node for key, node in workflow.items() if key.startswith("scene_encode_")
            )
        ],
    }


def read_png_generation(path: Path, version: dict[str, Any]) -> dict[str, Any] | None:
    placements = (version.get("storyboard") or {}).get("placements") or []
    try:
        with Image.open(path) as image:
            parameters = str(image.info.get("parameters") or "")
            workflow_text = image.info.get("prompt")
    except OSError:
        return None

    if parameters and "\nSteps: " in parameters:
        prompt_text, tail = parameters.rsplit("\n", 1)
        positive, _, negative = prompt_text.partition("\nNegative prompt:")
        positive, negative = positive.strip(), negative.strip()
        fields = dict(_PARAMETER.findall(tail))
        lines = positive.splitlines()
        regions = []
        if fields.get("forge_couple_mode") in {"Advanced", "Basic"} and fields.get("forge_couple") != "ERROR":
            bounds = []
            if "forge_couple_mapping" in fields:
                try:
                    bounds = json.loads(json.loads(fields["forge_couple_mapping"]))[1:]
                except (TypeError, ValueError):
                    pass
            regions = [
                {
                    **(placements[i] if i < len(placements) else {"position": f"區域 {i + 1}"}),
                    "prompt": prompt,
                    "bounds": bounds[i] if i < len(bounds) else None,
                }
                for i, prompt in enumerate(lines[1:])
            ]
        return {
            "source": "image_metadata",
            "model": fields.get("Model", version.get("model")),
            "model_hash": fields.get("Model hash"),
            "seed": fields.get("Seed", version.get("seed")),
            "steps": fields.get("Steps", version.get("steps")),
            "cfg_scale": fields.get("CFG scale", version.get("cfg_scale")),
            "sampler": fields.get("Sampler"),
            "scheduler": fields.get("Schedule type"),
            "positive_prompt": positive,
            "negative_prompt": negative,
            "loras": inline_loras(positive),
            "regions": regions,
        }
    if workflow_text:
        try:
            return {"source": "image_metadata", **comfy_generation(json.loads(workflow_text), placements=placements)}
        except (TypeError, KeyError, ValueError, AttributeError):
            return None
    return None
