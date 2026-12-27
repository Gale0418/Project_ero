"""Seeded regression properties for storyboard data boundaries and adapters."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, PngImagePlugin
from requests.exceptions import ReadTimeout

from webui.engines.base import GenerationRequest
from webui.engines.comfyui import ComfyUIEngine
from webui.generation_info import read_png_generation
from webui.llm_service import GemmaService
from webui.storyboard_cast import (
    build_scene_region_prompts,
    normalize_scene_placements,
    normalize_storyboard_cast,
)


class _Response:
    def __init__(self, data=None, content=b"", ok=True):
        self._data = data or {}
        self.content = content
        self.ok = ok
        self.status_code = 200 if ok else 503
        self.text = "temporary"

    def json(self):
        return self._data

    def raise_for_status(self):
        if not self.ok:
            raise RuntimeError("unexpected response error")


class StoryboardPropertiesTests(unittest.TestCase):
    def test_seeded_placement_regions_preserve_identity_partition_and_nonoverlap(self):
        rng = random.Random(20261211)
        slots = ["left", "center", "right"]
        for case in range(120):
            n = rng.randint(1, 3)
            cast = normalize_storyboard_cast([
                {"id": f"person-{i}", "name": f"Person {i}", "appearance": f"identity_marker_{case}_{i}"}
                for i in range(n)
            ])
            chosen = rng.sample(slots, n)
            placements = normalize_scene_placements([
                {"character_id": actor["id"], "position": pos, "action": f"action_{case}_{i}"}
                for i, (actor, pos) in enumerate(zip(cast, chosen))
            ], cast)
            prompts, regions = build_scene_region_prompts(cast, placements)
            self.assertEqual(len(prompts), n)
            self.assertEqual(len(regions), n)
            self.assertEqual({p["character_id"] for p in placements}, {c["id"] for c in cast})
            self.assertEqual(len({p["position"] for p in placements}), n)
            for actor, placement, prompt, rect in zip(cast, placements, prompts, regions):
                self.assertIn(actor["appearance"], prompt)
                self.assertIn(placement["action"], prompt)
                self.assertEqual(rect[4], 1.0)
                self.assertLess(rect[0], rect[1])
                self.assertLess(rect[2], rect[3])

    def test_seeded_storyboard_shared_tags_exclude_cast_and_action_tags(self):
        rng = random.Random(241)
        service = object.__new__(GemmaService)
        for case in range(100):
            hair, outfit, action = (f"tag_{case}_{x}" for x in ("hair", "outfit", "action"))
            cast = [{"id": "mira", "name": "Mira", "appearance": f"adult woman, {hair}", "default_wardrobe": outfit}]
            shared = [f"scene_{case}", "wide shot", hair, outfit, action, "Mira"]
            scene = {
                "positive_prompt": ", ".join(shared),
                "placements": [{"character_id": "mira", "position": "center", "action": action}],
            }
            normalized = service._normalize_storyboard_batch([scene], start_no=1, limit=1, anchor="", cast=cast)
            self.assertEqual(len(normalized), 1)
            kept = [tag.strip().lower() for tag in normalized[0]["positive_prompt"].split(",")]
            for scoped in (hair, outfit, action, "mira"):
                self.assertNotIn(scoped.lower(), kept, f"case={case}, leaked={scoped!r}")
            self.assertIn(f"scene_{case}", kept)
            self.assertIn("wide shot", kept)

    def test_seeded_weight_choices_only_change_distinct_valid_identity_tags(self):
        rng = random.Random(8128)
        for case in range(80):
            tags = [f"feature_{case}_{i}" for i in range(6)]
            cast = [{"id": "actor", "name": "Actor", "appearance": ", ".join(tags)}]
            chosen = rng.sample(range(len(tags)), rng.randint(1, 3))
            weights = [[index, rng.uniform(1.15, 1.35)] for index in chosen]
            service = object.__new__(GemmaService)
            with patch.object(service, "_chat_completion", return_value=json.dumps({"weights": {"actor": weights}})):
                service._fill_cast_prompt_weights(cast)
            resulting = cast[0]["appearance"].split(", ")
            self.assertEqual(len(resulting), len(tags))
            for i, (before, after) in enumerate(zip(tags, resulting)):
                if i in chosen:
                    self.assertTrue(after.startswith(f"({before}:") and after.endswith(")"), (case, i, after))
                else:
                    self.assertEqual(after, before)
            self.assertEqual(len({x.split(":", 1)[0].lstrip("(") for x in resulting}), len(tags))

    def test_seeded_wardrobe_override_is_local_and_does_not_mutate_cast(self):
        rng = random.Random(66)
        for case in range(100):
            default = f"default_{case}"
            override = f"override_{case}"
            cast = normalize_storyboard_cast([
                {"id": "lead", "name": "Lead", "appearance": f"identity_{case}", "default_wardrobe": default}
            ])
            placements = normalize_scene_placements([
                {"character_id": "lead", "position": "center", "action": "walking", "wardrobe": override}
            ], cast)
            prompts, _ = build_scene_region_prompts(cast, placements)
            self.assertIn(override, prompts[0])
            self.assertNotIn(default, prompts[0])
            self.assertEqual(cast[0]["default_wardrobe"], default)
            fallback = normalize_scene_placements([{"character_id": "lead", "position": "center", "action": "walking"}], cast)
            fallback_prompts, _ = build_scene_region_prompts(cast, fallback)
            self.assertIn(default, fallback_prompts[0])

    def test_seeded_legacy_png_parameters_survive_metadata_read(self):
        rng = random.Random(101)
        for case in range(40):
            seed = rng.randint(1, 2**31 - 1)
            steps = rng.randint(8, 60)
            positive = f"wide street {case} <lora:style_{case}:{rng.choice(['0.4', '0.8', '1.1'])}>\nidentity_{case}, blue coat"
            negative = f"blur_{case}, watermark"
            params = f'{positive}\nNegative prompt: {negative}\nSteps: {steps}, Seed: {seed}, Model hash: hash{case:04d}, forge_couple: True, forge_couple_mode: Advanced, forge_couple_mapping: {json.dumps(json.dumps([[0, 1, 0, 1, 0.5], [0, 1, 0, 1, 1]]))}'
            info = PngImagePlugin.PngInfo()
            info.add_text("parameters", params)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "legacy.png"
                Image.new("RGB", (2, 2)).save(path, pnginfo=info)
                result = read_png_generation(path, {"storyboard": {"placements": [{"character_id": "lead", "position": "center"}]}})
            self.assertIsNotNone(result)
            self.assertEqual(result["source"], "image_metadata")
            self.assertEqual(result["seed"], str(seed))
            self.assertEqual(result["steps"], str(steps))
            self.assertEqual(result["model_hash"], f"hash{case:04d}")
            self.assertEqual(result["negative_prompt"], negative)
            self.assertEqual(result["regions"][0]["character_id"], "lead")
            self.assertEqual(result["loras"][0]["name"], f"style_{case}")

    def test_comfy_history_recovers_across_seeded_transient_failures(self):
        rng = random.Random(909)
        for failures in range(1, 5):
            history_attempts = 0
            def fake_get(url, **kwargs):
                nonlocal history_attempts
                if "/object_info/CheckpointLoaderSimple" in url or "/object_info/LoraLoader" in url:
                    return _Response({})
                if "/history/" in url:
                    history_attempts += 1
                    if history_attempts <= failures:
                        if rng.choice((True, False)):
                            raise ReadTimeout("temporary history delay")
                        return _Response(ok=False)
                    return _Response({"prompt-1": {"outputs": {"8": {"images": [{"filename": "out.png", "type": "output"}]}}}})
                if url.endswith("/view"):
                    return _Response(content=b"PNGDATA")
                return _Response({})

            with patch("webui.engines.comfyui.requests.get", side_effect=fake_get), \
                 patch("webui.engines.comfyui.requests.post", return_value=_Response({"prompt_id": "prompt-1"})), \
                 patch("webui.engines.comfyui.time.sleep"):
                engine = ComfyUIEngine(timeout=5)
                engine.list_models = lambda: ["model.safetensors"]
                result = engine.generate(GenerationRequest(positive_prompt="scene", model="model.safetensors", seed=7))
            self.assertEqual(result.image_bytes, b"PNGDATA")
            self.assertEqual(history_attempts, failures + 1)


if __name__ == "__main__":
    unittest.main()
