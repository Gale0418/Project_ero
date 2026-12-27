from __future__ import annotations

import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image, PngImagePlugin

from webui.engines.base import GenerationRequest
from webui.engines.comfyui import ComfyUIEngine
from webui.engines.sd_webui import SDWebUIEngine
from webui.generation_info import read_png_generation
from webui.storyboard_cast import (
    build_scene_region_prompts,
    normalize_scene_placements,
    normalize_storyboard_cast,
)


CAST = normalize_storyboard_cast([
    {"id": "hero", "name": "Hero", "appearance": "short red hair, blue coat"},
    {"id": "guard", "name": "Guard", "appearance": "tall, black uniform"},
])


class StoryboardCastTests(unittest.TestCase):
    def test_normalize_placements_rejects_mixed_layout_and_duplicates(self) -> None:
        with self.assertRaises(ValueError):
            normalize_scene_placements([
                {"character_id": "hero", "position": "left", "action": "waves"},
                {"character_id": "guard", "position": "front_right", "action": "stands"},
            ], CAST)
        with self.assertRaises(ValueError):
            normalize_scene_placements([
                {"character_id": "hero", "position": "left", "action": "waves"},
                {"character_id": "guard", "position": "left", "action": "stands"},
            ], CAST)

    def test_horizontal_and_grid_regions_are_normalized_rectangles(self) -> None:
        placements = normalize_scene_placements([
            {"character_id": "hero", "position": "left", "action": "waves"},
            {"character_id": "guard", "position": "right", "action": "stands"},
        ], CAST)
        prompts, rects = build_scene_region_prompts(CAST, placements)
        self.assertEqual(prompts, ["short red hair, blue coat, waves", "tall, black uniform, stands"])
        self.assertEqual(rects, [[0, 0.5, 0, 1, 1], [0.5, 1, 0, 1, 1]])

        grid = normalize_scene_placements([
            {"character_id": "hero", "position": "back_center", "action": "waves"},
            {"character_id": "guard", "position": "front_right", "action": "stands"},
        ], CAST)
        _, grid_rects = build_scene_region_prompts(CAST, grid)
        self.assertEqual(grid_rects[0], [1 / 3, 2 / 3, 0, 1 / 2, 1])
        self.assertEqual(grid_rects[1], [2 / 3, 1, 1 / 2, 1, 1])

    def test_same_row_keeps_full_height_and_only_the_current_wardrobe(self) -> None:
        cast = normalize_storyboard_cast([
            {"id": "hero", "name": "Hero", "appearance": "short red hair", "default_wardrobe": "blue coat"},
            CAST[1],
        ])
        placements = normalize_scene_placements([
            {"character_id": "hero", "position": "front_left", "wardrobe": "green shirt", "action": "waves left hand"},
            {"character_id": "guard", "position": "front_right", "action": "stands"},
        ], cast)
        prompts, rects = build_scene_region_prompts(cast, placements)
        self.assertEqual(prompts[0], "short red hair, green shirt, waves left hand")
        self.assertEqual(rects, [[0, 0.5, 0, 1, 1], [0.5, 1, 0, 1, 1]])

    def test_old_forge_png_recovers_submitted_negative_and_regions(self) -> None:
        fields = PngImagePlugin.PngInfo()
        bounds = [[0, 1, 0, 1, 0.5], [0, 0.5, 0, 1, 1]]
        fields.add_text(
            "parameters",
            "wide street <lora:outfit:0.6>\nshort red hair, blue coat\nNegative prompt: blurry, watermark\n"
            "Steps: 12, Seed: 9, Model hash: abcdef12, forge_couple: True, forge_couple_mode: Advanced, "
            f"forge_couple_mapping: {json.dumps(json.dumps(bounds))}",
        )
        with tempfile.TemporaryDirectory() as tmp:
            filename = Path(tmp) / "old-frame.png"
            Image.new("RGB", (16, 16)).save(filename, pnginfo=fields)
            info = read_png_generation(filename, {"storyboard": {"placements": [
                {"character_id": "hero", "position": "left"},
            ]}})
        self.assertEqual(info["negative_prompt"], "blurry, watermark")
        self.assertEqual(info["positive_prompt"].splitlines()[1], "short red hair, blue coat")
        self.assertEqual(info["model_hash"], "abcdef12")
        self.assertEqual(info["loras"], [{"name": "outfit", "weight": "0.6"}])
        self.assertEqual(info["regions"][0]["bounds"], bounds[1])

    @patch("webui.engines.sd_webui.requests.post")
    @patch("webui.engines.sd_webui.requests.get")
    def test_forge_uses_advanced_role_prompts_and_mapping(self, mock_get, mock_post) -> None:
        def get_side_effect(url, **kwargs):
            response = MagicMock(ok=True)
            if url.endswith("/options"):
                response.json.return_value = {"sd_model_checkpoint": "model.safetensors", "CLIP_stop_at_last_layers": 2}
            elif url.endswith("/scripts"):
                response.json.return_value = {"txt2img": ["Forge Couple"], "img2img": ["Forge Couple"]}
            else:
                response.json.return_value = []
            return response

        mock_get.side_effect = get_side_effect
        mock_post.return_value = MagicMock(
            status_code=200,
            json=lambda: {"images": [base64.b64encode(b"png").decode()], "info": json.dumps({
                "seed": 9, "infotexts": ["forge_couple_mode: Advanced"],
            })},
        )
        req = GenerationRequest(
            positive_prompt="rainy street, two people talking",
            use_adetailer=False,
            scene_cast=CAST,
            scene_placements=normalize_scene_placements([
                {"character_id": "hero", "position": "left", "action": "waves"},
                {"character_id": "guard", "position": "right", "action": "listens"},
            ], CAST),
        )
        result = SDWebUIEngine().generate(req)
        payload = mock_post.call_args.kwargs["json"]
        self.assertEqual(result.metadata["generation"]["positive_prompt"], payload["prompt"])
        self.assertEqual(result.metadata["generation"]["negative_prompt"], payload["negative_prompt"])
        self.assertEqual(payload["prompt"].splitlines(), [
            "rainy street, two people talking", "short red hair, blue coat, waves",
            "tall, black uniform, listens",
        ])
        args = payload["alwayson_scripts"]["Forge Couple"]["args"]
        self.assertEqual(args[2], "Advanced")
        self.assertEqual(args[7], [[0, 1, 0, 1, 0.5], [0, 0.5, 0, 1, 1], [0.5, 1, 0, 1, 1]])

    def test_comfy_builds_area_conditioning_with_common_prompt(self) -> None:
        req = GenerationRequest(
            positive_prompt="rainy street, two people talking",
            scene_cast=CAST,
            scene_placements=normalize_scene_placements([
                {"character_id": "hero", "position": "left", "action": "waves"},
                {"character_id": "guard", "position": "right", "action": "listens"},
            ], CAST),
        )
        workflow = ComfyUIEngine().build_workflow(req, "model.safetensors", 7)
        self.assertEqual(workflow["2"]["inputs"]["text"], req.positive_prompt)
        self.assertEqual(workflow["scene_area_0"]["inputs"]["x"], 0)
        self.assertEqual(workflow["scene_area_0"]["inputs"]["width"], 416)
        self.assertEqual(workflow["scene_area_1"]["inputs"]["x"], 416)
        self.assertEqual(workflow["6"]["inputs"]["positive"], ["scene_combine_1", 0])


if __name__ == "__main__":
    unittest.main()
