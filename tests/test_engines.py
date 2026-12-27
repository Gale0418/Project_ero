"""Unit tests for SDWebUIEngine and ComfyUIEngine."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch
from requests.exceptions import ReadTimeout

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from webui.engines.base import GenerationRequest
from webui.engines.comfyui import ComfyUIEngine, map_sampler_and_scheduler
from webui.engines.sd_webui import SDWebUIEngine, append_loras_to_prompt, infer_model_profile


class TestEngines(unittest.TestCase):
    def test_sampler_mapping(self) -> None:
        self.assertEqual(map_sampler_and_scheduler("Euler a"), ("euler_ancestral", "normal"))
        self.assertEqual(map_sampler_and_scheduler("DPM++ 2M"), ("dpmpp_2m", "karras"))

    def test_comfyui_build_workflow_txt2img_and_img2img(self) -> None:
        eng = ComfyUIEngine()
        req = GenerationRequest(
            positive_prompt="1girl, silver hair",
            negative_prompt="bad hands",
            width=832,
            height=1216,
            steps=24,
            cfg_scale=5.5,
            sampler="Euler a",
            seed=12345,
            mode="txt2img",
        )
        wf = eng.build_workflow(req, ckpt_name="animagine.safetensors", seed=12345)
        self.assertEqual(wf["4"]["class_type"], "EmptyLatentImage")
        self.assertEqual(wf["6"]["inputs"]["denoise"], 1.0)
        self.assertEqual(wf["6"]["inputs"]["seed"], 12345)

        req_i2i = GenerationRequest(
            positive_prompt="1girl, silver hair",
            mode="img2img",
            denoising_strength=0.42,
            loras=[{"name": "more_details", "weight": 0.65}],
        )
        wf2 = eng.build_workflow(
            req_i2i,
            ckpt_name="animagine.safetensors",
            seed=777,
            uploaded_image_name="ref.png",
        )
        self.assertEqual(wf2["4"]["class_type"], "LoadImage")
        self.assertEqual(wf2["5"]["class_type"], "VAEEncode")
        self.assertEqual(wf2["6"]["inputs"]["denoise"], 0.42)
        self.assertIn("lora_0", wf2)
        self.assertEqual(wf2["lora_0"]["class_type"], "LoraLoader")
        self.assertEqual(wf2["2"]["inputs"]["clip"], ["lora_0", 1])
        self.assertEqual(wf2["6"]["inputs"]["model"], ["lora_0", 0])
        self.assertNotIn("<lora:", wf2["2"]["inputs"]["text"])

    @patch("webui.engines.sd_webui.requests.post")
    @patch("webui.engines.sd_webui.requests.get")
    def test_sd_webui_generate_txt2img(self, mock_get: MagicMock, mock_post: MagicMock) -> None:
        def get_side_effect(url: str, **kwargs):
            resp = MagicMock()
            resp.ok = True
            if url.endswith("/options"):
                resp.json.return_value = {
                    "sd_model_checkpoint": "animagine-xl-4.0-opt.safetensors",
                    "forge_additional_modules": ["D:\\AI\\webui\\models\\VAE\\sdxl_vae.safetensors"],
                    "CLIP_stop_at_last_layers": 1,
                }
            elif url.endswith("/sd-modules"):
                resp.json.return_value = [
                    {"model_name": "anime.vae.pt", "filename": "D:\\AI\\webui\\models\\VAE\\anime.vae.pt"},
                    {"model_name": "sdxl_vae.safetensors", "filename": "D:\\AI\\webui\\models\\VAE\\sdxl_vae.safetensors"},
                ]
            elif url.endswith("/upscalers"):
                resp.json.return_value = [{"name": "R-ESRGAN 4x+ Anime6B"}]
            elif url.endswith("/scripts"):
                resp.json.return_value = {"txt2img": ["DynamicThresholding (CFG-Fix) Integrated"], "img2img": ["SD upscale"]}
            elif url.endswith("/ad_model"):
                resp.json.return_value = {"ad_model": ["face_yolov8n.pt", "hand_yolov8n.pt"]}
            else:
                resp.json.return_value = []
            return resp

        mock_get.side_effect = get_side_effect
        post_resp = MagicMock()
        post_resp.status_code = 200
        post_resp.json.return_value = {
            "images": [base64.b64encode(b"FAKEPNG").decode("ascii")],
            "info": json.dumps({"seed": 987654, "infotexts": ["steps: 26"]}),
        }
        mock_post.return_value = post_resp

        eng = SDWebUIEngine()
        res = eng.generate(
            GenerationRequest(
                positive_prompt="1girl, cat ears",
                model="animagine-xl-4.0-opt.safetensors",
                use_adetailer=True,
                enable_hr=True,
                use_cfg_fix=True,
                loras=[{"name": "more_details", "weight": 0.6}],
            )
        )
        self.assertEqual(res.image_bytes, b"FAKEPNG")
        self.assertEqual(res.seed, 987654)
        self.assertEqual(res.engine, "sd_webui")
        called_payload = mock_post.call_args.kwargs["json"]
        self.assertIn("<lora:more_details:0.60>", called_payload["prompt"])
        self.assertTrue(called_payload["enable_hr"])
        self.assertIn("ADetailer", called_payload["alwayson_scripts"])
        ad_args = called_payload["alwayson_scripts"]["ADetailer"]["args"]
        self.assertEqual(ad_args[0], True)
        self.assertEqual(ad_args[1], False)
        self.assertIn("DynamicThresholding (CFG-Fix) Integrated", called_payload["alwayson_scripts"])

    def test_infer_model_profile_and_lora_append(self) -> None:
        self.assertEqual(infer_model_profile("waiIllustriousSDXL_v170.safetensors")["recommended_clip_skip"], 2)
        self.assertEqual(infer_model_profile("animagine-xl-4.0-opt.safetensors")["recommended_vae_keyword"], "sdxl_vae")
        self.assertEqual(infer_model_profile("hotarubreedTypeA_v80.safetensors")["family"], "sd15")
        out = append_loras_to_prompt("1girl", [{"name": "more_details", "weight": 0.5}])
        self.assertEqual(out, "1girl, <lora:more_details:0.50>")

    @patch("webui.engines.sd_webui.requests.post")
    @patch("webui.engines.sd_webui.requests.get")
    def test_sd_webui_upscale_extras(self, mock_get: MagicMock, mock_post: MagicMock) -> None:
        r_opt = MagicMock()
        r_opt.ok = True
        r_opt.json.return_value = {"sd_model_checkpoint": "waiIllustriousSDXL_v170.safetensors"}
        mock_get.return_value = r_opt

        r_up = MagicMock()
        r_up.status_code = 200
        r_up.json.return_value = {"image": base64.b64encode(b"UPSCALED").decode("ascii")}
        mock_post.return_value = r_up

        eng = SDWebUIEngine()
        res = eng.upscale_image(b"RAW", mode="extras", upscaler="R-ESRGAN 4x+ Anime6B", scale=2.0)
        self.assertEqual(res.image_bytes, b"UPSCALED")
        self.assertEqual(res.metadata["upscale_mode"], "extras")

    @patch("webui.engines.comfyui.requests.post")
    @patch("webui.engines.comfyui.requests.get")
    @patch("webui.engines.comfyui.time.sleep")
    def test_comfyui_generate_txt2img_recovers_from_history_read_timeout(
        self, mock_sleep: MagicMock, mock_get: MagicMock, mock_post: MagicMock
    ) -> None:
        history_calls = 0

        def get_side_effect(url: str, **kwargs):
            nonlocal history_calls
            resp = MagicMock()
            resp.ok = True
            if "/object_info/" in url:
                resp.json.return_value = {
                    "CheckpointLoaderSimple": {
                        "input": {"required": {"ckpt_name": [["waiIllustriousSDXL_v170.safetensors"]]}}
                    }
                }
            elif "/history/" in url:
                history_calls += 1
                if history_calls == 1:
                    raise ReadTimeout("temporary ComfyUI history delay")
                resp.json.return_value = {
                    "pid-1": {
                        "status": {"status_str": "success"},
                        "outputs": {
                            "8": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}
                        },
                    }
                }
            elif "/view" in url:
                resp.content = b"COMFYPNG"
            return resp

        mock_get.side_effect = get_side_effect
        post_resp = MagicMock()
        post_resp.ok = True
        post_resp.json.return_value = {"prompt_id": "pid-1"}
        mock_post.return_value = post_resp

        eng = ComfyUIEngine()
        res = eng.generate(GenerationRequest(positive_prompt="1girl, rain", seed=42))
        self.assertEqual(res.image_bytes, b"COMFYPNG")
        self.assertEqual(res.seed, 42)
        self.assertEqual(res.model, "waiIllustriousSDXL_v170.safetensors")
        self.assertEqual(history_calls, 2)
        self.assertEqual(mock_post.call_count, 1)
        mock_sleep.assert_called_once_with(0.8)

    @patch("webui.engines.sd_webui.requests.post")
    @patch("webui.engines.sd_webui.requests.get")
    def test_sd_webui_forge_couple_payload(self, mock_get: MagicMock, mock_post: MagicMock) -> None:
        has_couple = True

        def get_side_effect(url: str, **kwargs):
            resp = MagicMock()
            resp.ok = True
            if url.endswith("/options"):
                resp.json.return_value = {"sd_model_checkpoint": "waiIllustriousSDXL_v170.safetensors", "CLIP_stop_at_last_layers": 2}
            elif url.endswith("/scripts"):
                txt = ["Forge Couple"] if has_couple else []
                resp.json.return_value = {"txt2img": txt, "img2img": []}
            else:
                resp.json.return_value = []
            return resp

        mock_get.side_effect = get_side_effect
        post_resp = MagicMock()
        post_resp.status_code = 200
        post_resp.json.return_value = {
            "images": [base64.b64encode(b"COUPLEPNG").decode("ascii")],
            "info": json.dumps({"seed": 111}),
        }
        mock_post.return_value = post_resp

        eng = SDWebUIEngine()
        req = GenerationRequest(
            positive_prompt="1girl, ghost",
            couple_enabled=True,
            couple_direction="Horizontal",
            couple_global_prompt="abandoned hospital corridor, spooky atmosphere",
            couple_region_prompts=["1girl, blue serafuku, scared", "ghost, reaching ghostly hand"],
            use_adetailer=False,
        )
        res = eng.generate(req)
        self.assertEqual(res.image_bytes, b"COUPLEPNG")
        payload1 = mock_post.call_args.kwargs["json"]
        self.assertIn("Forge Couple", payload1["alwayson_scripts"])
        fc_args = payload1["alwayson_scripts"]["Forge Couple"]["args"]
        self.assertEqual(fc_args[0], True)
        self.assertEqual(fc_args[2], "Basic")
        self.assertEqual(fc_args[4], "Horizontal")
        self.assertEqual(fc_args[5], "First Line")
        self.assertEqual(payload1["prompt"].count("\n"), 2)

        # Graceful skip when sd-forge-couple is not loaded yet
        has_couple = False
        eng._caps_cache = (0.0, {})
        eng.generate(req)
        payload2 = mock_post.call_args.kwargs["json"]
        self.assertNotIn("Forge Couple", payload2["alwayson_scripts"])
        self.assertEqual(payload2["prompt"], "1girl, ghost")


if __name__ == "__main__":
    unittest.main()
