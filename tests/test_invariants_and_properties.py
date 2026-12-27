"""Invariant, seeded property, and focused regression tests for Atelier."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import random
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from webui.agent_loop import ActiveRun, AtelierOrchestrator, EventBroker, RunRequest
from webui.app import create_app
from webui.engines.base import EngineStatus, GenerationRequest, GenerationResult, ImageEngine
from webui.engines.comfyui import ComfyUIEngine
from webui.engines.sd_webui import SDWebUIEngine, _vae_conflicts_with_family, append_loras_to_prompt, infer_model_profile, models_match
from webui.llm_service import (
    GemmaService,
    _decode_sse_line,
    apply_tag_delta,
    enforce_critique_guardrails,
    resolve_prompt_conflicts,
)
from webui.preferences import PreferencesStore
from webui.session_store import SessionStore


def _make_png(color: tuple[int, int, int] = (120, 140, 180)) -> bytes:
    img = Image.new("RGB", (64, 64), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _PropEngine(ImageEngine):
    engine_id = "sd_webui"
    display_name = "Prop Mock SD"

    def __init__(self) -> None:
        self.calls: list[GenerationRequest] = []
        self.gate = threading.Event()
        self.gate.set()

    def check_health(self) -> EngineStatus:
        return EngineStatus(
            engine_id=self.engine_id,
            display_name=self.display_name,
            online=True,
            url="http://mock",
            models=["waiIllustriousSDXL_v170.safetensors", "milkyWonderland_v30.safetensors"],
            active_model="waiIllustriousSDXL_v170.safetensors",
        )

    def list_models(self) -> list[str]:
        return ["waiIllustriousSDXL_v170.safetensors", "milkyWonderland_v30.safetensors"]

    def get_progress(self) -> dict:
        return {"progress": 50.0, "step": 1, "total_steps": 2, "state": "running"}

    def generate(self, req: GenerationRequest, cancel_event=None) -> GenerationResult:
        self.gate.wait(timeout=3.0)
        self.calls.append(req)
        return GenerationResult(
            image_bytes=_make_png((len(self.calls) * 37 % 255, 90, 170)),
            seed=200 + len(self.calls),
            model=req.model or "waiIllustriousSDXL_v170.safetensors",
            engine=self.engine_id,
        )

    def interrupt(self) -> bool:
        self.gate.set()
        return True

    def launch_local(self) -> tuple[bool, str]:
        return True, "ok"


class _PropLLM:
    def __init__(self, scores: list[int] | None = None, *, vision: bool = True) -> None:
        self.scores = list(scores or [65, 92, 70, 88])
        self.vision = vision
        self.idx = 0

    def status(self):
        return {"online": True, "vision_enabled": self.vision}

    def clarify_before_draw(self, user_request, **kwargs):
        return {"ready": True, "intent": "draw", "reply": "ok", "questions": []}

    def chat(self, user_message, **kwargs):
        return "ok"

    def plan_generation(self, user_request, **kwargs):
        return {
            "action": "generate",
            "reply": "ok",
            "intent_summary": "girl",
            "positive_prompt": "1girl, solo, silver hair",
            "negative_prompt": "bad hands",
            "mode": "txt2img",
            "denoise": 0.55,
            "checklist": ["silver hair"],
            "suggested_aspect": "portrait",
        }

    def plan_storyboard(self, user_request, *, scene_count: int = 4, **kwargs):
        return {
            "story_title": "Test Arc",
            "reply": "ok",
            "character_anchor": "1girl, silver hair, blue eyes",
            "scenes": [
                {
                    "scene_no": i,
                    "title": f"幕{i}",
                    "caption_zh": f"故事第{i}幕",
                    "positive_prompt": f"1girl, silver hair, scene_{i}",
                    "negative_prompt": "bad hands",
                }
                for i in range(1, scene_count + 1)
            ],
            "council": [],
        }

    def critique_image(self, image_bytes, *, target_score: int = 90, **kwargs):
        sc = self.scores[self.idx % len(self.scores)]
        self.idx += 1
        passed = sc >= target_score
        return enforce_critique_guardrails(
            {
                "overall_score": sc,
                "passed": passed,
                "checklist_results": [{"item": "ok", "ok": passed, "note": ""}],
                "anatomy_ok": passed,
                "style_ok": True,
                "defects": [] if passed else ["hand"],
                "summary_zh": f"score={sc}",
                "fix_strategy": "refine_prompt",
                "recommended_denoise": 0.4,
                "add_positive_tags": [],
                "remove_positive_tags": [],
                "add_negative_tags": [],
                "revised_positive_prompt": "1girl, solo, silver hair, detailed hands",
                "revised_negative_prompt": "bad hands",
                "council": [],
            },
            target_score=target_score,
        )


class PropertyInvariantsTests(unittest.TestCase):
    def test_property_models_match_empty_and_symmetry(self) -> None:
        rng = random.Random(20261210)
        names = [
            "waiIllustriousSDXL_v170.safetensors",
            "waiIllustriousSDXL_v160.safetensors",
            "milkyWonderland_v30.safetensors [657b2447f2]",
            "sub\\milkyWonderland_v30.safetensors",
            "oneObsession_v16Noobai.safetensors",
            "",
            "   ",
            " [abc123] ",
        ]
        for _ in range(150):
            a = rng.choice(names)
            b = rng.choice(names)
            # Empty cleaned name MUST NEVER match anything
            if not a.split(" [")[0].strip() or not b.split(" [")[0].strip():
                self.assertFalse(models_match(a, b), f"Empty leaked match: {a!r} vs {b!r}")
            # Symmetry invariant
            self.assertEqual(models_match(a, b), models_match(b, a))

        self.assertTrue(
            models_match(
                "milkyWonderland_v30.safetensors [657b2447f2]",
                "milkyWonderland_v30",
            )
        )
        self.assertFalse(
            models_match(
                "waiIllustriousSDXL_v170.safetensors",
                "waiIllustriousSDXL_v160.safetensors",
            )
        )

    def test_property_cross_family_vae_never_leaks(self) -> None:
        # Counterexample regression: SDXL -> SD1.5 with auto VAE and no SD1.5 VAE file
        self.assertTrue(_vae_conflicts_with_family([r"D:\AI\webui\models\VAE\sdxl_vae.safetensors"], "sd15"))
        self.assertTrue(_vae_conflicts_with_family([r"D:\AI\webui\models\VAE\anime.vae.pt"], "sdxl"))
        self.assertFalse(_vae_conflicts_with_family([r"D:\AI\webui\models\VAE\anime.vae.pt"], "sd15"))

        eng = SDWebUIEngine(base_url="http://127.0.0.1:7860")
        posted_payloads: list[dict] = []

        class _FakeResp:
            ok = True
            status_code = 200

            def __init__(self, data):
                self._d = data

            def json(self):
                return self._d

        opts_seq = [
            {
                "sd_model_checkpoint": "waiIllustriousSDXL_v170.safetensors",
                "forge_additional_modules": [r"D:\AI\webui\models\VAE\sdxl_vae.safetensors"],
                "CLIP_stop_at_last_layers": 2,
            },
            {
                "sd_model_checkpoint": "milkyWonderland_v30.safetensors [657b2447f2]",
                "forge_additional_modules": [],
                "CLIP_stop_at_last_layers": 2,
            },
        ]

        def fake_get(url, timeout=5):
            if url.endswith("/options"):
                return _FakeResp(opts_seq.pop(0) if opts_seq else {"sd_model_checkpoint": "milkyWonderland_v30.safetensors"})
            if url.endswith("/sd-modules"):
                return _FakeResp([{"model_name": "sdxl_vae.safetensors", "filename": r"D:\AI\webui\models\VAE\sdxl_vae.safetensors"}])
            return _FakeResp({})

        def fake_post(url, json=None, timeout=15):
            posted_payloads.append(json or {})
            return _FakeResp({})

        with patch("webui.engines.sd_webui.requests.get", side_effect=fake_get), patch(
            "webui.engines.sd_webui.requests.post", side_effect=fake_post
        ), patch("webui.engines.sd_webui.time.sleep"):
            req = GenerationRequest(
                positive_prompt="1girl",
                model="milkyWonderland_v30.safetensors",
                vae="auto",
            )
            eng._ensure_model_and_modules(req)

        self.assertTrue(posted_payloads)
        self.assertEqual(posted_payloads[0].get("forge_additional_modules"), [])

    def test_property_utf8_sse_never_mojibakes(self) -> None:
        rng = random.Random(42)
        samples = [
            "白髮貓耳少女在雨天咖啡廳",
            "ヾ(•ω•`)o 驗收通過 93/100！",
            "水手服・さくら🌸✨",
            "第一幕：走廊相遇，幽靈的手出現",
        ]
        for _ in range(120):
            base = rng.choice(samples) + " " + rng.choice(samples)
            raw = f"data: {base}".encode("utf-8")
            decoded = _decode_sse_line(raw)
            self.assertEqual(decoded, f"data: {base}")
            self.assertNotIn("æ", decoded)  # Typical ISO-8859-1 CJK mojibake guard

    def test_property_conflict_resolution_disjoint_and_idempotent(self) -> None:
        rng = random.Random(999)
        vocab = [
            "1girl", "large breasts", "thick thighs", "dark skin",
            "pale skin", "slender legs", "flat chest", "rain",
            "cat ears", "silver hair", "(detailed hands:1.2)", "watermark",
        ]
        for _ in range(150):
            pos = ", ".join(rng.sample(vocab, k=rng.randint(0, len(vocab))))
            neg = ", ".join(rng.sample(vocab, k=rng.randint(0, len(vocab))))
            p1, n1 = resolve_prompt_conflicts(pos, neg)
            p2, n2 = resolve_prompt_conflicts(p1, n1)
            # Idempotence
            self.assertEqual((p1, n1), (p2, n2))
            # Exact tag disjointness between pos and neg
            pos_tags = {t.strip().lower() for t in p1.split(",") if t.strip()}
            neg_tags = {t.strip().lower() for t in n1.split(",") if t.strip()}
            self.assertEqual(pos_tags & neg_tags, set())

    def test_property_apply_tag_delta_front_weighted_and_clean(self) -> None:
        rng = random.Random(77)
        pool = ["1girl", "cafe", "rain", "smile", "ghost", "classroom", "sunset", "window", "bokeh_bg", "dress"]
        for _ in range(120):
            base_items = rng.sample(pool, k=rng.randint(1, len(pool)))
            base = ", ".join(base_items)
            adds = rng.sample(["spectral hand", "window reflection", "teacup", "bokeh"], k=rng.randint(1, 3))
            rems = rng.sample(pool, k=rng.randint(0, 2))
            rem_set = {r.lower() for r in rems}
            surviving_count = len([b for b in base_items if b.lower() not in rem_set])
            out = apply_tag_delta(base, adds, rems, prioritize_add=True)
            out_parts = [x.strip() for x in out.split(",") if x.strip()]
            head_idx = min(6, surviving_count)
            # Removed tags must not remain
            for r in rem_set:
                self.assertFalse(any(p.lower() == r for p in out_parts))
            # Added tags prioritized right after the anchor head (<= 6) with boost weight
            for offset, a in enumerate(adds):
                if a.lower() not in rem_set:
                    self.assertIn(f"({a}:1.25)".lower(), out_parts[head_idx + offset].lower())

    def test_property_session_store_single_champion_invariant(self) -> None:
        rng = random.Random(31415)
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sess = store.create_session(title="Prop Test")
            sid = sess["session_id"]
            vids: list[str] = []
            for step in range(100):
                op = rng.choice(["add", "critique_promote", "critique_nopromote", "select_best"])
                if op == "add" or not vids:
                    vid = f"ver_{step}"
                    vids.append(vid)
                    store.add_version(
                        sid,
                        {
                            "version_id": vid,
                            "round_index": step + 1,
                            "filename": f"{vid}.png",
                            "image_url": f"/img/{vid}.png",
                            "is_best": (step == 0 or rng.random() < 0.25),
                        },
                    )
                elif op == "critique_promote":
                    store.update_version_critique(
                        sid, rng.choice(vids), {"overall_score": rng.randint(50, 99), "passed": True}, promote_to_best=True
                    )
                elif op == "critique_nopromote":
                    store.update_version_critique(
                        sid, rng.choice(vids), {"overall_score": rng.randint(50, 99), "passed": False}, promote_to_best=False
                    )
                else:
                    store.select_best_version(sid, rng.choice(vids))

                cur = store.get_session(sid)
                best_flags = [v for v in cur["versions"] if v.get("is_best")]
                self.assertEqual(len(best_flags), 1, f"Expected exactly 1 best version at step {step}")
                self.assertEqual(cur["best_version_id"], best_flags[0]["version_id"])

    def test_property_path_traversal_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            bad_ids = ["../etc", "sess/../../x", "a", "x" * 100, "sess\x00evil", "sess with space", ""]
            for bad in bad_ids:
                with self.assertRaises(ValueError):
                    store._validate_session_id(bad)
            bad_files = ["../secret.png", ".hidden", "sub/a.png", "sub\\a.png", "a" * 200, ""]
            for bf in bad_files:
                with self.assertRaises(ValueError):
                    store._validate_filename(bf)

    def test_property_monotonic_best_score_never_regresses(self) -> None:
        rng = random.Random(2026)
        for trial in range(15):
            scores = [rng.randint(40, 88) for _ in range(4)]
            with tempfile.TemporaryDirectory() as tmp:
                store = SessionStore(Path(tmp))
                sess = store.create_session(title=f"Trial {trial}")
                eng = _PropEngine()
                llm = _PropLLM(scores=scores, vision=True)
                orch = AtelierOrchestrator(
                    store,
                    llm,
                    {"sd_webui": eng},
                    prefs=PreferencesStore(Path(tmp) / "p.json"),
                    min_free_ram_gb=0.0,
                )
                req = RunRequest(
                    session_id=sess["session_id"],
                    message="draw silver hair girl",
                    mode="auto_loop",
                    max_iterations=4,
                    target_score=95,
                    hires_mode="off",
                )
                run_id = orch.start_run(req)
                deadline = time.monotonic() + 5.0
                while orch.get_active_run() and time.monotonic() < deadline:
                    time.sleep(0.02)
                cur = store.get_session(sess["session_id"])
                best = store.get_best_version(sess["session_id"])
                self.assertIsNotNone(best)
                observed_scores = [v["score"] for v in cur["versions"] if v.get("score") is not None]
                self.assertEqual(best["score"], max(observed_scores), f"Run {run_id} regressed")

    def test_phase_batched_refiner_storyboard_switches_model_at_most_once(self) -> None:
        """Formal bound: N-panel storyboard with refiner_model makes <= 1 model transition across all calls."""
        for n_scenes in (2, 4, 6):
            with tempfile.TemporaryDirectory() as tmp:
                store = SessionStore(Path(tmp))
                sess = store.create_session(title=f"SB-{n_scenes}")
                eng = _PropEngine()
                llm = _PropLLM(scores=[94], vision=True)
                orch = AtelierOrchestrator(
                    store,
                    llm,
                    {"sd_webui": eng},
                    prefs=PreferencesStore(Path(tmp) / "p.json"),
                    min_free_ram_gb=0.0,
                )
                req = RunRequest(
                    session_id=sess["session_id"],
                    message="連環故事測試",
                    mode="storyboard",
                    scene_count=n_scenes,
                    max_iterations=1,
                    model="waiIllustriousSDXL_v170.safetensors",
                    refiner_model="milkyWonderland_v30.safetensors",
                    refiner_denoise=0.40,
                    hires_mode="off",
                )
                orch.start_run(req)
                deadline = time.monotonic() + 5.0
                while orch.get_active_run() and time.monotonic() < deadline:
                    time.sleep(0.02)

                models_sequence = [c.model for c in eng.calls]
                transitions = sum(1 for i in range(1, len(models_sequence)) if models_sequence[i] != models_sequence[i - 1])
                self.assertEqual(len(models_sequence), 2 * n_scenes)
                self.assertLessEqual(transitions, 1, f"Model bounced too many times: {models_sequence}")
                self.assertEqual(models_sequence[:n_scenes], ["waiIllustriousSDXL_v170.safetensors"] * n_scenes)
                self.assertEqual(models_sequence[n_scenes:], ["milkyWonderland_v30.safetensors"] * n_scenes)
                # Phase 2 calls must all be img2img with clamped denoise and emptied incompatible LoRAs
                for ref_call in eng.calls[n_scenes:]:
                    self.assertEqual(ref_call.mode, "img2img")
                    self.assertAlmostEqual(ref_call.denoising_strength, 0.40)
                    self.assertEqual(ref_call.loras, [])
                    self.assertFalse(ref_call.couple_enabled)

    def test_app_routes_unique_and_delete_blocked_while_running(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            eng = _PropEngine()
            eng.gate.clear()  # Pause generation so active_run stays active during DELETE check
            llm = _PropLLM(vision=False)
            app = create_app(
                store=store,
                llm=llm,
                engines={"sd_webui": eng},
                prefs=PreferencesStore(Path(tmp) / "prefs.json"),
            )
            app.state.orchestrator.min_free_ram_gb = 0.0
            # Invariant: no duplicate (method, path) routes registered
            seen_routes: set[tuple[str, str]] = set()
            for r in app.routes:
                path = getattr(r, "path", None)
                methods = getattr(r, "methods", None) or set()
                for m in methods:
                    key = (m, str(path))
                    self.assertNotIn(key, seen_routes, f"Duplicate route detected: {key}")
                    seen_routes.add(key)

            client = TestClient(app)
            sess = client.post("/api/sessions", json={"title": "LockCheck"}).json()
            sid = sess["session_id"]
            res = client.post(f"/api/sessions/{sid}/message", json={"message": "draw girl", "mode": "single"})
            self.assertEqual(res.status_code, 200)
            time.sleep(0.08)
            del_res = client.delete(f"/api/sessions/{sid}")
            self.assertEqual(del_res.status_code, 409)
            eng.gate.set()
            deadline = time.monotonic() + 3.0
            while app.state.orchestrator.get_active_run() and time.monotonic() < deadline:
                time.sleep(0.02)
            del_ok = client.delete(f"/api/sessions/{sid}")
            self.assertEqual(del_ok.status_code, 200)

    def test_models_match_decimal_and_subfolder_non_collision(self) -> None:
        self.assertFalse(models_match("sd_v1.5", "sd_v1.4"))
        self.assertFalse(models_match("pony_v6.0", "pony_v6.1"))
        self.assertFalse(models_match("dirA/anime.safetensors [1111]", "dirB/anime.ckpt [2222]"))
        self.assertTrue(models_match("SDXL/waiIllustriousSDXL_v170.safetensors", "waiIllustriousSDXL_v170"))
        self.assertEqual(infer_model_profile("waifu-diffusion-v1-4.safetensors")["family"], "sd15")
        self.assertEqual(infer_model_profile("kawaiiMix_v20.safetensors")["family"], "sd15")
        self.assertEqual(infer_model_profile("waiIllustriousSDXL_v170.safetensors")["family"], "sdxl")

    def test_sd15_to_sdxl_vae_conflict_and_lora_sanitization(self) -> None:
        self.assertTrue(_vae_conflicts_with_family([r"D:\AI\webui\models\VAE\ClearVAE.safetensors"], "sdxl"))
        self.assertTrue(_vae_conflicts_with_family([r"D:\AI\webui\models\VAE\orangemix.vae.pt"], "sdxl"))
        self.assertTrue(_vae_conflicts_with_family([r"D:\AI\webui\models\VAE\pony_vae.safetensors"], "sd15"))
        sanitized = append_loras_to_prompt("1girl", [{"name": "good<evil>,bad:99\n", "weight": 0.6}])
        self.assertEqual(sanitized, "1girl, <lora:goodevilbad99:0.60>")

    def test_sd_webui_generate_aborts_cleanly_after_interrupt(self) -> None:
        eng = SDWebUIEngine(base_url="http://127.0.0.1:7860")
        ev = threading.Event()

        class _R:
            ok = True
            status_code = 200

            def __init__(self, d):
                self._d = d

            def json(self):
                return self._d

        def fake_get(url, timeout=5):
            if url.endswith("/options"):
                return _R({"sd_model_checkpoint": "m.safetensors", "forge_additional_modules": [], "CLIP_stop_at_last_layers": 2})
            return _R([])

        def fake_post(url, json=None, timeout=600):
            ev.set()
            return _R({"images": ["RkFLRVBORw=="], "info": {"seed": None}})

        with patch("webui.engines.sd_webui.requests.get", side_effect=fake_get), patch(
            "webui.engines.sd_webui.requests.post", side_effect=fake_post
        ):
            with self.assertRaises(InterruptedError):
                eng.generate(GenerationRequest(positive_prompt="1girl", model="m.safetensors"), cancel_event=ev)

    def test_comfyui_img2img_imagescale_and_clip_skip(self) -> None:
        eng = ComfyUIEngine()
        req = GenerationRequest(
            positive_prompt="1girl",
            negative_prompt="bad",
            width=768,
            height=1152,
            clip_skip=2,
            scheduler="SGM Uniform",
            mode="img2img",
        )
        wf = eng.build_workflow(req, ckpt_name="milkyWonderland_v30.safetensors", seed=10, uploaded_image_name="in.png")
        self.assertEqual(wf["4"]["class_type"], "LoadImage")
        self.assertEqual(wf["4_scale"]["class_type"], "ImageScale")
        self.assertEqual(wf["4_scale"]["inputs"]["width"], 768)
        self.assertEqual(wf["4_scale"]["inputs"]["height"], 1152)
        self.assertEqual(wf["5"]["inputs"]["pixels"], ["4_scale", 0])
        self.assertEqual(wf["clip_skip"]["class_type"], "CLIPSetLastLayer")
        self.assertEqual(wf["clip_skip"]["inputs"]["stop_at_clip_layer"], -2)
        self.assertEqual(wf["6"]["inputs"]["scheduler"], "sgm_uniform")

    def test_phase2_refiner_cancellation_never_completes_mixed_sheet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sess = store.create_session("CancelRefiner")
            eng = _PropEngine()
            llm = _PropLLM(scores=[95], vision=True)
            broker = EventBroker()
            events: list[dict] = []
            q = broker.subscribe(sess["session_id"])

            orig_gen = eng.generate

            def cancel_on_refiner(req, cancel_event=None):
                res = orig_gen(req, cancel_event=cancel_event)
                if req.mode == "img2img":
                    # Trigger cancellation mid Phase-2 batch
                    orch.cancel_run()
                return res

            eng.generate = cancel_on_refiner  # type: ignore[method-assign]
            orch = AtelierOrchestrator(
                store,
                llm,
                {"sd_webui": eng},
                broker=broker,
                prefs=PreferencesStore(Path(tmp) / "p.json"),
                min_free_ram_gb=0.0,
            )
            orch.start_run(
                RunRequest(
                    session_id=sess["session_id"],
                    message="連環故事中止測試",
                    mode="storyboard",
                    scene_count=3,
                    max_iterations=1,
                    model="waiIllustriousSDXL_v170.safetensors",
                    refiner_model="milkyWonderland_v30.safetensors",
                    hires_mode="off",
                )
            )
            deadline = time.monotonic() + 5.0
            while orch.get_active_run() and time.monotonic() < deadline:
                time.sleep(0.02)
            while not q.empty():
                events.append(q.get_nowait())
            broker.unsubscribe(sess["session_id"], q)

            finished = [e for e in events if e.get("type") == "loop_finished"]
            self.assertEqual(len(finished), 1)
            self.assertEqual(finished[0].get("status"), "cancelled")
            cur = store.get_session(sess["session_id"])
            self.assertFalse(any(v.get("mode") == "storyboard_sheet" for v in cur["versions"]))

    def test_property_compute_refiner_dims_alignment(self) -> None:
        rng = random.Random(88)
        for _ in range(100):
            w = rng.randint(200, 2400)
            h = rng.randint(200, 2400)
            for fam in ("sd15", "sdxl"):
                rw, rh = AtelierOrchestrator._compute_refiner_dims(w, h, fam)
                cap = 1280 if fam == "sd15" else 1536
                self.assertEqual(rw % 8, 0)
                self.assertEqual(rh % 8, 0)
                self.assertGreaterEqual(rw, 256)
                self.assertGreaterEqual(rh, 256)
                self.assertLessEqual(max(rw, rh), cap)

    def test_resolve_prompt_conflicts_word_boundaries_and_weights(self) -> None:
        # "demonstration" and "coupled" must NOT strip solo; solo with weight must strip on real 2girls
        p1, n1 = resolve_prompt_conflicts("(solo:1.1), demonstration, coupled, demon horns", "(extra limbs:1.2)")
        self.assertIn("(solo:1.1)", p1)
        self.assertIn("(extra limbs:1.2)", n1)

        p2, n2 = resolve_prompt_conflicts("(solo:1.2), 1girl, ghostly hand, silhouette", "(silhouette:1.2), bad hands")
        self.assertNotIn("solo", p2)
        self.assertNotIn("silhouette", n2)
        self.assertIn("silhouette", p2)

    def test_gemma_status_nonblocking_and_csrf_origin_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            app = create_app(
                store=store,
                llm=_PropLLM(vision=False),
                engines={"sd_webui": _PropEngine()},
                prefs=PreferencesStore(Path(tmp) / "prefs.json"),
            )
            client = TestClient(app)
            evil = client.post("/api/sessions", json={"title": "x"}, headers={"Origin": "https://evil.example"})
            self.assertEqual(evil.status_code, 403)
            null_orig = client.post("/api/sessions", json={"title": "x"}, headers={"Origin": "null"})
            self.assertEqual(null_orig.status_code, 403)
            ok = client.post("/api/sessions", json={"title": "ok"}, headers={"Origin": "http://127.0.0.1:8000"})
            self.assertEqual(ok.status_code, 200)

        # Verify exited _proc clears self._loading cleanly
        class _DeadProc:
            returncode = 1
            def poll(self):
                return 1
        svc = GemmaService()
        svc._loading = True
        svc._proc = _DeadProc()  # type: ignore[assignment]
        st = svc.status()
        self.assertFalse(st["loading"])
        self.assertFalse(svc._loading)

    def test_gpu_cache_shares_one_probe_across_concurrent_callers(self) -> None:
        from webui import system_monitor as sm

        def fake_probe(*args, **kwargs):
            time.sleep(0.035)
            return SimpleNamespace(returncode=0, stdout="NVIDIA, 4096, 12288, 65, 68, 142, 170, 52\n")

        for callers in (2, 4, 12):
            with self.subTest(callers=callers), patch.object(sm, "_gpu_cache", (0.0, {})):
                starting = threading.Barrier(callers)

                def read_snapshot() -> dict:
                    starting.wait(timeout=5)
                    return sm.read_nvidia_gpu()

                with patch("webui.system_monitor.subprocess.run", side_effect=fake_probe) as probe:
                    with ThreadPoolExecutor(max_workers=callers) as pool:
                        snapshots = list(pool.map(lambda _: read_snapshot(), range(callers)))
                    self.assertEqual(probe.call_count, 1)
                    self.assertEqual({snapshot["vram_used_mb"] for snapshot in snapshots}, {4096})
                    snapshots[0]["vram_used_mb"] = -1
                    self.assertEqual(sm.read_nvidia_gpu()["vram_used_mb"], 4096)
                    sm.read_nvidia_gpu(force=True)
                    self.assertEqual(probe.call_count, 2)

    def test_cockpit_gpu_and_active_run_telemetry(self) -> None:
        from webui import system_monitor as sm

        class _Proc:
            returncode = 0
            stdout = "NVIDIA GeForce RTX 3060, 4096, 12288, 65, 68, 142.4, 170.0, 52\n"

        sm._gpu_cache = (0.0, {})
        with patch("webui.system_monitor.subprocess.run", return_value=_Proc()):
            gpu = sm.read_nvidia_gpu(force=True)
        self.assertEqual(gpu["gpu_temp_c"], 68)
        self.assertEqual(gpu["gpu_power_w"], 142.4)
        self.assertEqual(gpu["gpu_fan_pct"], 52)
        snap = sm.ResourceSnapshot(
            ram_total_gb=32.0,
            ram_avail_gb=20.0,
            ram_used_pct=37.5,
            gpu_name="RTX 3060",
            vram_used_mb=4096,
            vram_total_mb=12288,
            gpu_util_pct=65,
            gpu_temp_c=68,
            gpu_power_w=142.4,
            gpu_power_limit_w=170.0,
            gpu_fan_pct=52,
        ).to_dict()
        self.assertEqual(snap["gpu_temp_c"], 68)
        self.assertEqual(snap["gpu_fan_pct"], 52)

        ar = ActiveRun(run_id="run_t", session_id="sess_t")
        ar.mark_stage("planning")
        ar.record_tokens(40)
        ar.record_model_use("waiIllustriousSDXL_v170.safetensors")
        ar.record_model_use("waiIllustriousSDXL_v170.safetensors")
        ar.record_model_use("milkyWonderland_v30.safetensors")
        ar.mark_stage("generating")
        tel = ar.telemetry_snapshot()
        self.assertEqual(tel["model_swaps"], 1)
        self.assertEqual(tel["llm_tokens"], 40)
        self.assertGreater(tel["llm_tok_s"], 0.0)
        self.assertIn("planning", tel["stage_durations"])

    def test_zero_tolerance_malformation_rejection(self) -> None:
        # Localized hand/finger/face malformations must be rejected even if the critic praised the score.
        localized_cases = [
            {"defects": ["右手手指畸形且出現六指"]},
            {"defects": ["手腕反折"]},
            {"defects": ["臉部崩壞"]},
            {"defects": ["deformed hand with extra fingers"]},
            {"council": [{"role": "解剖專家", "comment": "左手出現多指與關節扭曲"}]},
        ]
        for extra in localized_cases:
            with self.subTest(extra=extra):
                res = enforce_critique_guardrails(
                    {
                        "overall_score": 96,
                        "passed": True,
                        "subscores": {"character": 95, "composition": 92, "anatomy": 90, "aesthetics": 95},
                        "checklist_results": [{"item": "主體", "ok": True, "note": "畫面清晰"}],
                        "summary_zh": "整體光影漂亮",
                        "fix_strategy": "accept",
                        **extra,
                    },
                    target_score=90,
                )
                self.assertFalse(res["passed"])
                self.assertLessEqual(res["overall_score"], 72)
                self.assertLessEqual(res["subscores"]["anatomy"], 64)
                self.assertEqual(res.get("anatomy_status"), "mismatch")
                self.assertEqual(res["fix_strategy"], "img2img_fix")

        # Multi-limb / structural deformities must force full redraw (refine_prompt).
        for extra in (
            {"defects": ["臀部後方多長出一條腿"]},
            {"required_results": [{"id": "pose_structure", "status": "match", "evidence": "extra legs fused together"}]},
        ):
            with self.subTest(structural=extra):
                res = enforce_critique_guardrails(
                    {
                        "overall_score": 94,
                        "passed": True,
                        "subscores": {"character": 94, "composition": 92, "anatomy": 93, "aesthetics": 95},
                        "checklist_results": [],
                        "summary_zh": "氛圍良好",
                        "fix_strategy": "accept",
                        **extra,
                    },
                    target_score=90,
                )
                self.assertFalse(res["passed"])
                self.assertEqual(res.get("anatomy_status"), "mismatch")
                self.assertEqual(res["fix_strategy"], "refine_prompt")

        # Negated clean notes must NOT trigger false-positive rejection.
        clean = enforce_critique_guardrails(
            {
                "overall_score": 93,
                "passed": True,
                "subscores": {"character": 94, "composition": 92, "anatomy": 91, "aesthetics": 94},
                "checklist_results": [{"item": "結構", "ok": True, "note": "手部臉部無崩壞，無明顯畸形"}],
                "defects": [],
                "summary_zh": "no extra limbs, 畫面自然流暢",
                "fix_strategy": "accept",
            },
            target_score=90,
        )
        self.assertTrue(clean["passed"])
        self.assertEqual(clean["overall_score"], 93)
        self.assertEqual(clean["fix_strategy"], "accept")

    def test_sanitize_positive_negations_moves_defects_preserves_danbooru(self) -> None:
        from webui.llm_service import sanitize_positive_negations

        pos, neg = sanitize_positive_negations(
            "1girl, no hat, no socks, no limb entanglement, without extra limbs, avoid deformed hands, anime style",
            "lowres, extra limbs",
        )
        self.assertIn("no hat", pos)
        self.assertIn("no socks", pos)
        self.assertIn("anime style", pos)
        self.assertNotIn("no limb entanglement", pos)
        self.assertNotIn("without extra limbs", pos)
        self.assertNotIn("avoid deformed hands", pos)
        self.assertIn("limb entanglement", neg)
        self.assertIn("deformed hands", neg)
        self.assertEqual(neg.lower().count("extra limbs"), 1)


if __name__ == "__main__":
    unittest.main()
