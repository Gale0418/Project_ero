"""Tests for Agentic Image Generation loop, backtracking, guardrails, and degradation."""

from __future__ import annotations

import io
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from webui.agent_loop import AtelierOrchestrator, RunRequest, build_contact_sheet_bytes
from webui.engines.base import EngineStatus, GenerationRequest, GenerationResult, ImageEngine
from webui.llm_service import GemmaService, apply_tag_delta, enforce_critique_guardrails, extract_json_object, resolve_prompt_conflicts
from webui.preferences import PreferencesStore
from webui.session_store import SessionStore


def _make_png(color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (64, 64), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FakeEngine(ImageEngine):
    engine_id = "sd_webui"
    display_name = "Fake SD"

    def __init__(self) -> None:
        self.calls: list[GenerationRequest] = []
        self.interrupted = False

    def check_health(self) -> EngineStatus:
        return EngineStatus(engine_id=self.engine_id, display_name=self.display_name, online=True, url="http://mock", models=["mock.safetensors"])

    def list_models(self) -> list[str]:
        return ["mock.safetensors"]

    def get_progress(self) -> dict:
        return {"progress": 50.0, "step": 1, "total_steps": 2, "state": "running"}

    def generate(self, req: GenerationRequest, cancel_event=None) -> GenerationResult:
        self.calls.append(req)
        idx = len(self.calls)
        return GenerationResult(
            image_bytes=_make_png((idx * 40 % 255, 100, 180)),
            seed=1000 + idx,
            model=req.model or "mock.safetensors",
            engine=self.engine_id,
        )

    def interrupt(self) -> bool:
        self.interrupted = True
        return True

    def launch_local(self) -> tuple[bool, str]:
        return True, "ok"


class FakeLLM:
    def __init__(
        self,
        *,
        vision_enabled: bool = True,
        scores: list[int] | None = None,
        action: str = "generate",
        clarify_responses: list[dict] | None = None,
    ) -> None:
        self.vision_enabled = vision_enabled
        self.scores = list(scores or [62, 82, 74, 93])
        self.action = action
        self.critique_calls = 0
        self.clarify_calls = 0
        self.clarify_responses = list(clarify_responses or [])
        self.planned_requests: list[str] = []

    def status(self):
        return {"online": True, "vision_enabled": self.vision_enabled}

    def clarify_before_draw(self, user_request, **kwargs):
        self.clarify_calls += 1
        if self.clarify_responses:
            return self.clarify_responses.pop(0)
        return {"ready": True, "intent": "draw", "reply": "需求清楚！", "questions": []}

    def chat(self, user_message, history=None, character_bible=""):
        return f"純聊天回覆：{user_message}"

    def plan_generation(self, user_request, **kwargs):
        self.planned_requests.append(user_request)
        if self.action == "chat":
            return {
                "action": "chat",
                "reply": "這只是聊天喔！",
                "intent_summary": "",
                "positive_prompt": "",
                "negative_prompt": "",
                "mode": "txt2img",
                "denoise": 0.55,
                "checklist": [],
                "suggested_aspect": "portrait",
            }
        return {
            "action": "generate",
            "reply": "已為主人規劃構圖！",
            "intent_summary": "白髮貓耳咖啡廳",
            "positive_prompt": "1girl, white hair, cat ears, cafe",
            "negative_prompt": "bad hands",
            "mode": "txt2img",
            "denoise": 0.55,
            "checklist": ["白髮貓耳", "咖啡廳背景"],
            "suggested_aspect": "portrait",
        }

    def critique_image(self, image_bytes, **kwargs):
        idx = min(self.critique_calls, len(self.scores) - 1)
        score = self.scores[idx]
        self.critique_calls += 1
        passed = score >= kwargs.get("target_score", 90)
        council = (
            [
                {"role": "🦴 骨科關節審查員", "comment": "手腕角度自然"},
                {"role": "🎪 腦洞毒舌評審", "comment": "裙擺再飄一點更讚！"},
            ]
            if kwargs.get("use_expert_council")
            else []
        )
        return {
            "overall_score": score,
            "passed": passed,
            "subscores": {"character": score, "composition": score, "anatomy": score, "aesthetics": score},
            "checklist_results": [{"item": "白髮貓耳", "ok": score >= 75, "note": "ok"}],
            "defects": [] if passed else ["手部待改善"],
            "summary_zh": f"第 {self.critique_calls} 輪評分 {score}",
            "fix_strategy": "accept" if passed else "img2img_fix",
            "revised_positive_prompt": f"1girl, white hair, cat ears, cafe, round_{self.critique_calls}",
            "revised_negative_prompt": "bad hands",
            "recommended_denoise": 0.45,
            "council": council,
        }


    def pick_best_from_grid(self, grid_image_bytes, *, user_request, labels=None):
        return {
            "winner": "C",
            "scores": {"A": 70, "B": 74, "C": 89, "D": 77},
            "reason_zh": "C 構圖與手部最自然",
        }

    def plan_storyboard(self, user_request, *, scene_count=3, use_expert_council=False, **kwargs):
        anchor = "1girl, solo, silver hair, amber eyes, navy sailor uniform"
        council = (
            [
                {"role": "🎨 美術總監", "comment": "固定銀髮與水手服造型"},
                {"role": "📸 分鏡導演", "comment": "遠中近景依序推進"},
                {"role": "🌀 腦洞點子王", "comment": "雨滴在玻璃窗映出倒影！"},
            ]
            if use_expert_council
            else []
        )
        return {
            "story_title": "雨天咖啡廳",
            "reply": "幫你拆成三幕！",
            "character_anchor": anchor,
            "council": council,
            "scenes": [
                {"scene_no": 1, "title": "進門", "caption_zh": "推開門鈴", "positive_prompt": f"{anchor}, entering cafe", "negative_prompt": "blurry"},
                {"scene_no": 2, "title": "點餐", "caption_zh": "捧著熱茶", "positive_prompt": f"{anchor}, holding teacup", "negative_prompt": "blurry"},
                {"scene_no": 3, "title": "回眸", "caption_zh": "窗外雨歇", "positive_prompt": f"{anchor}, smiling by window", "negative_prompt": "blurry"},
            ][:scene_count],
        }

    def plan_with_expert_council(self, user_request, **kwargs):
        return {
            "action": "generate",
            "council": [
                {"role": "🎨 美術總監", "comment": "用暖金逆光襯托水手服"},
                {"role": "📸 攝影構圖師", "comment": "低角度廣角抓拍步伐"},
                {"role": "🌀 腦洞點子王", "comment": "裙角飛過幾片櫻花花瓣！"},
            ],
            "reply": "三位專家達成共識，開畫！",
            "intent_summary": "水手服少女",
            "positive_prompt": "1girl, sailor uniform, cherry blossoms",
            "negative_prompt": "bad hands",
            "mode": "txt2img",
            "denoise": 0.55,
            "checklist": ["水手服", "櫻花"],
        }


class TestAgentLoop(unittest.TestCase):
    def test_extract_json_and_guardrails(self) -> None:
        raw = "```json\n{\"action\": \"generate\", \"reply\": \"ok\"}\n```"
        self.assertEqual(extract_json_object(raw)["action"], "generate")

        # Self-praise score 95 should be capped when checklist fails
        crit = enforce_critique_guardrails(
            {
                "overall_score": 95,
                "passed": True,
                "subscores": {"character": 90, "composition": 90, "anatomy": 88, "aesthetics": 92},
                "checklist_results": [{"item": "rain outside", "ok": False, "note": "missing rain"}],
                "fix_strategy": "accept",
            },
            target_score=85,
        )
        self.assertFalse(crit["passed"])
        self.assertLessEqual(crit["overall_score"], 78)

    def _wait_idle(self, orch: AtelierOrchestrator, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if orch.get_active_run() is None:
                return
            time.sleep(0.05)
        self.fail("Orchestrator did not finish in time")

    def _isolated_prefs(self, tmp: str) -> PreferencesStore:
        p = PreferencesStore(Path(tmp) / "prefs.json")
        p.update(enable_web_tag_lookup=False)
        return p

    def test_backtracking_and_early_stop_on_degradation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sess = store.create_session("Test")
            eng = FakeEngine()
            # Round 1: 78 (best), Round 2: 70 (worse), Round 3: 72 (still worse -> 2-streak stop!)
            llm = FakeLLM(vision_enabled=True, scores=[78, 70, 72])
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)

            orch.start_run(
                RunRequest(
                    session_id=sess["session_id"],
                    message="畫白髮貓耳",
                    mode="auto_loop",
                    max_iterations=5,
                    target_score=88,
                )
            )
            self._wait_idle(orch)

            updated = store.get_session(sess["session_id"])
            versions = updated["versions"]
            self.assertEqual(len(versions), 3)
            # Best version must stay Round 1 (78), not latest Round 3 (72)
            self.assertEqual(updated["best_version_id"], versions[0]["version_id"])
            self.assertTrue(versions[0]["is_best"])
            self.assertFalse(versions[2]["is_best"])
            # Round 3 should backtrack to Round 1 image as img2img parent
            self.assertEqual(versions[2]["parent_version_id"], versions[0]["version_id"])

    def test_vision_disabled_graceful_degradation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sess = store.create_session("NoVision")
            eng = FakeEngine()
            llm = FakeLLM(vision_enabled=False)
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)

            orch.start_run(
                RunRequest(
                    session_id=sess["session_id"],
                    message="畫白髮貓耳",
                    mode="auto_loop",
                    max_iterations=4,
                )
            )
            self._wait_idle(orch)

            updated = store.get_session(sess["session_id"])
            self.assertEqual(len(updated["versions"]), 1)
            self.assertEqual(llm.critique_calls, 0)
            self.assertIsNotNone(updated["best_version_id"])

    def test_chat_mode_no_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sess = store.create_session("ChatOnly")
            eng = FakeEngine()
            llm = FakeLLM(action="chat")
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)

            orch.start_run(RunRequest(session_id=sess["session_id"], message="哈囉", mode="chat"))
            self._wait_idle(orch)

            updated = store.get_session(sess["session_id"])
            self.assertEqual(len(updated["versions"]), 0)
            self.assertEqual(len(eng.calls), 0)
            self.assertEqual(updated["messages"][-1]["role"], "assistant")

    def test_auto_loop_casual_chat_does_not_force_generate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sess = store.create_session("CasualChat")
            eng = FakeEngine()
            llm = FakeLLM(action="chat")
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)

            orch.start_run(RunRequest(session_id=sess["session_id"], message="阿勒？", mode="auto_loop"))
            self._wait_idle(orch)

            updated = store.get_session(sess["session_id"])
            self.assertEqual(len(updated["versions"]), 0)
            self.assertEqual(len(eng.calls), 0)
            self.assertEqual(updated["messages"][-1]["content"], "這只是聊天喔！")

    def test_auto_loop_final_only_hq_upscale(self) -> None:
        class UpscalableEngine(FakeEngine):
            def upscale_image(self, image_bytes: bytes, **kwargs) -> GenerationResult:
                return GenerationResult(
                    image_bytes=_make_png((255, 255, 255)),
                    seed=1001,
                    model="mock.safetensors",
                    engine=self.engine_id,
                )

        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sess = store.create_session("HQFinal")
            eng = UpscalableEngine()
            llm = FakeLLM(vision_enabled=True, scores=[92])
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)

            orch.start_run(
                RunRequest(
                    session_id=sess["session_id"],
                    message="畫水手服少女",
                    mode="auto_loop",
                    hires_mode="final_only",
                    target_score=85,
                )
            )
            self._wait_idle(orch)

            updated = store.get_session(sess["session_id"])
            self.assertEqual(len(updated["versions"]), 2)
            self.assertTrue(updated["versions"][1]["is_hq_final"])
            self.assertEqual(updated["best_version_id"], updated["versions"][1]["version_id"])

    def test_global_negative_guard_enforced_across_rounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            prefs = PreferencesStore(Path(tmp) / "prefs.json")
            prefs.update(
                global_negative="large breasts, thick thighs",
                global_positive_prefix="fair skin",
                enable_web_tag_lookup=False,
            )
            sess = store.create_session("GuardTest")
            eng = FakeEngine()
            llm = FakeLLM(vision_enabled=True, scores=[70, 90])
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=prefs, min_free_ram_gb=0.0)

            orch.start_run(
                RunRequest(
                    session_id=sess["session_id"],
                    message="畫少女",
                    mode="auto_loop",
                    max_iterations=2,
                    target_score=85,
                    hires_mode="off",
                )
            )
            self._wait_idle(orch)

            self.assertEqual(len(eng.calls), 2)
            for call in eng.calls:
                self.assertIn("large breasts", call.negative_prompt)
                self.assertIn("thick thighs", call.negative_prompt)
                self.assertTrue(call.positive_prompt.startswith("fair skin"))

    def test_passed_bug_fixed_and_delta_tags(self) -> None:
        crit = enforce_critique_guardrails(
            {
                "overall_score": 85,
                "passed": False,
                "subscores": {"character": 90, "composition": 80, "anatomy": 85, "aesthetics": 85},
                "checklist_results": [{"item": "ok", "ok": True}],
                "fix_strategy": "refine_prompt",
            },
            target_score=82,
        )
        self.assertTrue(crit["passed"])
        self.assertEqual(crit["fix_strategy"], "accept")

        updated = apply_tag_delta("1girl, static pose, sunny", add_tags=["walking", "smile"], remove_tags=["static pose"])
        self.assertEqual(updated, "1girl, sunny, walking, smile")

    def test_tournament_and_export_lora_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sess = store.create_session("TournamentTest", character_bible="silver hair, cat ears")
            eng = FakeEngine()
            llm = FakeLLM(vision_enabled=True, scores=[90])
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)

            orch.start_run(
                RunRequest(
                    session_id=sess["session_id"],
                    message="銀髮貓耳",
                    mode="tournament",
                    hires_mode="off",
                )
            )
            self._wait_idle(orch)

            updated = store.get_session(sess["session_id"])
            # 4 candidates + 1 contact_sheet = 5 (champion passes 1st critique cleanly)
            self.assertEqual(len(updated["versions"]), 5)
            self.assertEqual(llm.critique_calls, 1)
            # Winner C is index 2
            self.assertEqual(updated["best_version_id"], updated["versions"][2]["version_id"])
            self.assertEqual(updated["versions"][2]["score"], 90)

            ds = orch.export_lora_dataset(sess["session_id"], output_root=Path(tmp) / "lora_ds")
            self.assertEqual(ds["count"], 4)  # Excludes contact_sheet
            self.assertTrue((Path(ds["output_dir"]) / "README.txt").is_file())

    def test_tournament_champion_auto_critique_and_polish(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sess = store.create_session("TournamentPolishTest")
            eng = FakeEngine()
            llm = FakeLLM(vision_enabled=True, scores=[68, 91])
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)

            orch.start_run(
                RunRequest(
                    session_id=sess["session_id"],
                    message="水手服少女",
                    mode="tournament",
                    max_iterations=3,
                    target_score=85,
                    hires_mode="off",
                )
            )
            self._wait_idle(orch)

            updated = store.get_session(sess["session_id"])
            # 4 candidates + 1 contact_sheet + 1 polish round = 6
            self.assertEqual(len(updated["versions"]), 6)
            self.assertEqual(llm.critique_calls, 2)
            polish_ver = updated["versions"][-1]
            self.assertEqual(polish_ver["mode"], "tournament_polish")
            self.assertEqual(polish_ver["score"], 91)
            self.assertEqual(updated["best_version_id"], polish_ver["version_id"])
            # Should img2img refine anchored on winner C (index 2)
            self.assertEqual(polish_ver["parent_version_id"], updated["versions"][2]["version_id"])

    def test_storyboard_auto_critique_and_backtracking_per_scene(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            prefs = PreferencesStore(Path(tmp) / "prefs.json")
            prefs.update(
                global_negative="large breasts, thick thighs",
                enable_web_tag_lookup=False,
            )
            sess = store.create_session("StoryboardCritiqueTest")
            eng = FakeEngine()
            # Scene 1: 70 -> 90 (pass)
            # Scene 2: 88 (pass on 1st try)
            # Scene 3: 60 -> 55 -> 58 (2 non-improving attempts -> early stop & backtrack to 60)
            llm = FakeLLM(vision_enabled=True, scores=[70, 90, 88, 60, 55, 58])
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=prefs, min_free_ram_gb=0.0)

            orch.start_run(
                RunRequest(
                    session_id=sess["session_id"],
                    message="雨天咖啡廳約會",
                    mode="storyboard",
                    scene_count=3,
                    max_iterations=3,
                    target_score=85,
                    hires_mode="off",
                )
            )
            self._wait_idle(orch)

            updated = store.get_session(sess["session_id"])
            # 2 (scene1) + 1 (scene2) + 3 (scene3) + 1 (storyboard_sheet) = 7
            self.assertEqual(len(updated["versions"]), 7)
            self.assertEqual(llm.critique_calls, 6)
            self.assertEqual(len(eng.calls), 6)
            for call in eng.calls:
                self.assertIn("large breasts", call.negative_prompt)
                self.assertIn("thick thighs", call.negative_prompt)

            panels = [v for v in updated["versions"] if v["mode"] == "storyboard_panel"]
            self.assertEqual(len(panels), 6)
            for panel in panels:
                self.assertIsNotNone(panel["critique"])
                self.assertIsNotNone(panel["score"])
            # Scene 3 attempt 2 & 3 backtracked to Scene 3 attempt 1 (index 3 in versions, score 60)
            s3_first = updated["versions"][3]
            s3_third = updated["versions"][5]
            self.assertEqual(s3_first["score"], 60)
            self.assertEqual(s3_third["parent_version_id"], s3_first["version_id"])

            self.assertEqual(updated["versions"][-1]["mode"], "storyboard_sheet")
            self.assertEqual(updated["best_version_id"], updated["versions"][-1]["version_id"])

    def test_single_mode_runs_one_shot_visual_critique(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sess = store.create_session("SingleCritiqueTest")
            eng = FakeEngine()
            llm = FakeLLM(vision_enabled=True, scores=[76])
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)

            orch.start_run(
                RunRequest(
                    session_id=sess["session_id"],
                    message="水手服少女",
                    mode="single",
                    use_adetailer=True,
                    hires_mode="off",
                )
            )
            self._wait_idle(orch)

            updated = store.get_session(sess["session_id"])
            self.assertEqual(len(updated["versions"]), 1)
            self.assertEqual(len(eng.calls), 1)
            self.assertTrue(eng.calls[0].use_adetailer)
            self.assertEqual(llm.critique_calls, 1)
            self.assertEqual(updated["versions"][0]["score"], 76)

    def test_storyboard_mode_builds_scenes_and_sheet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sess = store.create_session("StoryboardTest")
            eng = FakeEngine()
            llm = FakeLLM(vision_enabled=False)
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)

            orch.start_run(
                RunRequest(
                    session_id=sess["session_id"],
                    message="雨天咖啡廳約會",
                    mode="storyboard",
                    scene_count=3,
                )
            )
            self._wait_idle(orch)

            updated = store.get_session(sess["session_id"])
            # 3 scene panels + 1 storyboard_sheet = 4
            self.assertEqual(len(updated["versions"]), 4)
            self.assertEqual(updated["versions"][-1]["mode"], "storyboard_sheet")

    def test_expert_council_saves_council_meta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sess = store.create_session("CouncilTest")
            eng = FakeEngine()
            llm = FakeLLM(vision_enabled=False)
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)

            orch.start_run(
                RunRequest(
                    session_id=sess["session_id"],
                    message="畫水手服少女",
                    mode="single",
                    use_expert_council=True,
                )
            )
            self._wait_idle(orch)

            updated = store.get_session(sess["session_id"])
            plan_msg = next(m for m in updated["messages"] if m["kind"] == "director_plan")
            self.assertEqual(len(plan_msg["meta"]["council"]), 3)

    @patch("webui.llm_service.requests.post")
    def test_llm_service_internal_stream_collection(self, mock_post: MagicMock) -> None:
        llm = GemmaService()
        llm._probe_health = lambda: (True, False, None)
        stream_resp = MagicMock()
        stream_resp.ok = True
        stream_resp.headers = {"content-type": "text/event-stream"}
        stream_resp.iter_lines.return_value = [
            'data: {"choices": [{"delta": {"content": "{\\"action\\": "}}]}',
            'data: {"choices": [{"delta": {"content": "\\"chat\\"}"}}]}',
            "data: [DONE]",
        ]
        stream_resp.__enter__ = lambda s: s
        stream_resp.__exit__ = lambda s, *a: False
        mock_post.return_value = stream_resp

        seen_counts: list[int] = []
        out = llm._chat_completion([{"role": "user", "content": "hi"}], on_progress=seen_counts.append)
        self.assertEqual(out, '{"action": "chat"}')
        self.assertEqual(seen_counts, [1])

    @patch("webui.llm_service.requests.post")
    def test_llm_service_utf8_bytes_sse_no_mojibake(self, mock_post: MagicMock) -> None:
        llm = GemmaService()
        llm._probe_health = lambda: (True, False, None)
        stream_resp = MagicMock()
        stream_resp.ok = True
        stream_resp.headers = {"content-type": "text/event-stream"}
        stream_resp.iter_lines.return_value = [
            'data: {"choices": [{"delta": {"content": "水手服少女的一整天"}}]}'.encode("utf-8"),
            b"data: [DONE]",
        ]
        stream_resp.__enter__ = lambda s: s
        stream_resp.__exit__ = lambda s, *a: False
        mock_post.return_value = stream_resp

        out = llm._chat_completion([{"role": "user", "content": "hi"}])
        self.assertEqual(out, "水手服少女的一整天")

        stream_out = "".join(llm.chat_stream("hi"))
        self.assertEqual(stream_out, "水手服少女的一整天")

    def test_storyboard_locks_character_anchor_and_expert_council(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sess = store.create_session("StoryboardAnchorTest")
            eng = FakeEngine()
            llm = FakeLLM(vision_enabled=False)
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)

            orch.start_run(
                RunRequest(
                    session_id=sess["session_id"],
                    message="水手服少女的一整天",
                    mode="storyboard",
                    scene_count=3,
                    use_expert_council=True,
                )
            )
            self._wait_idle(orch)

            updated = store.get_session(sess["session_id"])
            self.assertIn("silver hair", updated["character_bible"])
            self.assertEqual(len(eng.calls), 3)
            for call in eng.calls:
                self.assertIn("silver hair", call.positive_prompt)
                self.assertIn("navy sailor uniform", call.positive_prompt)
            plan_msg = next(m for m in updated["messages"] if m["kind"] == "director_plan")
            self.assertEqual(len(plan_msg["meta"]["council"]), 3)

    def test_repair_details_version_uses_low_denoise_hand_adetailer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sess = store.create_session("RepairTest")
            eng = FakeEngine()
            llm = FakeLLM(vision_enabled=True, scores=[88])
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)

            orch.start_run(
                RunRequest(
                    session_id=sess["session_id"],
                    message="水手服少女",
                    mode="single",
                    hires_mode="off",
                )
            )
            self._wait_idle(orch)
            orig_ver = store.get_session(sess["session_id"])["versions"][0]

            repaired = orch.repair_details_version(
                session_id=sess["session_id"],
                version_id=orig_ver["version_id"],
                engine_id="sd_webui",
                target="hand_face",
            )
            self.assertEqual(repaired["mode"], "repair_details")
            self.assertEqual(repaired["parent_version_id"], orig_ver["version_id"])
            self.assertLessEqual(eng.calls[-1].denoising_strength, 0.12)
            self.assertTrue(eng.calls[-1].use_adetailer)
            self.assertIn("hand_yolov8n.pt", eng.calls[-1].adetailer_models)
            self.assertEqual(store.get_session(sess["session_id"])["best_version_id"], repaired["version_id"])

    def test_clarify_before_draw_multi_round_and_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sess = store.create_session("ClarifyTest")
            eng = FakeEngine()
            llm = FakeLLM(
                vision_enabled=False,
                clarify_responses=[
                    {
                        "ready": False,
                        "intent": "draw",
                        "reply": "先確認畫面氛圍～",
                        "questions": [
                            {"id": "q1", "question": "想要哪種氛圍？", "multi_select": False, "options": ["（推薦）溫馨陽光", "雨夜浪漫"]}
                        ],
                    },
                    {
                        "ready": False,
                        "intent": "draw",
                        "reply": "再確認一下視角！",
                        "questions": [
                            {"id": "q2", "question": "鏡頭構圖？", "multi_select": False, "options": ["（推薦）半身特寫", "全身遠景"]}
                        ],
                    },
                    {"ready": True, "intent": "draw", "reply": "完全清楚了！", "questions": []},
                ],
            )
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)

            # Round 1: returns clarify_questions without drawing
            orch.start_run(
                RunRequest(
                    session_id=sess["session_id"],
                    message="畫水手服少女",
                    mode="single",
                    clarify_before_draw=True,
                    hires_mode="off",
                )
            )
            self._wait_idle(orch)
            updated = store.get_session(sess["session_id"])
            self.assertEqual(len(eng.calls), 0)
            self.assertEqual(updated["messages"][-1]["kind"], "clarify_questions")
            self.assertEqual(updated["messages"][-1]["meta"]["clarify_round"], 1)

            # Round 2: user answers q1 -> LLM still asks follow-up q2
            orch.start_run(
                RunRequest(
                    session_id=sess["session_id"],
                    message="想要哪種氛圍？：溫馨陽光",
                    mode="single",
                    clarify_before_draw=True,
                    clarify_round=1,
                    original_request="畫水手服少女",
                    clarify_answers=[{"question": "想要哪種氛圍？", "answer": "溫馨陽光"}],
                    hires_mode="off",
                )
            )
            self._wait_idle(orch)
            updated = store.get_session(sess["session_id"])
            self.assertEqual(len(eng.calls), 0)
            self.assertEqual(updated["messages"][-1]["kind"], "clarify_questions")
            self.assertEqual(updated["messages"][-1]["meta"]["clarify_round"], 2)

            # Round 3: ready=True -> proceeds to generate with original request + all Q&A answers
            orch.start_run(
                RunRequest(
                    session_id=sess["session_id"],
                    message="鏡頭構圖？：半身特寫",
                    mode="single",
                    clarify_before_draw=True,
                    clarify_round=2,
                    original_request="畫水手服少女",
                    clarify_answers=[
                        {"question": "想要哪種氛圍？", "answer": "溫馨陽光"},
                        {"question": "鏡頭構圖？", "answer": "半身特寫"},
                    ],
                    hires_mode="off",
                )
            )
            self._wait_idle(orch)
            self.assertEqual(len(eng.calls), 1)
            self.assertIn("畫水手服少女", llm.planned_requests[-1])
            self.assertIn("溫馨陽光", llm.planned_requests[-1])
            self.assertIn("半身特寫", llm.planned_requests[-1])

            # Test skip_clarify=True bypasses clarify_before_draw even if clarify_before_draw=True
            prev_clarify_calls = llm.clarify_calls
            orch.start_run(
                RunRequest(
                    session_id=sess["session_id"],
                    message="直接開畫吧",
                    mode="single",
                    clarify_before_draw=True,
                    skip_clarify=True,
                    original_request="畫水手服少女",
                    hires_mode="off",
                )
            )
            self._wait_idle(orch)
            self.assertEqual(llm.clarify_calls, prev_clarify_calls)
            self.assertEqual(len(eng.calls), 2)

    def test_storyboard_custom_large_scene_count_batches(self) -> None:
        import json as _json

        llm = GemmaService()
        batch1 = {
            "story_title": "水手服的八幕物語",
            "reply": "展開成八幕連環！",
            "character_anchor": "1girl, solo, silver hair, amber eyes, navy sailor uniform",
            "scenes": [
                {
                    "scene_no": i,
                    "title": f"第{i}幕",
                    "caption_zh": f"劇情{i}",
                    "positive_prompt": f"scene_{i}",
                    "negative_prompt": "blurry",
                }
                for i in range(1, 6)
            ],
        }
        batch2 = {
            "scenes": [
                {
                    "scene_no": i,
                    "title": f"第{i}幕",
                    "caption_zh": f"劇情{i}",
                    "positive_prompt": f"scene_{i}",
                    "negative_prompt": "blurry",
                }
                for i in range(6, 9)
            ],
        }
        replies = [_json.dumps(batch1, ensure_ascii=False), _json.dumps(batch2, ensure_ascii=False)]
        llm._chat_completion = MagicMock(side_effect=lambda *a, **k: replies.pop(0))

        sb = llm.plan_storyboard("水手服少女的一天", scene_count=8)
        self.assertEqual(len(sb["scenes"]), 8)
        self.assertEqual([s["scene_no"] for s in sb["scenes"]], list(range(1, 9)))
        for s in sb["scenes"]:
            self.assertIn("silver hair", s["positive_prompt"])
            self.assertIn("navy sailor uniform", s["positive_prompt"])

    def test_critique_expert_council_and_default_target_90(self) -> None:
        import json as _json

        self.assertEqual(RunRequest(session_id="s", message="m").target_score, 90)

        # Real GemmaService.critique_image parses dynamic council from single-turn JSON
        real_llm = GemmaService()
        real_llm.status = lambda: {"online": True, "vision_enabled": True}
        mock_payload = {
            "overall_score": 92,
            "passed": True,
            "subscores": {"character": 93, "composition": 92, "anatomy": 91, "aesthetics": 92},
            "checklist_results": [{"item": "服裝細節", "ok": True, "note": "精緻"}],
            "defects": [],
            "summary_zh": "整體自然流暢",
            "fix_strategy": "accept",
            "add_tags": [],
            "remove_tags": [],
            "recommended_denoise": 0.45,
            "council": [
                {"role": "👗 領結褶皺考據師", "comment": "水手領折線立體"},
                {"role": "🦴 骨科住院醫師", "comment": "五指根數正確無脫臼"},
                {"role": "🎭 腦洞劇作家", "comment": "眼神像剛偷買到最後一顆草莓大福！"},
            ],
        }
        real_llm._chat_completion = MagicMock(return_value=_json.dumps(mock_payload, ensure_ascii=False))
        crit = real_llm.critique_image(
            _make_png((120, 180, 220)),
            user_request="畫水手服少女",
            positive_prompt="1girl, sailor uniform",
            negative_prompt="bad hands",
            checklist=["服裝細節"],
            use_expert_council=True,
        )
        self.assertTrue(crit["passed"])
        self.assertEqual(len(crit["council"]), 3)

        # Orchestrator saves council metadata into critique chat message
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sess = store.create_session("CritiqueCouncilTest")
            eng = FakeEngine()
            llm = FakeLLM(vision_enabled=True, scores=[92])
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)
            orch.start_run(
                RunRequest(
                    session_id=sess["session_id"],
                    message="畫水手服少女",
                    mode="single",
                    use_expert_council=True,
                    hires_mode="off",
                )
            )
            self._wait_idle(orch)
            updated = store.get_session(sess["session_id"])
            crit_msg = next(m for m in updated["messages"] if m["kind"] == "critique")
            self.assertGreaterEqual(len(crit_msg["meta"]["council"]), 2)

    def test_resolve_prompt_conflicts_strips_solo_and_ghost_neg_conflicts(self) -> None:
        pos = "1girl, solo, blue serafuku, ghostly hand reaching out, dark shadow"
        neg = "large breasts, thick thighs, silhouette, backlighting, extra limbs, mutated hands, bad hands"
        clean_pos, clean_neg = resolve_prompt_conflicts(pos, neg)
        pos_tags = [t.strip().lower() for t in clean_pos.split(",")]
        neg_tags = [t.strip().lower() for t in clean_neg.split(",")]
        self.assertNotIn("solo", pos_tags)
        self.assertNotIn("silhouette", neg_tags)
        self.assertNotIn("backlighting", neg_tags)
        self.assertNotIn("extra limbs", neg_tags)
        self.assertIn("large breasts", neg_tags)
        self.assertIn("thick thighs", neg_tags)
        self.assertIn("mutated hands", neg_tags)

    def test_missing_element_defect_forces_txt2img_and_front_loaded_tags(self) -> None:
        crit = enforce_critique_guardrails(
            {
                "overall_score": 78,
                "passed": False,
                "subscores": {"character": 85, "composition": 72, "anatomy": 72, "aesthetics": 85},
                "checklist_results": [{"item": "ghost hand", "ok": True}],
                "defects": ["關鍵元素（幽靈手）缺失"],
                "fix_strategy": "img2img_fix",
            },
            target_score=90,
        )
        self.assertEqual(crit["fix_strategy"], "refine_prompt")

        boosted = apply_tag_delta(
            "t1, t2, t3, t4, t5, t6, t7, t8, t9",
            add_tags=["ghostly hand"],
            prioritize_add=True,
        )
        parts = [p.strip() for p in boosted.split(",")]
        self.assertEqual(parts[6], "(ghostly hand:1.25)")

    def test_contact_sheet_renders_cjk_without_error(self) -> None:
        sheet = build_contact_sheet_bytes(
            [("1. 初入幽境 (88)", _make_png((80, 90, 120))), ("2. 幽靈之手 (91)", _make_png((120, 80, 90)))],
            header_title="午夜水手與幽靈醫院 · 總覽",
        )
        self.assertGreater(len(sheet), 200)


if __name__ == "__main__":
    unittest.main()
