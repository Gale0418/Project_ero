"""Tests for Agentic Image Generation loop, backtracking, guardrails, and degradation."""

from __future__ import annotations

from dataclasses import replace
import io
import json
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
from webui.llm_service import (
    GemmaService, apply_night_lighting, apply_tag_delta, enforce_critique_guardrails,
    extract_json_object, prioritize_subject_tags, requests_night, resolve_prompt_conflicts, visual_brief_checks,
)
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
            "council_decision": "先交代避雨的動機再切近景" if council else "",
            "scenes": [
                {"scene_no": 1, "title": "進門", "caption_zh": "推開門鈴", "character_beat": "她怕麻煩別人，先在門邊把傘收好。", "positive_prompt": f"{anchor}, entering cafe", "negative_prompt": "blurry"},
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

    def test_auto_review_off_is_one_shot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sid = store.create_session("關閉自動驗收")["session_id"]
            eng = FakeEngine()
            llm = FakeLLM(vision_enabled=True, clarify_responses=[{"ready": False, "questions": ["?"]}])
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)
            orch.start_run(RunRequest(
                sid, "sunset portrait", mode="auto_loop", max_iterations=5,
                supervision="unattended", auto_review=False, clarify_before_draw=False,
            ))
            self._wait_idle(orch)
            result = store.get_session(sid)
            self.assertEqual(llm.clarify_calls, 0)
            self.assertEqual(llm.critique_calls, 0)
            self.assertEqual(len(eng.calls), 1)
            self.assertEqual(len(result["versions"]), 1)
            self.assertIn("未執行自動驗收", result["messages"][-1]["content"])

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

            plan = llm.plan_generation("畫成年女性穿乳膠服")
            plan["positive_prompt"] = "1girl, adult woman, latex, (large breasts:1.3)"
            with patch.object(llm, "plan_generation", return_value=plan):
                orch.start_run(
                    RunRequest(
                        session_id=sess["session_id"],
                        message="畫成年女性穿乳膠服",
                        mode="auto_loop",
                        max_iterations=2,
                        target_score=85,
                        hires_mode="off",
                    )
                )
                self._wait_idle(orch)

            self.assertEqual(len(eng.calls), 2)
            self.assertIn("latex", eng.calls[0].positive_prompt)
            versions = store.get_session(sess["session_id"])["versions"]
            for call, version in zip(eng.calls, versions, strict=True):
                self.assertIn("large breasts", call.negative_prompt)
                self.assertIn("thick thighs", call.negative_prompt)
                self.assertIn("fair skin", call.positive_prompt)
                self.assertNotIn("large breasts", call.positive_prompt)
                self.assertEqual(version["positive_prompt"], call.positive_prompt)
                self.assertEqual(version["negative_prompt"], call.negative_prompt)

    def test_night_requirement_reaches_the_engine_and_review_on_every_round(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            prefs = PreferencesStore(Path(tmp) / "prefs.json")
            prefs.update(global_positive_prefix="soft natural lighting, clean lineart", enable_web_tag_lookup=False)
            sid = store.create_session("夜間測試")["session_id"]
            engine = FakeEngine()
            llm = FakeLLM(scores=[70, 93])
            orch = AtelierOrchestrator(store, llm, {"sd_webui": engine}, prefs=prefs, min_free_ram_gb=0)
            plan = llm.plan_generation("夜間咖啡廳")
            plan["negative_prompt"] = "(dark:1.2), night, bad hands"
            with patch.object(llm, "plan_generation", return_value=plan), patch.object(
                llm, "critique_image", wraps=llm.critique_image
            ) as review:
                orch.start_run(RunRequest(
                    session_id=sid, message="畫一張晚上咖啡廳裡的人物", mode="auto_loop", max_iterations=2,
                    hires_mode="off",
                ))
                self._wait_idle(orch)

            self.assertEqual(len(engine.calls), 2)
            for call in engine.calls:
                self.assertTrue(call.positive_prompt.startswith("1girl, white hair, cat ears"))
                self.assertIn("(night:1.25)", call.positive_prompt)
                self.assertNotIn("natural lighting", call.positive_prompt)
                self.assertNotIn("dark", call.negative_prompt)
                self.assertNotIn("night", call.negative_prompt)
                self.assertIn("clean lineart", call.positive_prompt)
            self.assertEqual([call.kwargs["required_checks"][0]["id"] for call in review.call_args_list], ["night_scene"] * 2)

    def test_night_lighting_and_subject_order_preserve_explicit_tags(self) -> None:
        for text in ("不是夜間", "不要畫夜景", "避免出現夜景", "從白天一路拍到晚上", "not a night scene"):
            with self.subTest(text=text):
                self.assertFalse(requests_night(text))
        self.assertTrue(requests_night("畫一張深夜的海邊"))
        self.assertTrue(requests_night("畫一張夜間的海邊，不要白天"))
        self.assertEqual(visual_brief_checks("daylight", "避免描寫性交"), [])
        positive = "anime style, moonlit beach, (silver hair:1.25), smiling, sitting, (night_sky:1.3), sunrise, soft light"
        ordered = prioritize_subject_tags(positive, ["silver hair", "smiling", "sitting"])
        result = apply_night_lighting(ordered, "(dark:1.2), low quality, underexposed")
        self.assertEqual(result, (
            "(silver hair:1.25), smiling, sitting, anime style, moonlit beach, (night_sky:1.3), soft light",
            "low quality, underexposed",
        ))
        self.assertEqual(apply_night_lighting(*result), result)
        self.assertEqual(
            prioritize_subject_tags("style, sitting, room, pale blonde hair, direct gaze, 1girl", ["sitting"]),
            "1girl, pale blonde hair, direct gaze, sitting, style, room",
        )

    def test_explicit_core_action_and_model_authored_details_precede_the_background(self) -> None:
        llm = GemmaService()
        with patch.object(llm, "_chat_completion", return_value='{"positive_tags": ["pelvis"]}'):
            completed = llm._complete_visible_anatomy(
                "畫成年夫妻做愛，要看得到兩人的姿勢",
                "bedroom, adult woman, adult man, direct gaze, explicit sexual act, night",
                "blurry",
                subject_tags=["adult woman", "adult man", "direct gaze", "explicit sexual act"],
            )
        self.assertEqual(completed, (
            "adult woman, adult man, direct gaze, explicit sexual act, (sex:1.25), pelvis, bedroom, night"
        ))

    def test_explicit_adult_spouses_keep_distinct_roles_and_valid_weights(self) -> None:
        llm = GemmaService()
        request = "畫兩位成年夫妻，妻子短金髮，丈夫短棕髮，在夜間談話。"
        result = llm._complete_visible_anatomy(
            request, "room, short blonde hair:1.25, short brown hair, night", "",
            subject_tags=["short blonde hair", "short brown hair"],
        )
        self.assertEqual(result, (
            "1girl, 1boy, adult woman, adult man, (short blonde hair:1.25), short brown hair, room, night"
        ))
        self.assertEqual([x["id"] for x in visual_brief_checks(result, request)], ["night_scene", "adult_pair"])
        self.assertEqual(visual_brief_checks("two women", "兩位成年女性，畫兩人的閒談"), [])

    def test_prompt_only_returns_the_planned_tags_as_chat(self) -> None:
        llm = GemmaService()
        planned = json.dumps({
            "action": "prompt",
            "reply": "親切的對話",
            "positive_prompt": "adult woman, black lace lingerie, latex",
            "negative_prompt": "blurry, watermark",
        })
        with patch.object(llm, "status", return_value={"vision_enabled": False}), patch.object(
            llm, "_chat_completion", return_value=planned
        ):
            for planner in (llm.plan_generation, llm.plan_with_expert_council):
                with self.subTest(planner=planner.__name__):
                    result = planner("只寫成年角色的提示詞")
                    self.assertEqual(result["action"], "chat")
                    self.assertIn("black lace lingerie, latex", result["reply"])
                    self.assertIn("blurry, watermark", result["reply"])
                    self.assertEqual(planner("請畫", force_generate=True)["action"], "generate")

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
            self.assertFalse(updated["versions"][-1]["passed"])
            self.assertIn("第 3 幕驗收未通過", updated["messages"][-1]["content"])
            self.assertFalse(updated["messages"][-1]["meta"]["promoted"])
            for message in updated["messages"]:
                if message.get("kind") == "critique" and message["meta"]["passed"] is False:
                    self.assertFalse(message["meta"]["promoted"])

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
                    scene_count=10,
                    use_adetailer=True,
                    hires_mode="off",
                )
            )
            self._wait_idle(orch)

            updated = store.get_session(sess["session_id"])
            self.assertEqual(len(updated["versions"]), 1)
            self.assertIsNone(updated.get("storyboard_draft"))
            self.assertEqual(len(eng.calls), 1)
            self.assertTrue(eng.calls[0].use_adetailer)
            self.assertEqual(llm.critique_calls, 1)
            self.assertEqual(updated["versions"][0]["score"], 76)
            self.assertFalse(updated["versions"][0]["passed"])
            self.assertNotIn("刷新最佳", str(updated["messages"]))
            self.assertIn("未通過", updated["messages"][-1]["content"])

    def test_failed_review_cannot_trigger_automatic_finalization(self) -> None:
        for mode in ("single", "tournament"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                store = SessionStore(Path(tmp))
                sid = store.create_session("待修版")["session_id"]
                eng = FakeEngine()
                orch = AtelierOrchestrator(
                    store, FakeLLM(vision_enabled=True, scores=[78]), {"sd_webui": eng},
                    prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0,
                )
                orch.start_run(RunRequest(
                    session_id=sid, mode=mode, message="全身構圖", target_score=90,
                    max_iterations=1, hires_mode="final_only", refiner_model="refiner.safetensors",
                ))
                self._wait_idle(orch)
                session = store.get_session(sid)
                self.assertEqual(len(eng.calls), 1 if mode == "single" else 4)
                self.assertFalse(any(v.get("is_hq_final") for v in session["versions"]))
                self.assertIn("未通過", session["messages"][-1]["content"])
                reviews = [m for m in session["messages"] if m.get("kind") == "critique"]
                self.assertTrue(reviews)
                self.assertTrue(all(m["meta"]["promoted"] is False for m in reviews))

    def test_supervised_single_waits_for_edit_and_uses_saved_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sid = store.create_session("單圖核准")["session_id"]
            eng = FakeEngine()
            llm = FakeLLM(vision_enabled=True)
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)
            orch.start_run(RunRequest(
                sid, "畫白髮貓耳", mode="single", supervision="supervised", auto_review=False,
                reference_image_b64="fake-reference-payload",
            ))
            self._wait_idle(orch)
            draft = orch.get_session(sid)["storyboard_draft"]
            self.assertEqual(draft["status"], "pending")
            self.assertEqual(draft["output_mode"], "single")
            self.assertFalse(draft["auto_review"])
            self.assertEqual(eng.calls, [])
            self.assertEqual(llm.planned_requests, ["畫白髮貓耳"])
            self.assertEqual(store.get_session(sid)["_storyboard_request"]["reference_image_b64"], "fake-reference-payload")

            edited_scene = dict(draft["scenes"][0], positive_prompt="blue hair, rainy street")
            edited = orch.edit_storyboard(sid, draft["draft_id"], {"revision": draft["revision"], "scenes": [edited_scene]})
            orch.edit_storyboard(sid, draft["draft_id"], {"revision": edited["revision"]}, approve=True)
            self._wait_idle(orch)
            result = orch.get_session(sid)
            self.assertEqual(result["storyboard_draft"]["status"], "completed")
            self.assertEqual(eng.calls[0].positive_prompt, "blue hair, rainy street")
            self.assertEqual(llm.planned_requests, ["畫白髮貓耳"])
            self.assertEqual(llm.critique_calls, 0)
            self.assertIn("人工檢視", result["messages"][-1]["content"])

    def test_supervised_tournament_without_auto_review_keeps_manual_selection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sid = store.create_session("選秀核准")["session_id"]
            eng = FakeEngine()
            llm = FakeLLM(vision_enabled=True)
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)
            orch.start_run(RunRequest(
                sid, "畫紅髮魔法師", mode="tournament", supervision="supervised", auto_review=False,
                max_iterations=4, hires_mode="always", refiner_model="refiner.safetensors",
            ))
            self._wait_idle(orch)
            draft = orch.get_session(sid)["storyboard_draft"]
            self.assertEqual(draft["status"], "pending")
            self.assertEqual(draft["output_mode"], "tournament")
            self.assertEqual(eng.calls, [])

            edited_scene = dict(draft["scenes"][0], positive_prompt="red hair, wizard hat")
            edited = orch.edit_storyboard(sid, draft["draft_id"], {"revision": draft["revision"], "scenes": [edited_scene]})
            orch.edit_storyboard(sid, draft["draft_id"], {"revision": edited["revision"]}, approve=True)
            self._wait_idle(orch)
            result = orch.get_session(sid)
            self.assertEqual(result["storyboard_draft"]["status"], "completed")
            self.assertEqual(len(eng.calls), 4)
            self.assertTrue(all(call.positive_prompt == "red hair, wizard hat" for call in eng.calls))
            self.assertEqual(llm.critique_calls, 0)
            self.assertEqual(sum(v["mode"] == "tournament_candidate" for v in result["versions"]), 4)
            self.assertEqual(sum(v["mode"] == "contact_sheet" for v in result["versions"]), 1)
            summary = result["messages"][-1]
            self.assertIn("尚未自動評選", summary["content"])
            self.assertFalse(summary["meta"]["promoted"])

    def test_supervised_single_generation_failure_returns_to_pending_and_recovers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sid = store.create_session("單圖恢復")["session_id"]
            eng = FakeEngine()
            llm = FakeLLM(vision_enabled=False)
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)
            orch.start_run(RunRequest(sid, "single subject", mode="single", supervision="supervised", auto_review=False))
            self._wait_idle(orch)
            draft = orch.get_session(sid)["storyboard_draft"]
            original_generate = eng.generate
            fail = [True]

            def fail_once(request, cancel_event=None):
                if fail[0]:
                    fail[0] = False
                    raise RuntimeError("fake generation failure")
                return original_generate(request, cancel_event)

            with patch.object(eng, "generate", side_effect=fail_once):
                orch.edit_storyboard(sid, draft["draft_id"], {"revision": draft["revision"]}, approve=True)
                self._wait_idle(orch)
            pending = orch.get_session(sid)["storyboard_draft"]
            self.assertEqual(pending["status"], "pending")
            self.assertIn("fake generation failure", pending["render_error"])
            self.assertEqual(orch.get_session(sid)["versions"], [])
            orch.edit_storyboard(sid, draft["draft_id"], {"revision": pending["revision"]}, approve=True)
            self._wait_idle(orch)
            result = orch.get_session(sid)
            self.assertEqual(result["storyboard_draft"]["status"], "completed")
            self.assertEqual(len(result["versions"]), 1)
            self.assertEqual(llm.planned_requests, ["single subject"])

    def test_supervised_single_preserves_explicit_base_version_img2img(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sid = store.create_session("參考既有版本")["session_id"]
            eng = FakeEngine()
            llm = FakeLLM(vision_enabled=False)
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)
            orch.start_run(RunRequest(sid, "base image", mode="single", auto_review=False))
            self._wait_idle(orch)
            base_id = store.get_session(sid)["versions"][0]["version_id"]
            orch.start_run(RunRequest(
                sid, "refine the base", mode="single", supervision="supervised", auto_review=False,
                base_version_id=base_id, denoise=0.31,
            ))
            self._wait_idle(orch)
            draft = orch.get_session(sid)["storyboard_draft"]
            orch.edit_storyboard(sid, draft["draft_id"], {"revision": draft["revision"]}, approve=True)
            self._wait_idle(orch)
            self.assertEqual(len(eng.calls), 2)
            self.assertEqual(eng.calls[1].mode, "img2img")
            self.assertIsNotNone(eng.calls[1].init_image_bytes)
            refined = store.get_session(sid)["versions"][-1]
            self.assertEqual(refined["parent_version_id"], base_id)
            self.assertEqual(refined["denoise"], 0.31)
            self.assertEqual(eng.calls[1].denoising_strength, 0.31)

    def test_supervised_image_preview_is_available_while_engine_is_offline(self) -> None:
        class OfflineEngine(FakeEngine):
            def check_health(self):
                status = super().check_health()
                status.online = False
                return status

        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sid = store.create_session("離線時先預覽")["session_id"]
            engine = OfflineEngine()
            llm = FakeLLM(vision_enabled=False)
            orch = AtelierOrchestrator(store, llm, {"sd_webui": engine}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)
            orch.start_run(RunRequest(sid, "offline preview", mode="single", supervision="supervised"))
            self._wait_idle(orch)
            draft = orch.get_session(sid)["storyboard_draft"]
            self.assertEqual(draft["status"], "pending")
            self.assertEqual(engine.calls, [])

    def test_storyboard_auto_review_off_still_renders_panels_and_sheet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sid = store.create_session("人工驗收分鏡")["session_id"]
            eng = FakeEngine()
            llm = FakeLLM(vision_enabled=True)
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)
            orch.start_run(RunRequest(
                sid, "雨天咖啡廳", mode="storyboard", supervision="unattended", auto_review=False, scene_count=2,
            ))
            self._wait_idle(orch)
            result = orch.get_session(sid)
            draft = result["storyboard_draft"]
            self.assertEqual(draft["status"], "completed")
            self.assertFalse(draft["auto_review"])
            self.assertEqual(len(eng.calls), 2)
            self.assertEqual(llm.critique_calls, 0)
            self.assertEqual(sum(v["mode"] == "storyboard_panel" for v in result["versions"]), 2)
            self.assertEqual(result["versions"][-1]["mode"], "storyboard_sheet")
            self.assertIn("未執行 Vision 自動驗收", result["messages"][-1]["content"])

    def test_reference_image_reaches_expert_single_and_storyboard_planners(self) -> None:
        for mode in ("single", "storyboard"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                store = SessionStore(Path(tmp))
                sid = store.create_session("專家附圖")["session_id"]
                engine = FakeEngine()
                llm = FakeLLM(vision_enabled=False)
                orch = AtelierOrchestrator(store, llm, {"sd_webui": engine}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)
                seen = []
                if mode == "single":
                    original = llm.plan_with_expert_council
                    def capture(*args, **kwargs):
                        seen.append(kwargs.get("user_reference_image_b64"))
                        return original(*args, **kwargs)
                    with patch.object(llm, "plan_with_expert_council", side_effect=capture):
                        orch.start_run(RunRequest(
                            sid, "adult character", mode=mode, use_expert_council=True,
                            supervision="supervised", reference_image_b64="soft-reference",
                        ))
                        self._wait_idle(orch)
                else:
                    original = llm.plan_storyboard
                    def capture(*args, **kwargs):
                        seen.append(kwargs.get("user_reference_image_b64"))
                        return original(*args, **kwargs)
                    with patch.object(llm, "plan_storyboard", side_effect=capture):
                        orch.start_run(RunRequest(
                            sid, "adult character", mode=mode, use_expert_council=True,
                            supervision="supervised", scene_count=2, reference_image_b64="soft-reference",
                        ))
                        self._wait_idle(orch)
                self.assertEqual(seen, ["soft-reference"])
                self.assertEqual(engine.calls, [])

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

    def test_supervised_storyboard_keeps_edits_and_resumes_at_unfinished_scene(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sid = store.create_session("分鏡核准")["session_id"]
            engine = FakeEngine()
            llm = FakeLLM(vision_enabled=False)
            orch = AtelierOrchestrator(store, llm, {"sd_webui": engine}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)
            req = RunRequest(sid, "朋友一起玩遊戲", mode="storyboard", storyboard_mode="supervised", scene_count=2)

            with patch.object(llm, "plan_storyboard", wraps=llm.plan_storyboard) as plan:
                orch.start_run(req)
                self._wait_idle(orch)
                draft = orch.get_session(sid)["storyboard_draft"]
                self.assertEqual(draft["status"], "pending")
                self.assertEqual(engine.calls, [])
                self.assertNotIn("_storyboard_request", orch.get_session(sid))
                cast = [
                    {"id": "mina", "name": "Mina", "appearance": "gold hair, red hoodie"},
                    {"id": "yuna", "name": "Yuna", "appearance": "black hair, blue sweater"},
                ]
                scenes = [
                    {
                        "scene_no": scene["scene_no"], "positive_prompt": f"co-op gaming, scene {scene['scene_no']}",
                        "negative_prompt": "no neon", "placements": [
                            {"character_id": "mina", "position": "left", "action": "holds a controller"},
                            {"character_id": "yuna", "position": "right", "action": "laughs"},
                        ], "crowd": "",
                    }
                    for scene in draft["scenes"]
                ]
                edited = {"revision": draft["revision"], "cast": cast, "scenes": scenes}
                saved = orch.edit_storyboard(sid, draft["draft_id"], edited)
                with self.assertRaises(RuntimeError):
                    orch.edit_storyboard(sid, draft["draft_id"], edited, approve=True)

                generate = engine.generate

                def fail_second(request, cancel_event=None):
                    if "scene 2" in request.positive_prompt:
                        raise RuntimeError("測試繪圖引擎中斷")
                    return generate(request, cancel_event)

                with patch.object(engine, "generate", side_effect=fail_second):
                    orch.edit_storyboard(sid, draft["draft_id"], {"revision": saved["revision"]}, approve=True)
                    self._wait_idle(orch)
                pending = orch.get_session(sid)["storyboard_draft"]
                self.assertEqual(pending["status"], "pending")
                first_version = pending["scenes"][0]["rendered_version_id"]
                self.assertEqual(engine.calls[0].scene_cast, cast)
                self.assertEqual(engine.calls[0].positive_prompt, "co-op gaming, scene 1")
                self.assertEqual(engine.calls[0].negative_prompt, "no neon")
                self.assertEqual(engine.calls[0].scene_placements, scenes[0]["placements"])
                self.assertFalse(engine.calls[0].use_adetailer)

                orch.edit_storyboard(sid, draft["draft_id"], {"revision": pending["revision"]}, approve=True)
                self._wait_idle(orch)
                result = orch.get_session(sid)
                self.assertEqual(result["storyboard_draft"]["status"], "completed")
                self.assertEqual([v["mode"] for v in result["versions"]], [
                    "storyboard_panel", "storyboard_panel", "storyboard_sheet",
                ])
                self.assertEqual(result["versions"][0]["version_id"], first_version)
                self.assertEqual(len(engine.calls), 2)
                self.assertEqual(plan.call_count, 1)

    def test_storyboard_clarification_and_supervision_are_independent(self) -> None:
        for supervision in ("supervised", "unattended"):
            for clarify in (False, True):
                with self.subTest(supervision=supervision, clarify=clarify), tempfile.TemporaryDirectory() as tmp:
                    store = SessionStore(Path(tmp))
                    sid = store.create_session("演唱會")["session_id"]
                    engine = FakeEngine()
                    question = {"id": "light", "question": "想要哪種光線？", "options": ["暖光"]}
                    llm = FakeLLM(vision_enabled=False, clarify_responses=[{"ready": False, "questions": [question]}])
                    orch = AtelierOrchestrator(store, llm, {"sd_webui": engine}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)
                    request = RunRequest(
                        sid, "演唱會群眾", mode="storyboard", supervision=supervision, scene_count=2,
                        clarify_before_draw=clarify, auto_review=False, hires_mode="off",
                    )
                    orch.start_run(request)
                    self._wait_idle(orch)
                    if clarify:
                        waiting = store.get_session(sid)
                        self.assertEqual(waiting["messages"][-1]["kind"], "clarify_questions")
                        self.assertIsNone(waiting.get("storyboard_draft"))
                        self.assertEqual(len(engine.calls), 0)
                        orch.start_run(replace(
                            request, message="暖光", clarify_round=1, original_request=request.message,
                            clarify_answers=[{"question": question["question"], "answer": "暖光"}],
                        ))
                        self._wait_idle(orch)

                    expected_status = "pending" if supervision == "supervised" else "completed"
                    self.assertEqual(llm.clarify_calls, 2 if clarify else 0)
                    self.assertEqual(len(engine.calls), 0 if supervision == "supervised" else 2)
                    self.assertEqual(orch.get_session(sid)["storyboard_draft"]["status"], expected_status)

    def test_storyboard_preserves_images_if_vision_cannot_parse_the_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sid = store.create_session("驗收服務中斷")["session_id"]
            engine = FakeEngine()
            llm = FakeLLM(vision_enabled=True)
            orch = AtelierOrchestrator(store, llm, {"sd_webui": engine}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)
            with patch.object(llm, "critique_image", side_effect=ValueError("invalid JSON")):
                orch.start_run(RunRequest(
                    sid, "演唱會群眾", mode="storyboard", storyboard_mode="unattended", scene_count=2,
                ))
                self._wait_idle(orch)
            result = orch.get_session(sid)
            self.assertEqual(result["storyboard_draft"]["status"], "completed")
            self.assertIn("視覺驗收尚未完成", result["storyboard_draft"]["diagnostic"])
            self.assertEqual(len(engine.calls), 2)
            self.assertEqual(len(result["versions"]), 3)
            self.assertIsNone(result["versions"][0]["score"])

    def test_storyboard_blocks_a_continuation_that_lost_named_placements(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sid = store.create_session("續批角色連戲")["session_id"]
            engine = FakeEngine()
            llm = FakeLLM(vision_enabled=False)
            orch = AtelierOrchestrator(store, llm, {"sd_webui": engine}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)
            plan = llm.plan_storyboard("同一位成年角色", scene_count=2)
            plan["cast"] = [{"id": "lead", "name": "主角", "appearance": "middle-aged adult, average build"}]
            plan["scenes"][0]["placements"] = [{"character_id": "lead", "position": "center", "action": "wave"}]
            with patch.object(llm, "plan_storyboard", return_value=plan):
                orch.start_run(RunRequest(sid, "同一位成年角色", mode="storyboard", scene_count=2))
                self._wait_idle(orch)
            result = orch.get_session(sid)
            self.assertEqual(engine.calls, [])
            self.assertEqual(result["storyboard_draft"]["status"], "pending")
            self.assertIn("第 2 幕缺少具名角色", result["storyboard_draft"]["render_error"])

    def test_storyboard_prefers_verified_cast_and_action_to_a_high_score(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sid = store.create_session("必要條件驗收")["session_id"]
            engine = FakeEngine()
            llm = FakeLLM(vision_enabled=True)
            orch = AtelierOrchestrator(store, llm, {"sd_webui": engine}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)
            plan = llm.plan_storyboard("同一位成年角色", scene_count=2)
            plan["cast"] = [{
                "id": "lead", "name": "主角", "appearance": "middle-aged adult, average build",
                "default_wardrobe": "overcoat",
            }]
            for scene in plan["scenes"]:
                scene["placements"] = [{
                    "character_id": "lead", "position": "center", "action": "raises left hand",
                    "wardrobe": "blue sweater",
                }]

            def review(_image, *, round_index, required_checks, **_kwargs):
                wrong = round_index == 1
                self.assertIn("blue sweater", required_checks[1]["description"])
                return {
                    "overall_score": 99 if wrong else 85,
                    "passed": True,
                    "required_results": [
                        {"id": check["id"], "status": "mismatch" if wrong else "match", "evidence": "圖中細節"}
                        for check in required_checks
                    ],
                }

            with patch.object(llm, "plan_storyboard", return_value=plan), patch.object(llm, "critique_image", side_effect=review):
                orch.start_run(RunRequest(sid, "同一位成年角色", mode="storyboard", scene_count=2, max_iterations=2))
                self._wait_idle(orch)
            result = orch.get_session(sid)
            frames = [v for v in result["versions"] if v["mode"] == "storyboard_panel"]
            self.assertEqual([v["score"] for v in frames], [78, 85, 78, 85])
            self.assertFalse(frames[0]["passed"])
            self.assertEqual(
                [scene["rendered_version_id"] for scene in result["storyboard_draft"]["scenes"]],
                [frames[1]["version_id"], frames[3]["version_id"]],
            )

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
    def test_llm_service_json_stream_fails_fast_on_reserved_token_prefix(self, mock_post: MagicMock) -> None:
        import json as _json

        llm = GemmaService()
        llm._probe_health = lambda: (True, False, None)

        def make_response(parts: list[str]) -> MagicMock:
            response = MagicMock()
            response.ok = True
            response.headers = {"content-type": "text/event-stream"}
            response.iter_lines.return_value = [
                f'data: {{"choices": [{{"delta": {{"content": {_json.dumps(part)}}}}}]}}'
                for part in parts
            ] + ["data: [DONE]"]
            response.__enter__ = lambda s: s
            response.__exit__ = lambda s, *a: False
            return response

        request = [{"role": "user", "content": "只輸出單一合法 JSON 物件。"}]
        for token_id in (0, 49, 9999):
            for sep in ("", "\n", " \t"):
                for width in (1, 2, 7, 13, 40):
                    with self.subTest(token_id=token_id, sep=sep, width=width):
                        marker = f"<unused{token_id}>"
                        stuck = sep.join([marker] * 3)
                        parts = [stuck[i:i + width] for i in range(0, len(stuck), width)]
                        mock_post.return_value = make_response(parts)
                        with self.assertRaisesRegex(RuntimeError, "Gemma 推論輸出異常.*保留 token"):
                            llm._chat_completion(request)

                        mock_post.return_value = make_response(parts)
                        self.assertEqual(llm.chat("請原樣重複這段普通文字。"), stuck)

                        json_text = _json.dumps({"reply": stuck})
                        mock_post.return_value = make_response([json_text])
                        self.assertEqual(llm._chat_completion(request), json_text)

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
            personality = "有禮貌，怕弄濕店裡地板"
            sess = store.create_session("StoryboardAnchorTest", character_personality=personality)
            eng = FakeEngine()
            llm = FakeLLM(vision_enabled=False)
            orch = AtelierOrchestrator(store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0)

            with patch.object(llm, "plan_storyboard", wraps=llm.plan_storyboard) as plan:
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
            self.assertEqual(plan.call_args.kwargs["character_personality"], personality)

            updated = store.get_session(sess["session_id"])
            self.assertIn("silver hair", updated["character_bible"])
            self.assertEqual(len(eng.calls), 3)
            for call in eng.calls:
                self.assertIn("silver hair", call.positive_prompt)
                self.assertIn("navy sailor uniform", call.positive_prompt)
                self.assertNotIn(personality, call.positive_prompt)
            plan_msg = next(m for m in updated["messages"] if m["kind"] == "director_plan")
            self.assertEqual(len(plan_msg["meta"]["council"]), 3)
            self.assertEqual(plan_msg["meta"]["council_decision"], "先交代避雨的動機再切近景")
            self.assertEqual(plan_msg["meta"]["story_beats"][0]["character_beat"], "她怕麻煩別人，先在門邊把傘收好。")

    def test_partial_storyboard_keeps_requested_count_and_saved_panels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            sid = store.create_session("PartialStoryboard")["session_id"]
            eng = FakeEngine()
            llm = FakeLLM(vision_enabled=False)
            orch = AtelierOrchestrator(
                store, llm, {"sd_webui": eng}, prefs=self._isolated_prefs(tmp), min_free_ram_gb=0.0
            )
            events = orch.broker.subscribe(sid)
            orch.start_run(RunRequest(session_id=sid, message="雨天咖啡廳", mode="storyboard", scene_count=4))
            self._wait_idle(orch)
            emitted = []
            while not events.empty():
                emitted.append(events.get_nowait())
            stages = [e for e in emitted if e["type"] == "stage_changed" and e["stage"] == "generating"]
            self.assertEqual([event["max_rounds"] for event in stages], [4, 4, 4])
            finished = next(e for e in emitted if e["type"] == "loop_finished")
            self.assertEqual(finished["status"], "partial")
            self.assertIn("3/4", finished["diagnostic"])
            self.assertEqual(len(eng.calls), 3)
            self.assertTrue(finished["best_version_id"])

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
                {"role": "角色連戲顧問", "comment": "水手領折線立體"},
                {"role": "視覺構圖顧問", "comment": "領結未被手遮住", "responds_to": "角色連戲顧問"},
                {"role": "敘事節奏顧問", "comment": "觀眾先看到她手裡的信"},
            ],
            "council_decision": "先突出持信的動作",
        }
        complete = _json.dumps(mock_payload, ensure_ascii=False)
        real_llm._chat_completion = MagicMock(side_effect=[complete[:-1], complete])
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
        self.assertEqual(crit["council_diagnostic"], "")
        self.assertEqual(crit["council_decision"], "先突出持信的動作")
        first_call, repair_call = real_llm._chat_completion.call_args_list
        self.assertGreater(first_call.kwargs["max_tokens"], 680)
        self.assertIn("不可補造", repair_call.args[0][1]["content"])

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
