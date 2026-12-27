"""Focused tests for storyboard continuations and council replies."""

import base64
import io
import json
import unittest
from unittest.mock import patch

from PIL import Image

from webui.llm_service import COUNCIL_CORE_ROLES, GemmaService, _council_fields


def _scene(number: int) -> dict[str, object]:
    return {
        "scene_no": number,
        "title": f"第 {number} 幕",
        "caption_zh": f"第{number}幕旁白",
        "character_beat": f"第{number}幕：遲疑／選擇／留下線索",
        "positive_prompt": f"fox spirit, scene {number}",
    }


class TestStoryboardPlanning(unittest.TestCase):
    def test_gemma_vision_batch_fits_full_body_image_attention(self) -> None:
        service = GemmaService()
        for vision in (True, False):
            with self.subTest(vision=vision), patch("webui.llm_service.subprocess.Popen") as spawn:
                service._spawn_process_locked(mode="cpu", with_vision=vision)
                args = spawn.call_args.args[0]
                service._proc = None
                batch = int(args[args.index("-b") + 1])
                microbatch = int(args[args.index("-ub") + 1])
                self.assertLessEqual(microbatch, batch)
                self.assertEqual(microbatch, 512 if vision else 256)

    def test_reference_visible_to_single_council_and_storyboard_planners(self) -> None:
        service = object.__new__(GemmaService)
        service.status = lambda: {"vision_enabled": True}
        image = io.BytesIO()
        Image.new("RGB", (8, 8), "green").save(image, format="PNG")
        reference = base64.b64encode(image.getvalue()).decode("ascii")
        image_plan = {"action": "generate", "positive_prompt": "board game cafe"}
        tests = [
            (service.plan_generation, image_plan, {}),
            (service.plan_with_expert_council, image_plan, {}),
            (service.plan_storyboard, {"scenes": [_scene(1), _scene(2)]}, {"scene_count": 2}),
        ]
        for plan, response, overrides in tests:
            with self.subTest(planner=plan.__name__), patch.object(service, "_chat_completion", return_value=json.dumps(response)) as completion:
                plan("請參考附件的構圖", user_reference_image_b64=reference, **overrides)
                content = completion.call_args.args[0][-1]["content"]
                self.assertIn("請參考附件的構圖", content[0]["text"])
                self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_director_adds_model_selected_visible_anatomy_from_the_current_brief(self) -> None:
        service = object.__new__(GemmaService)
        service.status = lambda: {"vision_enabled": False}
        replies = [
            json.dumps({"action": "generate", "positive_prompt": "(open hand:1.3), playing piano", "negative_prompt": "floating hands"}),
            json.dumps({"positive_tags": ["visible knuckles", "(fingertips touching keys:1.18)", "floating hands"]}),
        ]
        with patch.object(service, "_chat_completion", side_effect=replies) as completions:
            plan = service.plan_generation("畫鋼琴手部特寫，補足鏡頭所需的具體解剖細節", force_generate=True)

        self.assertEqual(completions.call_count, 2)
        self.assertIn("畫鋼琴手部特寫", completions.call_args.args[0][-1]["content"])
        self.assertIn("(open hand:1.3)", plan["positive_prompt"])
        self.assertIn("visible knuckles", plan["positive_prompt"])
        self.assertIn("(fingertips touching keys:1.18)", plan["positive_prompt"])
        self.assertNotIn("floating hands", plan["positive_prompt"])

    def test_explicit_generation_stops_after_two_invalid_json_replies(self) -> None:
        service = object.__new__(GemmaService)
        service.status = lambda: {"vision_enabled": False}
        with patch.object(service, "_chat_completion", side_effect=["not json", "still not json"]):
            with self.assertRaisesRegex(ValueError, "兩次.*合法 JSON"):
                service.plan_generation("畫成年女性在雨中跳舞", force_generate=True)

    def test_explicit_generation_stops_after_two_empty_positive_prompts(self) -> None:
        service = object.__new__(GemmaService)
        service.status = lambda: {"vision_enabled": False}
        replies = [
            json.dumps({"action": "generate", "positive_prompt": "", "negative_prompt": ""}),
            json.dumps({"action": "generate", "positive_prompt": "", "negative_prompt": ""}),
        ]
        with patch.object(service, "_chat_completion", side_effect=replies):
            with self.assertRaisesRegex(ValueError, "兩次仍未提供正向提示詞"):
                service.plan_generation("畫成年女性在雨中跳舞", character_bible="adult woman", force_generate=True)

    def test_named_friends_and_concert_crowds_keep_identity_separate(self) -> None:
        service = object.__new__(GemmaService)
        cast = [
            {"id": "mira", "name": "Mira", "appearance": "(blue bob hair:1.25), yellow hoodie"},
            {"id": "ren", "name": "Ren", "appearance": "black ponytail, green jacket"},
            {"id": "singer", "name": "Singer", "appearance": "long silver hair, red stage outfit"},
        ]
        scenes = [
            {
                **_scene(1),
                "positive_prompt": "cozy bedroom, gaming setup, warm light, blue bob hair",
                "placements": [
                    {"character_id": "mira", "position": "left", "action": "gaming, laughing"},
                    {"character_id": "ren", "position": "right", "action": "holding controller, cheering"},
                ],
            },
            {
                **_scene(2),
                "positive_prompt": "concert stage, dramatic spotlights",
                "placements": [
                    {"character_id": "mira", "position": "front_left", "action": "singing"},
                    {"character_id": "singer", "position": "back_center", "action": "performing on stage"},
                ],
                "crowd": ["concert crowd", "glow sticks", "colorful stage lights"],
            },
            {
                **_scene(3),
                "positive_prompt": "concert hall, wide shot",
                "cast_absent": True,
                "crowd": [{"position": "center", "action": "concert crowd, glow sticks"}, "glow sticks"],
            },
        ]
        with patch.object(
            service,
            "_chat_completion",
            return_value=json.dumps({"cast": cast, "character_anchor": "legacy heroine tags", "scenes": scenes}),
        ) as completion:
            result = service.plan_storyboard("兩位朋友在家打遊戲，之後去看一位指定表演者的演唱會，再切到不指定表演者的觀眾群", scene_count=3)

        self.assertEqual([entry["id"] for entry in result["cast"]], ["mira", "ren", "singer"])
        self.assertIn("(blue bob hair:1.25)", result["cast"][0]["appearance"])
        gaming, concert, crowd_only = result["scenes"]
        self.assertIn("placements", gaming)
        self.assertNotIn("blue bob hair", gaming["positive_prompt"])
        self.assertEqual(gaming["positive_prompt"], "cozy bedroom, gaming setup, warm light")
        self.assertEqual(concert["placements"][0]["position"], "front_left")
        self.assertEqual(concert["placements"][1]["character_id"], "singer")
        self.assertEqual(concert["crowd"], "concert crowd, glow sticks, colorful stage lights")
        self.assertNotIn("legacy heroine", crowd_only["positive_prompt"])
        self.assertEqual(crowd_only["crowd"], "concert crowd, glow sticks")
        user_prompt = completion.call_args_list[0].args[0][1]["content"]
        self.assertIn("兩位朋友在家打遊戲", user_prompt)
        self.assertIn('"id": "friend-a"', completion.call_args_list[0].args[0][0]["content"])

    def test_storyboard_fills_missing_cast_prompt_weights_and_preserves_existing(self) -> None:
        service = object.__new__(GemmaService)
        cast = [
            {"id": "mira", "name": "Mira", "appearance": "1woman, blue bob hair, freckles", "default_wardrobe": "yellow hoodie"},
            {"id": "ren", "name": "Ren", "appearance": "long silver hair, gray eyes", "default_wardrobe": "red jacket"},
            {"id": "singer", "name": "Singer", "appearance": "(green eyes:1.2), braided hair"},
        ]
        scene = {
            **_scene(1),
            "positive_prompt": "cozy room",
            "placements": [
                {"character_id": "mira", "position": "left", "action": "smiling"},
                {"character_id": "ren", "position": "right", "action": "waving"},
                {"character_id": "singer", "position": "center", "action": "singing"},
            ],
        }
        second_scene = {**scene, "scene_no": 2, "title": "第 2 幕"}
        replies = [
            json.dumps({"cast": cast, "scenes": [scene, second_scene]}),
            json.dumps(
                {
                    "weights": {
                        "mira": [[0, 1.3], [1, 1.2], [8, 1.25]],  # 人數與越界索引應忽略
                        "ren": [[1, 1.3]],
                        "singer": [[1, 1.25]],  # 已有有效權重的角色應保持不動
                    }
                }
            ),
        ]
        with patch.object(service, "_chat_completion", side_effect=replies) as completion:
            result = service.plan_storyboard("三位角色在房間見面", scene_count=2)

        appearances = {entry["id"]: entry["appearance"] for entry in result["cast"]}
        self.assertEqual(appearances["mira"], "1woman, (blue bob hair:1.20), freckles")
        self.assertEqual(appearances["ren"], "long silver hair, (gray eyes:1.30)")
        self.assertEqual(appearances["singer"], "(green eyes:1.2), braided hair")
        self.assertEqual(completion.call_count, 2)
        weight_prompt = completion.call_args_list[1].args[0][1]["content"]
        self.assertIn('"mira"', weight_prompt)
        self.assertIn('"ren"', weight_prompt)
        self.assertNotIn('"singer"', weight_prompt)
        self.assertNotIn('"1woman"', weight_prompt)

    def test_placements_repair_mixed_and_duplicate_slots_without_losing_scene(self) -> None:
        service = object.__new__(GemmaService)
        cast = [
            {"id": "friend-a", "name": "A", "appearance": "red hair"},
            {"id": "friend-b", "name": "B", "appearance": "blue hair"},
        ]
        bad_scene = {
            **_scene(1),
            "positive_prompt": "game room",
            "placements": [
                {"character_id": "friend-a", "position": "left", "action": "playing"},
                {"character_id": "friend-b", "position": "front_right", "action": "watching"},
                {"character_id": "friend-b", "position": "left", "action": "cheering"},
            ],
        }
        with patch.object(
            service,
            "_chat_completion",
            side_effect=[
                json.dumps({"cast": cast, "scenes": [bad_scene]}),
                json.dumps({"scenes": []}),
                json.dumps({"weights": {}}),
            ],
        ):
            result = service.plan_storyboard("兩位朋友一起玩遊戲", scene_count=2)
        # The second scene is still a valid fallback proposal, and bad slots don't erase the first.
        self.assertEqual(len(result["scenes"]), 1)
        self.assertEqual(result["scenes"][0]["placements"], [{"character_id": "friend-a", "position": "left", "action": "playing"}])
        self.assertIn("混用", result["scenes"][0]["placement_diagnostic"])
        self.assertIn("重複站位", result["scenes"][0]["placement_diagnostic"])

    def test_cast_appearance_and_ids_continue_into_later_batches(self) -> None:
        service = object.__new__(GemmaService)
        cast = [
            {"id": "friend-a", "name": "Friend A", "appearance": "adult woman, athletic build, short brown hair", "default_wardrobe": "red cardigan"},
            {"id": "friend-b", "name": "Friend B", "appearance": "long teal hair, striped sweater"},
        ]

        def placed_scene(number: int, character_id: str) -> dict[str, object]:
            return {
                **_scene(number),
                "positive_prompt": f"gaming cafe, scene {number}",
                "placements": [{"character_id": character_id, "position": "center", "action": "playing a game", **({"wardrobe": "swimwear"} if number == 6 else {})}],
            }

        batches = [
            json.dumps({"cast": cast, "character_anchor": "should not leak", "scenes": [placed_scene(i, "friend-a") for i in range(1, 6)]}),
            json.dumps({"scenes": [placed_scene(i, "friend-b") for i in range(6, 8)]}),
            json.dumps({"weights": {}}),
        ]
        with patch.object(service, "_chat_completion", side_effect=batches) as completion:
            result = service.plan_storyboard("兩位朋友在電玩店打遊戲", scene_count=7)

        self.assertEqual(result["cast"], cast)
        continuation = completion.call_args_list[1].args[0][1]["content"]
        self.assertIn('"appearance": "adult woman, athletic build, short brown hair"', continuation)
        self.assertIn('"default_wardrobe": "red cardigan"', continuation)
        self.assertIn("兩位朋友在電玩店打遊戲", continuation)
        self.assertIn('"appearance": "long teal hair, striped sweater"', continuation)
        self.assertEqual(result["scenes"][5]["placements"][0]["character_id"], "friend-b")
        self.assertEqual(result["scenes"][5]["placements"][0]["wardrobe"], "swimwear")
        self.assertNotIn("should not leak", result["scenes"][5]["positive_prompt"])

    def test_vision_returns_exact_required_check_ids_and_marks_missing_uncertain(self) -> None:
        from io import BytesIO

        from PIL import Image

        service = GemmaService()
        service.status = lambda: {"online": True, "vision_enabled": True}
        service._chat_completion = lambda *args, **kwargs: json.dumps(
            {
                "overall_score": 60,
                "passed": False,
                "subscores": {},
                "checklist_results": [],
                "defects": [],
                "summary_zh": "體態無法看清",
                "fix_strategy": "refine_prompt",
                "add_tags": [],
                "remove_tags": [],
                "recommended_denoise": 0.5,
                "required_results": [{"id": "age", "status": "uncertain", "evidence": "畫面不足以確認成年身份"}],
            }
        )
        image = Image.new("RGB", (32, 32), (110, 140, 180))
        stream = BytesIO()
        image.save(stream, format="PNG")

        result = service.critique_image(
            stream.getvalue(),
            user_request="成人朋友一起玩遊戲",
            positive_prompt="game room",
            negative_prompt="",
            checklist=[],
            required_checks=[
                {"id": "age", "description": "角色看起來是明確成年女性"},
                {"id": "wardrobe", "description": "穿著泳裝"},
            ],
        )

        self.assertEqual([item["id"] for item in result["required_results"]], ["age", "wardrobe"])
        self.assertEqual(result["required_results"][0]["status"], "uncertain")
        self.assertEqual(result["required_results"][1]["status"], "uncertain")
        self.assertFalse(result["passed"])
        self.assertLessEqual(result["overall_score"], 78)
        self.assertEqual(result["fix_strategy"], "refine_prompt")
        self.assertIn("未全部核實", result["summary_zh"])

    def test_vision_requires_unique_ids_match_status_and_direct_evidence(self) -> None:
        service = object.__new__(GemmaService)
        service.status = lambda: {"online": True, "vision_enabled": True}
        image = io.BytesIO()
        Image.new("RGB", (8, 8), "blue").save(image, format="PNG")
        required_checks = [{"id": "lamp", "description": "床邊有亮著的床頭燈"}]
        base = {
            "overall_score": 96,
            "passed": True,
            "subscores": {"character": 95, "composition": 95, "anatomy": 95, "aesthetics": 95},
            "checklist_results": [],
            "defects": [],
            "summary_zh": "整體很好",
            "fix_strategy": "accept",
            "add_tags": [],
            "remove_tags": [],
            "required_results": [{"id": "lamp", "status": "match", "evidence": "床邊可見亮起的燈罩與光暈"}],
        }
        responses = [
            base,
            {**base, "required_results": base["required_results"] * 2},
            {**base, "required_results": [{"id": "lamp", "status": "uncertain", "evidence": "只有溫暖氛圍"}]},
            {**base, "required_results": [{"id": "lamp", "status": "mismatch", "evidence": "看不到床頭燈"}]},
            {**base, "required_results": [{"id": "lamp", "status": "match", "evidence": " "}]},
            {**base, "required_results": [*base["required_results"], {"id": "mood", "status": "match", "evidence": "暖色調"}]},
        ]
        service._chat_completion = lambda *args, **kwargs: json.dumps(responses.pop(0))
        results = [
            service.critique_image(
                image.getvalue(), user_request="臥室床邊有亮著的床頭燈", positive_prompt="bedroom",
                negative_prompt="", checklist=[], required_checks=required_checks,
            )
            for _ in range(6)
        ]

        self.assertTrue(results[0]["passed"])
        for result in results[1:]:
            with self.subTest(summary=result["summary_zh"]):
                self.assertFalse(result["passed"])
                self.assertLessEqual(result["overall_score"], 78)
                self.assertEqual(result["fix_strategy"], "refine_prompt")
                self.assertIn("未全部核實", result["summary_zh"])
                self.assertTrue(result["defects"])

    def test_vision_prose_about_intimacy_is_not_evidence_of_the_action(self) -> None:
        service = object.__new__(GemmaService)
        service.status = lambda: {"online": True, "vision_enabled": True}
        image = io.BytesIO()
        Image.new("RGB", (8, 8), "blue").save(image, format="PNG")
        for evidence in (
            "兩人身體緊密接觸，進行親密的性行為，雙方表情皆有反應",
            "兩人全裸，呈現性交動作，可見陰部和生殖器接觸",
            "看不到兩人的生殖器接觸，只看得到腰部",
        ):
            with self.subTest(evidence=evidence):
                service._chat_completion = lambda *args, **kwargs: json.dumps({
                    "overall_score": 96, "passed": True, "summary_zh": "已符合要求",
                    "required_results": [{"id": "intimate_action", "status": "match", "evidence": evidence}],
                })
                result = service.critique_image(
                    image.getvalue(), user_request="成年夫妻的指定互動", positive_prompt="couple",
                    negative_prompt="", checklist=[],
                    required_checks=[{"id": "intimate_action", "description": "核對指定互動"}],
                )
                self.assertFalse(result["passed"])
                self.assertEqual(result["overall_score"], 78)
                self.assertEqual(result["required_results"][0]["status"], "uncertain")

    def test_vision_redraws_a_twisted_full_body_instead_of_patching_details(self) -> None:
        service = object.__new__(GemmaService)
        service.status = lambda: {"online": True, "vision_enabled": True}
        image = io.BytesIO()
        Image.new("RGB", (8, 8), "blue").save(image, format="PNG")
        for status, evidence, should_pass in (
            ("match", "臉和手都很漂亮，整體自然", False),
            ("match", "兩人姿勢自然，骨盆和肢體朝向清晰，無明顯軀幹扭曲或肢體錯接", False),
            ("mismatch", "丈夫的骨盆扭轉，腿從另一個角色的軀幹伸出", False),
            ("match", "角色 A 的上身直立，手臂自然下垂。角色 B 上身微傾，左腿支撐身體。", True),
        ):
            with self.subTest(status=status):
                service._chat_completion = lambda *args, **kwargs: json.dumps({
                    "overall_score": 97, "passed": True, "fix_strategy": "img2img_fix",
                    "required_results": [{"id": "pose_structure", "status": status, "evidence": evidence}],
                })
                result = service.critique_image(
                    image.getvalue(), user_request="雙人人像", positive_prompt="two people",
                    negative_prompt="", checklist=[],
                    required_checks=[{"id": "pose_structure", "description": "核對雙人軀幹和四肢"}],
                )
                self.assertEqual(result["passed"], should_pass)
                self.assertEqual(result["fix_strategy"], "accept" if should_pass else "refine_prompt")

        from webui.llm_service import enforce_critique_guardrails

        structurally_wrong = enforce_critique_guardrails({
            "overall_score": 95, "passed": False, "subscores": {"anatomy": 48},
            "defects": ["丈夫的骨盆扭曲，腿部錯接"], "fix_strategy": "img2img_fix",
        })
        self.assertEqual(structurally_wrong["fix_strategy"], "refine_prompt")

    def test_full_body_pose_requires_traceable_legs_and_rejects_extra_feet(self) -> None:
        from webui.llm_service import visual_brief_checks

        service = object.__new__(GemmaService)
        service.status = lambda: {"vision_enabled": True}
        image = io.BytesIO()
        Image.new("RGB", (16, 16), "blue").save(image, format="PNG")
        tags = "1girl, 1boy, full body, kneeling"
        checks = visual_brief_checks(tags, "雙人全身")
        self.assertEqual([item["id"] for item in checks], ["pose_structure"])
        self.assertEqual(visual_brief_checks("1girl, 1boy, portrait", "雙人特寫"), [])
        self.assertEqual(visual_brief_checks("1girl, full body", "單人全身"), [])
        embrace = visual_brief_checks("1girl, 1boy, hugging, waist up", "兩人相擁")
        self.assertEqual([item["id"] for item in embrace], ["pose_structure"])
        self.assertIn("頭頸", embrace[0]["description"])
        good = {
            "A": {"left": "左髖延伸到前方的膝蓋", "right": "被椅背遮住", "visible_feet": 1},
            "B": {"left": "大腿向左連到膝蓋", "right": "右髖連到右膝", "visible_feet": 2},
            "unassigned": 0,
        }
        repeated_kneeling = {
            "left": "左腿彎曲，膝蓋跪地支撐，方向朝向前方",
            "right": "右腿彎曲，膝蓋跪地支撐，方向朝向前方",
            "visible_feet": 2,
        }
        normal = "角色 A 上身直立，手臂垂下。角色 B 骨盆往左，手臂彎曲。"
        previous = "兩人姿勢自然，骨盆和肢體朝向清晰，無明顯軀幹扭曲或肢體錯接"
        for audit, evidence, expected in (
            (None, previous, "uncertain"),
            (None, normal, "uncertain"),
            (dict(good, unassigned=1), normal, "mismatch"),
            (dict(good, unassigned=False), normal, "uncertain"),
            (dict(good, A=dict(good["A"], visible_feet=3)), normal, "mismatch"),
            (dict(good, A=dict(good["A"], visible_feet=2)), normal, "uncertain"),
            (dict(good, B=dict(good["B"], left="腿的位置無法辨別")), normal, "uncertain"),
            (dict(good, B=dict(good["B"], right=good["A"]["left"])), normal, "uncertain"),
            (dict(good, A=repeated_kneeling, B=repeated_kneeling), normal, "uncertain"),
            (dict(good, A=good["B"]), normal, "uncertain"),
            (good, normal + "但有多出一條腿。", "mismatch"),
            (good, normal + "沒有多餘的腳。", "match"),
        ):
            with self.subTest(audit=audit, evidence=evidence):
                service._chat_completion = lambda *args, **kwargs: json.dumps({
                    "overall_score": 98, "passed": True, "subscores": {"anatomy": 95},
                    "leg_audit": audit, "required_results": [{"id": "pose_structure", "status": "match", "evidence": evidence}],
                })
                result = service.critique_image(
                    image.getvalue(), user_request="雙人全身", positive_prompt=tags,
                    negative_prompt="", checklist=[], required_checks=checks, target_score=60,
                )
                self.assertEqual(result["required_results"][0]["status"], expected)
                self.assertEqual(result["passed"], expected == "match")
                if expected != "match":
                    self.assertLess(result["subscores"]["anatomy"], 65)
                    self.assertEqual(result["fix_strategy"], "refine_prompt")

    def test_full_body_audit_is_part_of_the_critic_json_template(self) -> None:
        from webui.llm_service import visual_brief_checks

        service = object.__new__(GemmaService)
        service.status = lambda: {"vision_enabled": True}
        image = io.BytesIO()
        Image.new("RGB", (1024, 768), "navy").save(image, format="PNG")
        for subject, expected_width in (("1girl, 1boy, full body", 1024), ("1girl, 1boy, hugging, waist up", 640)):
            with self.subTest(subject=subject), patch.object(service, "_chat_completion", return_value="{}") as chat:
                service.critique_image(
                    image.getvalue(), user_request="", positive_prompt=subject, negative_prompt="",
                    checklist=[], required_checks=visual_brief_checks(subject, ""),
                )
                system, user = chat.call_args.args[0]
                example = system["content"].split('"overall_score": 0,')[0]
                self.assertEqual('"leg_audit":' in example, expected_width == 1024)
                jpeg = base64.b64decode(user["content"][1]["image_url"]["url"].split(",", 1)[1])
                with Image.open(io.BytesIO(jpeg)) as decoded:
                    self.assertEqual(decoded.width, expected_width)

    def test_conflicting_extra_limb_observations_override_high_scores(self) -> None:
        from webui.llm_service import enforce_critique_guardrails

        for finding in ("多出一隻腳", "有第三條腿", "腿部錯接", "extra legs", "雙腳融合", "無明顯缺陷，但多了一條腿",
                        "右肩多出一顆頭", "兩顆頭共用一個身體", "extra head"):
            for field in ({"defects": [finding]}, {"summary_zh": finding}, {"checklist_results": [{"ok": True, "note": finding}]}):
                with self.subTest(field=field):
                    result = enforce_critique_guardrails({
                        **field, "overall_score": 99, "passed": True, "subscores": {"anatomy": 95},
                    }, target_score=60)
                    self.assertFalse(result["passed"])
                    self.assertLess(result["subscores"]["anatomy"], 65)
                    self.assertEqual(result["fix_strategy"], "refine_prompt")

    def test_personality_and_beats_continue_across_batches(self) -> None:
        service = object.__new__(GemmaService)
        batches = [
            json.dumps({"character_anchor": "fox spirit, silver fur", "scenes": [_scene(i) for i in range(1, 6)]}),
            json.dumps({"scenes": [_scene(i) for i in range(6, 8)]}),
        ]
        with patch.object(service, "_chat_completion", side_effect=batches) as completion:
            result = service.plan_storyboard(
                "狐狸精尋找失落的鐘",
                scene_count=7,
                character_personality="渴望被接納，受壓時會先保護同伴",
            )
        self.assertEqual(len(result["scenes"]), 7)
        self.assertEqual(result["scenes"][0]["character_beat"], "第1幕：遲疑／選擇／留下線索")
        self.assertTrue(result["scenes"][0]["positive_prompt"].startswith("fox spirit, silver fur"))
        self.assertIn("渴望被接納", completion.call_args_list[0].args[0][1]["content"])
        continuation = completion.call_args_list[1].args[0][1]["content"]
        self.assertEqual(continuation.count("渴望被接納"), 1)
        self.assertIn("反應／選擇／影響：第5幕", continuation)
        self.assertEqual(result["diagnostic"], "")

    def test_incomplete_continuation_preserves_partial_scenes(self) -> None:
        service = object.__new__(GemmaService)
        batches = [
            json.dumps({"character_anchor": "owl", "scenes": [_scene(i) for i in range(1, 6)]}),
            '{"scenes": [',
        ]
        with patch.object(service, "_chat_completion", side_effect=batches):
            result = service.plan_storyboard("貓頭鷹找家", scene_count=7)
        self.assertEqual(len(result["scenes"]), 5)
        self.assertIn("5/7", result["diagnostic"])
        self.assertIn("截斷", result["diagnostic"])

    def test_council_capped_at_five_and_preserves_valid_replies(self) -> None:
        roles = (*COUNCIL_CORE_ROLES, "道具連戲", "互動設計", "鏡頭考據")
        entries = [{"role": role, "comment": f"意見{i}"} for i, role in enumerate(roles)]
        entries[0]["responds_to"] = "沒有出席的專家"
        entries[1]["responds_to"] = roles[0]
        entries.insert(2, dict(entries[1]))
        result = _council_fields({"council": entries, "council_decision": "保留前幕道具"}, enabled=True)
        self.assertEqual([entry["role"] for entry in result["council"]], list(roles[:5]))
        self.assertNotIn("responds_to", result["council"][0])
        self.assertEqual(result["council"][1]["responds_to"], roles[0])
        self.assertEqual(result["council_diagnostic"], "")

    def test_council_missing_core_role_is_reported(self) -> None:
        result = _council_fields(
            {"council": [{"role": role, "comment": "意見"} for role in (*COUNCIL_CORE_ROLES[:2], "道具顧問")]},
            enabled=True,
        )
        self.assertEqual(len(result["council"]), 3)
        self.assertIn(COUNCIL_CORE_ROLES[2], result["council_diagnostic"])
        self.assertIn("未給採用結論", result["council_diagnostic"])
