"""Focused regression coverage for character personality in pre-draw clarification."""

import json
import unittest
from unittest.mock import patch

from webui.llm_service import GemmaService


class TestCharacterClarification(unittest.TestCase):
    def test_important_personality_is_asked_even_if_gemma_skips_it(self) -> None:
        service = object.__new__(GemmaService)
        ready = json.dumps({"ready": True, "intent": "draw", "questions": []})
        with patch.object(service, "_chat_completion", return_value=ready):
            couple = "畫成年夫妻久別重逢，在夜間擁抱，強調兩人表情。"
            result = service.clarify_before_draw(couple, mode="single")
            self.assertFalse(result["ready"])
            self.assertEqual(result["questions"][0]["id"], "personality")
            for request, extra in (
                ("畫只有一張沙發的空房間", {}),
                (couple, {"character_personality": "兩人都很外向"}),
                (couple, {"clarify_round": 1, "clarify_answers": [{"question": "性格？", "answer": "內向"}]}),
                (couple + "兩位都很害羞。", {}),
            ):
                with self.subTest(request=request, extra=extra):
                    self.assertTrue(service.clarify_before_draw(request, mode="single", **extra)["ready"])

    def test_clarification_uses_saved_personality_and_answers_before_asking_again(self) -> None:
        service = object.__new__(GemmaService)
        response = {
            "ready": True,
            "intent": "draw",
            "reply": "性格與畫面方向都清楚了，準備開畫！",
            "questions": [],
        }
        with patch.object(service, "_chat_completion", return_value=json.dumps(response)) as completion:
            result = service.clarify_before_draw(
                "畫女孩在雨中等朋友",
                mode="single",
                character_personality="外冷內熱，擔心朋友時會嘴硬地遞傘",
                clarify_answers=[{"question": "角色性格？", "answer": "外冷內熱，擔心朋友時會嘴硬地遞傘"}],
            )

        self.assertTrue(result["ready"])
        prompt = completion.call_args.args[0]
        system_prompt = prompt[0]["content"]
        user_prompt = prompt[-1]["content"]
        self.assertIn("表情或動作", system_prompt)
        self.assertIn("無人物需求", system_prompt)
        self.assertIn("尚未由使用者、既有角色設定或先前答案交代", system_prompt)
        self.assertIn("外冷內熱，擔心朋友時會嘴硬地遞傘", user_prompt)
        self.assertIn("勿重複詢問相同問題", user_prompt)

    def test_clarification_can_return_personality_choice_that_flows_as_answer(self) -> None:
        service = object.__new__(GemmaService)
        response = {
            "ready": False,
            "intent": "draw",
            "reply": "想先定下她面對朋友時的個性～",
            "questions": [{
                "id": "personality",
                "question": "她等朋友時會怎麼表現？",
                "multi_select": False,
                "options": ["（推薦）嘴硬遞傘，表情擔心", "焦急地四處張望", "平靜微笑著等候"],
            }],
        }
        with patch.object(service, "_chat_completion", return_value=json.dumps(response)) as completion:
            result = service.clarify_before_draw("畫女孩在雨中等朋友", mode="single")

        self.assertFalse(result["ready"])
        self.assertEqual(result["questions"][0]["id"], "personality")
        prompt = completion.call_args.args[0][0]["content"]
        self.assertIn("性格尚未由使用者", prompt)


if __name__ == "__main__":
    unittest.main()
