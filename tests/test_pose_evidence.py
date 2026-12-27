"""Regression tests for the optional, positive-only upright pose evidence."""
import io
import json
import unittest
from unittest.mock import patch

from PIL import Image

from webui.llm_service import GemmaService, visual_brief_checks
from webui.pose_evidence import detect_upright_pair, upright_chains


def person(x):
    return [[x + offset, y, 0.8] for y in (370, 500, 700) for offset in (0, 60)]


class TestPoseEvidence(unittest.TestCase):
    def test_requires_separate_confident_legs_in_frame(self):
        a, b = person(180), person(650)
        self.assertEqual(upright_chains([b, a], 1024, 768), [a, b])
        for people in ([], [a], [a, b, a], [a, a], [a, person(255)], [a, person(980)], [a, b[:5]]):
            with self.subTest(people=people):
                self.assertIsNone(upright_chains(people, 1024, 768))
        for joint in ([650, 700, 0.1], [650, 700, float("nan")], [650, 400, 0.9], [710, 700, 0.9]):
            with self.subTest(joint=joint):
                p = person(650)
                p[4] = joint
                self.assertIsNone(upright_chains([a, p], 1024, 768))

    def test_missing_weights_skip_the_optional_detector(self):
        with patch("webui.pose_evidence.Path.is_file", return_value=False):
            self.assertIsNone(detect_upright_pair(b""))

    def test_joint_evidence_only_fills_in_missing_connections(self):
        service = object.__new__(GemmaService)
        service.status = lambda: {"vision_enabled": True}
        img = io.BytesIO()
        Image.new("RGB", (1024, 768), "navy").save(img, format="PNG")
        both = {"left": "左腿向前微彎，腳掌著地", "right": "右腿向後微彎，腳掌著地", "visible_feet": 2}
        audit = {"A": both, "B": both, "unassigned": 0}
        hips = {"left": "左腿向前微彎，承重，可見至髖部", "right": "右腿向後微彎，支撐，可見至髖部", "visible_feet": 2}
        pose = "角色A軀幹正面朝前，左腿承重。角色B軀幹正面朝前，右腿承重。"
        joints = [person(180), person(650)]
        for status, action, observations, detected, expected, called in (
            ("match", "standing", audit, joints, True, True),
            ("match", "standing", dict(audit, A=hips, B=hips), joints, True, True),
            ("match", "standing", audit, None, False, True),
            ("match", "kneeling", audit, joints, False, False),
            ("mismatch", "standing", audit, joints, False, False),
            ("uncertain", "standing", audit, joints, False, False),
            ("match", "standing", None, joints, False, False),
            ("match", "standing", dict(audit, unassigned=1), joints, False, False),
            ("match", "standing", dict(audit, A=dict(both, visible_feet=3)), joints, False, False),
            ("match", "standing", dict(audit, B=dict(both, left="左腳被桌子遮住")), joints, False, False),
            ("match", "standing", dict(audit, B=dict(both, right="多出一隻腳")), joints, False, False),
        ):
            with self.subTest(status=status, action=action, observations=observations, expected=expected):
                reply = json.dumps({
                    "required_results": [{"id": "pose_structure", "status": status, "evidence": pose}],
                    "leg_audit": observations, "overall_score": 97, "passed": True, "subscores": {"anatomy": 95},
                })
                pos = "1girl, 1boy, full body, " + action
                with patch.object(service, "_chat_completion", return_value=reply), patch(
                    "webui.llm_service.detect_upright_pair", return_value=detected
                ) as detector:
                    result = service.critique_image(
                        img.getvalue(), user_request="", positive_prompt=pos, negative_prompt="",
                        checklist=[], required_checks=visual_brief_checks(pos, ""),
                    )
                self.assertEqual(result["passed"], expected)
                self.assertEqual(detector.called, called)
                self.assertEqual("upright_joints" in result, expected)
