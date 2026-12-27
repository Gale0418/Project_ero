"""Check draft transitions and image reuse against their input dependencies."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest

from webui.session_store import SessionStore


class StoryboardLifecycleProperties(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = SessionStore(Path(tmp.name))
        self.sid = self.store.create_session("Storyboard lifecycle QA")["session_id"]

    def _seed(self, *, status: str = "pending", revision: int = 1) -> dict:
        cast = [
            {"id": "alex", "name": "Alex", "appearance": "black hair"},
            {"id": "bea", "name": "Bea", "appearance": "auburn hair", "default_wardrobe": "red coat"},
        ]
        specs = [
            [{"character_id": "alex", "position": "left", "action": "reading"}],
            [{"character_id": "bea", "position": "left", "action": "writing"}],
            [{"character_id": "bea", "position": "right", "action": "walking", "wardrobe": "blue sweater"}],
            [],
        ]
        draft = {
            "draft_id": "board_test",
            "status": status,
            "revision": revision,
            "cast": cast,
            "scenes": [
                {
                    "scene_no": number,
                    "positive_prompt": "afternoon light",
                    "placements": placements,
                    "rendered_version_id": f"ver_{number}",
                    **({"cast_absent": True} if not placements else {}),
                }
                for number, placements in enumerate(specs, 1)
            ],
        }
        self.store.save_storyboard(self.sid, draft, {"engine_id": "sd_webui", "auto_review": True})
        return draft

    def _snapshot(self) -> bytes:
        return (self.store.session_dir(self.sid) / "session.json").read_bytes()

    def test_reused_frames_depend_on_effective_cast_and_scene_edits(self) -> None:
        changed_actors = {
            "none": set(),
            "appearance": {2, 3},
            "name": {2, 3},
            "wardrobe": {2},
            "reorder": set(),
            "unused": set(),
        }
        for cast_edit, scene_edit, switch_engine, auto_review in product(
            changed_actors, (None, 1, 2, 3, 4), (False, True), (False, True),
        ):
            with self.subTest(cast_edit=cast_edit, scene=scene_edit, switch_engine=switch_engine, auto_review=auto_review):
                draft = self._seed()
                alex, bea = draft["cast"]
                casts = {
                    "none": [alex, bea],
                    "appearance": [alex, {**bea, "appearance": "short silver hair"}],
                    "name": [alex, {**bea, "name": "Beatrice"}],
                    "wardrobe": [alex, {**bea, "default_wardrobe": "green coat"}],
                    "reorder": [bea, alex],
                    "unused": [alex, bea, {"id": "cleo", "name": "Cleo", "appearance": "braided hair"}],
                }
                edits = {
                    "revision": 1,
                    "engine_id": "comfyui" if switch_engine else "sd_webui",
                    "auto_review": auto_review,
                    "cast": casts[cast_edit],
                    "scenes": [
                        {
                            "scene_no": n,
                            **({"positive_prompt": "rainy evening"} if n == scene_edit else {}),
                        }
                        for n in range(1, 5)
                    ],
                }
                updated, request = self.store.edit_storyboard(self.sid, draft["draft_id"], edits, approve=True)
                expected_redraw = set(range(1, 5)) if switch_engine else changed_actors[cast_edit] | (
                    {scene_edit} if scene_edit is not None else set()
                )
                kept = {
                    scene["scene_no"]: scene["rendered_version_id"]
                    for scene in updated["scenes"] if "rendered_version_id" in scene
                }
                self.assertEqual(kept, {n: f"ver_{n}" for n in range(1, 5) if n not in expected_redraw})
                self.assertEqual((updated["status"], updated["revision"]), ("rendering", 2))
                self.assertEqual(request["auto_review"], auto_review)

    def test_revision_is_a_compare_and_swap_over_all_draft_statuses(self) -> None:
        for status, revision_delta, approve, recover in product(
            ("pending", "rendering", "completed"), (-1, 0, 1), (False, True), (False, True),
        ):
            with self.subTest(status=status, revision_delta=revision_delta, approve=approve, recover=recover):
                draft = self._seed(status=status, revision=23)
                before = self._snapshot()
                accepted = revision_delta == 0 and (status == "pending" or status == "rendering" and recover)
                if accepted:
                    saved, _ = self.store.edit_storyboard(
                        self.sid, draft["draft_id"], {"revision": 23},
                        approve=approve, recover_interrupted=recover,
                    )
                    self.assertEqual(saved["revision"], 24)
                    self.assertEqual(saved["status"], "rendering" if approve else "pending")
                else:
                    with self.assertRaises(RuntimeError):
                        self.store.edit_storyboard(
                            self.sid, draft["draft_id"], {"revision": 23 + revision_delta},
                            approve=approve, recover_interrupted=recover,
                        )
                    self.assertEqual(self._snapshot(), before)

    def test_render_callbacks_can_only_mutate_the_current_rendering_draft(self) -> None:
        for status, current, next_status in product(
            ("pending", "rendering", "completed"), (False, True), (None, "pending", "completed"),
        ):
            with self.subTest(status=status, current=current, next_status=next_status):
                draft = self._seed(status=status, revision=38)
                before = self._snapshot()
                result = self.store.update_storyboard_render(
                    self.sid, draft["draft_id"] if current else "board_stale",
                    scene_no=2, version_id="ver_new", status=next_status,
                )
                if status != "rendering" or not current:
                    self.assertIsNone(result)
                    self.assertEqual(self._snapshot(), before)
                else:
                    self.assertEqual(result["status"], next_status or "rendering")
                    self.assertEqual(result["revision"], 38 + (next_status is not None))
                    self.assertEqual(result["scenes"][1]["rendered_version_id"], "ver_new")
                    self.assertEqual(result["scenes"][0]["rendered_version_id"], "ver_1")

    def test_invalid_later_scene_does_not_commit_an_earlier_edit(self) -> None:
        for invalid_scene in (2, 3, 4):
            with self.subTest(invalid_scene=invalid_scene):
                draft = self._seed()
                before = self._snapshot()
                edits = [
                    {
                        "scene_no": n,
                        "positive_prompt": "" if n == invalid_scene else "new lighting",
                    }
                    for n in range(1, 5)
                ]
                with self.assertRaises(ValueError):
                    self.store.edit_storyboard(self.sid, draft["draft_id"], {"revision": 1, "scenes": edits})
                self.assertEqual(self._snapshot(), before)

    def test_simultaneous_approvals_can_only_commit_one_revision(self) -> None:
        for count in (2, 3, 4, 8):
            with self.subTest(approvers=count):
                draft = self._seed(revision=count)
                start = threading.Barrier(count)

                def approve() -> bool:
                    start.wait(timeout=5)
                    try:
                        self.store.edit_storyboard(
                            self.sid, draft["draft_id"], {"revision": count},
                            approve=True, recover_interrupted=True,
                        )
                    except RuntimeError:
                        return False
                    return True

                with ThreadPoolExecutor(max_workers=count) as pool:
                    self.assertEqual(sum(pool.map(lambda _: approve(), range(count))), 1)
                saved = self.store.get_session(self.sid)["storyboard_draft"]
                self.assertEqual((saved["status"], saved["revision"]), ("rendering", count + 1))


if __name__ == "__main__":
    unittest.main()
