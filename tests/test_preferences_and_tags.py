"""Unit tests for global PreferencesStore and Danbooru tag lookup."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from webui.preferences import DEFAULT_USER_AVOID_TAGS, PreferencesStore, merge_tag_lists
from webui import tag_search
from webui.tag_search import extract_search_keywords, lookup_trending_hints, search_danbooru_tags


class TestPreferencesAndTags(unittest.TestCase):
    def test_merge_tag_lists_dedupes_preserving_order(self) -> None:
        out = merge_tag_lists("1girl, sailor collar", "SAILOR COLLAR, pleated skirt", "")
        self.assertEqual(out, "1girl, sailor collar, pleated skirt")

    def test_preferences_store_defaults_and_update(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = PreferencesStore(Path(tmp) / "prefs.json")
            defaults = store.get()
            self.assertIn("large breasts", defaults["global_negative"])
            self.assertIn("thick thighs", defaults["global_negative"])
            self.assertTrue(defaults["enable_web_tag_lookup"])

            updated = store.update(
                global_negative="large breasts, thick thighs, LARGE BREASTS",
                global_positive_prefix="fair skin, clear skin",
                enable_web_tag_lookup=False,
            )
            self.assertEqual(updated["global_negative"], "large breasts, thick thighs")
            self.assertEqual(updated["global_positive_prefix"], "fair skin, clear skin")
            self.assertFalse(updated["enable_web_tag_lookup"])
            self.assertEqual(store.get(), updated)
            self.assertIn("large breasts", DEFAULT_USER_AVOID_TAGS)

    def test_extract_keywords_and_offline_fallback(self) -> None:
        self.assertEqual(extract_search_keywords("幫我畫穿水手服的貓耳少女"), ["sailor", "cat_ears"])

        tag_search._tag_cache.clear()
        with patch("webui.tag_search.requests.get", side_effect=OSError("offline")):
            self.assertEqual(search_danbooru_tags("offline_test_query"), [])
            self.assertEqual(lookup_trending_hints("水手服少女"), [])

    @patch("webui.tag_search.requests.get")
    def test_search_danbooru_tags_parses_results(self, mock_get: MagicMock) -> None:
        resp = MagicMock()
        resp.ok = True
        resp.json.return_value = [
            {"name": "sailor_collar", "post_count": 433883, "category": 0},
            {"name": "serafuku", "post_count": 210000, "category": 0},
        ]
        mock_get.return_value = resp

        tags = search_danbooru_tags("sailor_mock_case", limit=5)
        self.assertEqual(len(tags), 2)
        self.assertEqual(tags[0]["name"], "sailor collar")
        self.assertEqual(tags[0]["post_count"], 433883)


if __name__ == "__main__":
    unittest.main()
