"""Verify frontend static assets exist, are valid UTF-8, and wire expected IDs."""

from __future__ import annotations

from pathlib import Path
import re
import unittest

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "webui" / "static"


class TestFrontendAssets(unittest.TestCase):
    def test_assets_and_wired_ids(self) -> None:
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        css = (STATIC_DIR / "css" / "style.css").read_text(encoding="utf-8")
        js = (STATIC_DIR / "js" / "app.js").read_text(encoding="utf-8")

        self.assertGreater(len(css), 1000)
        self.assertNotIn("H3 Director Console", html)
        # Ensure we do not render untrusted text via innerHTML
        self.assertNotIn(".innerHTML", js)

        html_ids = set(re.findall(r'id="([^"]+)"', html))
        js_ids = set(re.findall(r'el\("([^"]+)"\)', js))
        missing = js_ids - html_ids
        self.assertEqual(missing, set(), f"Missing DOM IDs referenced in app.js: {missing}")


if __name__ == "__main__":
    unittest.main()
