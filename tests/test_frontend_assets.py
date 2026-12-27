"""Verify frontend static assets exist, are valid UTF-8, and wire expected IDs."""

from __future__ import annotations

from pathlib import Path
import json
import re
import shutil
import subprocess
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

    def test_unpassed_or_unverified_versions_are_not_presented_as_best(self) -> None:
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        js = (STATIC_DIR / "js" / "app.js").read_text(encoding="utf-8")

        self.assertIn('function isVersionBest(version)', js)
        self.assertIn('return Boolean(version?.is_best) && !isReviewFailed(version);', js)
        self.assertIn('btn.classList.toggle("best", markedBest);', js)
        self.assertIn('if (markedBest && !crown)', js)
        self.assertIn('isVersionBest(compareLeftVer)', js)
        self.assertIn('isVersionBest(ver)', js)
        self.assertIn('content.replace(/刷新', js)
        self.assertIn('sub-anatomy-label', html)
        self.assertIn('unverified ? "未核實" : String(val)', js)
        self.assertIn('出圖已停止 · ${reviewStatus}', js)
        self.assertIn('/static/js/app.js?v=20261213-review-state', html)

    def test_best_version_display_rules_with_node(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("Node.js is not installed")

        js = (STATIC_DIR / "js" / "app.js").read_text(encoding="utf-8")
        helpers = re.search(
            r"function hasUnverifiedStructure\(critique\) \{.*?(?=\nfunction renderScoreSparkline)",
            js,
            re.S,
        )
        self.assertIsNotNone(helpers, "review display helpers must remain a contiguous, testable block")
        cases = [
            {"is_best": True, "passed": False, "critique": {"passed": False}},
            {"is_best": True, "passed": True, "critique": {"passed": True}},
            {"is_best": True, "passed": True, "critique": {"passed": True, "anatomy_status": "mismatch"}},
            {
                "is_best": True,
                "passed": False,
                "critique": {
                    "passed": False,
                    "required_results": [{"id": "pose_structure", "status": "uncertain"}],
                },
            },
        ]
        script = f"""
{helpers.group(0)}
const cases = {json.dumps(cases)};
process.stdout.write(JSON.stringify(cases.map((version) => [
  isVersionBest(version), getReviewStatusLabel(version),
])));
"""
        result = subprocess.run(
            [node, "-e", script], capture_output=True, text=True, encoding="utf-8", timeout=15, check=True
        )
        self.assertEqual(
            json.loads(result.stdout),
            [[False, "待修"], [True, None], [False, "待修"], [False, "待修 · 結構未核實"]],
        )

    def test_prompt_tag_search_output_contract_with_node(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("Node.js is not installed")

        module_url = (STATIC_DIR / "js" / "prompt-tags.js").as_uri()
        script = f"""
import {{ findPromptTags }} from {json.dumps(module_url)};
let input = '';
for await (const chunk of process.stdin) input += chunk;
const cases = JSON.parse(input);
const output = cases.map(([query, limit]) => findPromptTags(query, limit));
process.stdout.write(JSON.stringify(output));
"""
        queries = [
            ("金髮", 10), ("　金髮　", 10), ("金色頭髮", 10),
            ("blue hair", 10), ("BLUE HAIR", 10), ("銀髮", 10),
            ("gold", 10), ("ＧＯＬＤ", 10),
            ("", 10), ("　　", 10), ("x" * 81, 10),
            ("金", 2), ("金", 8), ("hair", 3), ("hair", 9),
            ("夜", 4), ("藍", 6), ("dress", 5),
            ("鬍", 10), ("一位男性", 5), ("成年女性", 5),
        ]
        result = subprocess.run(
            [node, "--input-type=module", "-e", script],
            input=json.dumps(queries, ensure_ascii=False),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            cwd=BASE_DIR,
            check=True,
        )
        outputs = json.loads(result.stdout)

        self.assertEqual(len(outputs), len(queries))
        for (query, limit), items in zip(queries, outputs):
            self.assertIsInstance(items, list, f"query={query!r}")
            self.assertLessEqual(len(items), limit, f"query={query!r}, limit={limit}")
            for item in items:
                self.assertIsInstance(item, dict)
                self.assertIsInstance(item.get("label"), str)
                self.assertIsInstance(item.get("value"), str)
                self.assertIsInstance(item.get("post_count"), int)
            self.assertEqual(
                [item["post_count"] for item in items],
                sorted((item["post_count"] for item in items), reverse=True),
                f"frequency order for query={query!r}",
            )

        by_query = {query: items for (query, _), items in zip(queries, outputs)}
        self.assertEqual(by_query["金髮"], by_query["　金髮　"])
        self.assertEqual(by_query["blue hair"], by_query["BLUE HAIR"])
        self.assertEqual(by_query["一位男性"][0]["value"], "1boy")
        self.assertEqual(by_query["成年女性"][0]["value"], "mature female")
        self.assertTrue({"beard", "stubble", "beard stubble"}.issubset({item["value"] for item in by_query["鬍"]}))
        self.assertEqual(by_query[""], [])
        self.assertEqual(by_query["　　"], [])
        self.assertEqual(by_query["x" * 81], [])
        for query, short_limit, long_limit in (("金", 2, 8), ("hair", 3, 9)):
            short = next(items for (q, limit), items in zip(queries, outputs) if q == query and limit == short_limit)
            long = next(items for (q, limit), items in zip(queries, outputs) if q == query and limit == long_limit)
            self.assertGreaterEqual(len(long), short_limit)
            self.assertEqual(short, long[:short_limit], f"query={query!r}")


if __name__ == "__main__":
    unittest.main()
