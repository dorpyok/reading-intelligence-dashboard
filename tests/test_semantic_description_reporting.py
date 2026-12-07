from __future__ import annotations

import contextlib
import importlib.util
import io
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


metadata_normalization = load_module(
    "metadata_normalization_under_test",
    PROJECT_ROOT / "src" / "analytics" / "metadata_normalization.py",
)
inspect_book = load_module(
    "inspect_book_under_test",
    PROJECT_ROOT / "scripts" / "inspect_book.py",
)


class SemanticDescriptionReportingTests(unittest.TestCase):
    def test_description_is_preserved_as_a_separate_field(self):
        row = pd.Series(
            {
                "canonical_book_id": "book_test",
                "title": "A Test Novel",
                "author": "A. Writer",
                "description": "A heroine finds a hidden door.",
                "subjects": ["fantasy", "romance"],
                "people": [],
                "places": [],
                "times": [],
            }
        )

        record = metadata_normalization.build_semantic_metadata_record(row)

        self.assertEqual(record["description"], "A heroine finds a hidden door.")
        self.assertIn(
            "Description: A heroine finds a hidden door.",
            record["semantic_text"],
        )

    def test_legacy_semantic_text_fallback_extracts_only_description(self):
        semantic_text = (
            "Title: A Test Novel\n"
            "Author: A. Writer\n"
            "Description: A heroine finds a hidden door.\n"
            "Subjects: fantasy, romance"
        )

        result = inspect_book.extract_description_from_semantic_text(
            semantic_text
        )

        self.assertEqual(result, "A heroine finds a hidden door.")
        self.assertNotIn("Title:", result)
        self.assertNotIn("Subjects:", result)

    def test_instagram_report_displays_description_excerpt(self):
        intelligence = {
            "found": True,
            "book": {"title": "A Test Novel", "author": "A. Writer"},
            "semantic_profile": {
                "subjects": ["fantasy", "romance"],
                "description_excerpt": "A heroine finds a hidden door.",
            },
            "semantic_neighbors": [],
            "leiden_community": None,
        }

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            inspect_book.print_instagram_report(intelligence)

        report = output.getvalue()
        self.assertIn("DESCRIPTION EXCERPT", report)
        self.assertIn("A heroine finds a hidden door.", report)
        self.assertIn("fantasy", report)


if __name__ == "__main__":
    unittest.main()
