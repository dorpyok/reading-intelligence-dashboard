"""Tests for the first-pass book theme profile logic."""
import unittest
import pandas as pd

from src.analytics.book_theme_profiles import (
    detect_direct_themes,
    build_theme_profiles,
    build_theme_discovery_candidates,
)


class BookThemeProfileTests(unittest.TestCase):
    def test_divination_theme_uses_description_evidence(self):
        book = {
            "canonical_book_id": "book_diviner",
            "title": "The Knight and the Moth",
            "author": "Rachel Gillig",
            "description": "A Diviner receives visions from unearthly figures known as Omens and predicts terrible things.",
            "cleaned_subjects": "Fantasy",
        }
        themes = detect_direct_themes(book)
        by_name = {theme["theme"]: theme for theme in themes}
        self.assertIn("Prophecy and divination", by_name)
        self.assertIn("description", by_name["Prophecy and divination"]["evidence_source"])

    def test_fairy_tale_theme_uses_impossible_tasks_evidence(self):
        book = {
            "canonical_book_id": "book_nettle",
            "title": "Nettle & Bone",
            "author": "T. Kingfisher",
            "description": "A gravewitch offers tools to kill a prince if Marra can complete three impossible tasks.",
            "cleaned_subjects": "Fantasy | Horror | Magic",
        }
        themes = detect_direct_themes(book)
        self.assertIn("Fairy-tale fantasy", {theme["theme"] for theme in themes})

    def test_neighbor_themes_are_discovery_candidates_not_profiles(self):
        books = pd.DataFrame([
            {
                "canonical_book_id": "a",
                "title": "A",
                "author": "Author A",
                "description": "A Diviner receives visions and omens.",
                "cleaned_subjects": "Fantasy",
            },
            {
                "canonical_book_id": "b",
                "title": "B",
                "author": "Author B",
                "description": "A completely unrelated kitchen story.",
                "cleaned_subjects": "Cooking",
            },
        ])

        edges = pd.DataFrame([
            {
                "query_book_id": "b",
                "neighbor_book_id": "a",
                "similarity": 0.60,
            },
        ])

        profiles = build_theme_profiles(books, edges)
        discoveries = build_theme_discovery_candidates(books, edges)

        b_profiles = profiles[
            (profiles["canonical_book_id"] == "b")
            & (profiles["theme"] == "Prophecy and divination")
        ]

        b_discoveries = discoveries[
            (discoveries["canonical_book_id"] == "b")
            & (discoveries["theme"] == "Prophecy and divination")
        ]

        self.assertTrue(b_profiles.empty)
        self.assertFalse(b_discoveries.empty)
        self.assertIn(
            "indirect evidence",
            b_discoveries.iloc[0]["evidence_source"],
        )

    def test_ordinary_mention_of_omen_is_not_divination(self):
        book = {
            "canonical_book_id": "book_baking",
            "title": "Celebrate: Joyful Baking All Year Round",
            "author": "Paul Hollywood",
            "description": (
                "Celebrate the special occasions in life with baking. "
                "The first warm days are an omen of spring baking. "
                "Create memorable cakes, pastries, and desserts."
            ),
            "cleaned_subjects": "",
        }

        themes = detect_direct_themes(book)

        self.assertNotIn(
            "Prophecy and divination",
            {theme["theme"] for theme in themes},
        )

    def test_business_vision_is_not_divination(self):
        book = {
            "canonical_book_id": "book_business",
            "title": "The Ride of a Lifetime",
            "author": "Robert Iger",
            "description": (
                "A business leader shares the vision and values "
                "used to reinvent a global company."
            ),
            "cleaned_subjects": "",
        }

        themes = detect_direct_themes(book)

        self.assertNotIn(
            "Prophecy and divination",
            {theme["theme"] for theme in themes},
        )

    def test_unrelated_prophecy_subject_is_not_sufficient_evidence(self):
        book = {
            "canonical_book_id": "book_pride",
            "title": "Pride and Prejudice",
            "author": "Jane Austen",
            "description": (
                "A comedy of manners about courtship, "
                "love, marriage, and social class."
            ),
            "cleaned_subjects": (
                "Fiction, Romance, Historical, Regency | "
                "Courtship | Family relations | Prophecies"
            ),
        }

        themes = detect_direct_themes(book)

        self.assertNotIn(
            "Prophecy and divination",
            {theme["theme"] for theme in themes},
        )
    def test_direct_and_discovery_evidence_quality_are_distinguished(self):
        books = pd.DataFrame([
            {
                "canonical_book_id": "a",
                "title": "A",
                "author": "Author A",
                "description": "A Diviner receives visions and predicts the future.",
                "cleaned_subjects": "Fantasy",
            },
            {
                "canonical_book_id": "b",
                "title": "B",
                "author": "Author B",
                "description": "A completely unrelated kitchen story.",
                "cleaned_subjects": "Cooking",
            },
        ])

        edges = pd.DataFrame([
            {
                "query_book_id": "b",
                "neighbor_book_id": "a",
                "similarity": 0.60,
            },
        ])

        profiles = build_theme_profiles(books, edges)
        discoveries = build_theme_discovery_candidates(books, edges)

        direct = profiles[
            (profiles["canonical_book_id"] == "a")
            & (profiles["theme"] == "Prophecy and divination")
        ].iloc[0]

        indirect = discoveries[
            (discoveries["canonical_book_id"] == "b")
            & (discoveries["theme"] == "Prophecy and divination")
        ].iloc[0]

        self.assertEqual(direct["evidence_type"], "direct")
        self.assertEqual(direct["evidence_quality"], "description supported")
        self.assertEqual(indirect["evidence_type"], "indirect")
        self.assertEqual(
            indirect["evidence_quality"],
            "similarity-based, unverified",
        )

if __name__ == "__main__":
    unittest.main()
