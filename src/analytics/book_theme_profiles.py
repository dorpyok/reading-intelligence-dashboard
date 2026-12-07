"""Transparent, lightweight candidate theme profiling for books.

This is a first-pass rule-based layer, not a trained classifier or a validated
subgenre taxonomy. It uses descriptions and curated subjects for direct evidence,
then cautiously adds themes supported by high-similarity direct neighbors.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_DIR = PROJECT_ROOT / "data" / "processed" / "canonical"
SEMANTIC_BOOKS_PATH = CANONICAL_DIR / "semantic_books.csv"
SEMANTIC_NEIGHBORHOODS_PATH = CANONICAL_DIR / "semantic_neighborhoods.csv"
OUTPUT_PATH = CANONICAL_DIR / "book_theme_profiles.csv"
DISCOVERY_OUTPUT_PATH = CANONICAL_DIR / "book_theme_discovery_candidates.csv"

# Each theme is deliberately interpretable. Patterns are evidence signals, not
# exhaustive definitions; labels remain candidates until manually validated.
THEME_RULES = [
    {
        "theme": "Fairy-tale fantasy",
        "description": "Folklore-like stories, curses, impossible tasks, and fairy-tale structures.",
        "subjects": [r"fairy.?tale", r"folklore", r"folk tale", r"fairy tales"],
        "text": [r"fairy.?tale", r"folktale", r"folk tale", r"once upon a time", r"three impossible tasks", r"impossible tasks", r"fairy.?tale retelling", r"retelling of .*fairy"],
    },
    {
        "theme": "Prophecy and divination",
        "description": "Visions, omens, seers, prophecies, and foretelling the future.",
        "subjects": [r"divination", r"prophec", r"oracles?", r"seers?"],
        "text": [
            r"divin\w*",
            r"prophec\w*",
            r"foretell\w*",
            r"foresee\w*",
            r"seer\b",
            r"oracle\b",
            r"visions? of (?:the )?future",
            r"predict\w* (?:the )?future",
        ],
    },
    {
        "theme": "Urban fantasy",
        "description": "Supernatural or magical stories set in contemporary or urban environments.",
        "subjects": [r"urban fantasy", r"contemporary fantasy", r"fantasy\s*,\s*urban"],
        "text": [r"urban fantasy", r"modern.?day (?:city|world|setting)", r"contemporary (?:city|world|setting)", r"in the streets of (?:new york|london|chicago|los angeles)"],
    },
    {
        "theme": "Paranormal romance",
        "description": "Romantic relationships involving paranormal beings or supernatural forces.",
        "subjects": [r"romance.*paranormal", r"paranormal.*romance"],
        "text": [r"paranormal romance", r"romance with (?:a |an )?(?:vampire|werewolf|demon|angel|fae)", r"falls? in love with (?:a |an )?(?:vampire|werewolf|demon|angel|fae)"],
    },
    {
        "theme": "Romantic fantasy",
        "description": "Fantasy plots in which romantic relationships are a central story thread.",
        "subjects": [r"romance.*fantasy", r"fantasy.*romance", r"romantasy"],
        "text": [r"romantic fantasy", r"fantasy romance", r"enemies to lovers", r"slow.?burn romance", r"love and magic", r"romance.*kingdom", r"love interest"],
    },
    {
        "theme": "Angels, demons, and fae",
        "description": "Stories featuring angels, demons, fae, fairies, or related supernatural beings.",
        "subjects": [r"angels?", r"demons?", r"fae\b", r"faeries?", r"fairies"],
        "text": [r"\bangels?\b", r"\bdemons?\b", r"\bfae\b", r"\bfaeries\b", r"\bfairies\b", r"fair folk", r"faerie courts?"],
    },
    {
        "theme": "Gothic fantasy",
        "description": "Fantasy shaped by eerie settings, haunting secrets, and gothic atmosphere.",
        "subjects": [r"gothic fiction", r"gothic fantasy", r"gothic horror"],
        "text": [r"gothic fantasy", r"gothic atmosphere", r"haunted cathedral", r"decaying mansion", r"haunting and atmospheric", r"gothic tale"],
    },
    {
        "theme": "Dark fantasy and horror",
        "description": "Fantasy with horror elements, dread, monsters, or disturbing supernatural threats.",
        "subjects": [r"dark fantasy", r"supernatural horror"],
        "text": [r"dark fantasy", r"horror", r"terrifying", r"nightmar\w*", r"dread", r"monstrous", r"unspeakable evil", r"supernatural threat"],
    },
    {
        "theme": "Murder and investigation",
        "description": "Murder, crime-solving, investigations, and uncovering hidden truths.",
        "subjects": [r"murder", r"detective", r"crime fiction", r"criminal investigation", r"mystery fiction"],
        "text": [r"murder\w*", r"investigat\w*", r"detective", r"homicide", r"serial killer", r"solve the crime", r"killer is still", r"crime scene", r"uncover the truth"],
    },
    {
        "theme": "Political intrigue and court power",
        "description": "Power struggles, court politics, succession, conspiracies, and competing rulers.",
        "subjects": [r"political intrigue", r"court politics", r"political fiction"],
        "text": [r"political intrigue", r"court politics", r"power struggle", r"fight for the throne", r"claim to the throne", r"royal court", r"succession", r"conspir\w*", r"rival kingdoms"],
    },
    {
        "theme": "Quest and found allies",
        "description": "Journeys, impossible tasks, dangerous quests, and unlikely groups working together.",
        "subjects": [r"quest", r"adventure fiction"],
        "text": [r"quest to", r"dangerous quest", r"impossible task", r"unlikely allies", r"band of misfits", r"set out to", r"journey to save", r"companions"],
    },
    {
        "theme": "Dystopia, oppression, and rebellion",
        "description": "Oppressive systems, survival under authoritarian power, and resistance or rebellion.",
        "subjects": [r"dystopian", r"oppression", r"rebellion", r"totalitarian", r"effects of war"],
        "text": [r"dystopian", r"oppress\w*", r"rebell\w*", r"authoritarian", r"totalitarian", r"resistance movement", r"overthrow the regime", r"survival .*regime", r"government forces"],
    },
    {
        "theme": "Epic and high fantasy",
        "description": "Large-scale fantasy worlds with kingdoms, ancient powers, wars, or world-changing stakes.",
        "subjects": [r"epic fantasy", r"high fantasy", r"fantasy, epic"],
        "text": [r"epic fantasy", r"high fantasy", r"ancient powers", r"fate of the kingdom", r"save the kingdom", r"war between kingdoms", r"world.?ending", r"dark lord"],
    },
    {
        "theme": "Magic schools and academies",
        "description": "Stories centered on learning magic or training in magical institutions.",
        "subjects": [r"magic schools", r"wizard school", r"magical academies"],
        "text": [r"school of magic", r"academy of magic", r"magical academy", r"learn to control (?:her|his|their) magic", r"students at .*academy", r"magic school"],
    },
    {
        "theme": "Family, loyalty, and sacrifice",
        "description": "Stories shaped by family bonds, protecting loved ones, loyalty, and self-sacrifice.",
        "subjects": [r"families", r"family relations", r"self-sacrifice", r"brothers and sisters"],
        "text": [r"protect her family", r"protect his family", r"sacrifice .* for", r"self.?sacrifice", r"sisters suffer", r"save her sister", r"save his sister", r"family loyalty"],
    },
]


def _clean(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _subjects(value: object) -> list[str]:
    text = _clean(value)
    if not text:
        return []
    if text.startswith("[") and text.endswith("]"):
        import ast
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [_clean(item) for item in parsed if _clean(item)]
        except (ValueError, SyntaxError):
            pass
    for separator in ("|", ";", ","):
        if separator in text:
            return [_clean(item) for item in text.split(separator) if _clean(item)]
    return [text]


def _matched_patterns(text: str, patterns: list[str]) -> list[str]:
    hits = []
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            term = _clean(match.group(0))
            if term and term.lower() not in {hit.lower() for hit in hits}:
                hits.append(term)
    return hits


def detect_direct_themes(book: dict | pd.Series) -> list[dict]:
    """Find themes directly supported by this book's description/subjects."""
    description = _clean(book.get("description", ""))
    if not description:
        semantic_text = _clean(book.get("semantic_text", ""))
        match = re.search(
            r"(?:^|\n)Description:\s*(.*?)(?=\n(?:Title|Author|Subjects):|$)",
            semantic_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        description = _clean(match.group(1)) if match else ""

    subject_list = _subjects(book.get("cleaned_subjects", ""))
    subject_text = " | ".join(subject_list)
    description_hits_text = description
    found = []

    for rule in THEME_RULES:
        subject_hits = []
        for subject in subject_list:
            subject_hits.extend(_matched_patterns(subject, rule["subjects"]))
        subject_hits = list(dict.fromkeys(subject_hits))
        description_hits = _matched_patterns(description_hits_text, rule["text"])

# Prophecy subjects are particularly vulnerable to noisy
# metadata. Require description support or multiple
# independent subject signals.
        if rule["theme"] == "Prophecy and divination":
            if not description_hits and len(subject_hits) < 2:
                continue

        if not subject_hits and not description_hits:
            continue

        # Evidence score is a transparent support heuristic, not a probability.
        score = min(0.95, 0.56 + 0.08 * bool(subject_hits) + 0.07 * min(len(description_hits), 3))
        evidence_terms = list(dict.fromkeys(subject_hits + description_hits))[:8]
        sources = []
        if subject_hits:
            sources.append("subjects")
        if description_hits:
            sources.append("description")
        found.append({
            "canonical_book_id": _clean(book.get("canonical_book_id", "")),
            "title": _clean(book.get("title", "")),
            "author": _clean(book.get("author", "")),
            "theme": rule["theme"],
            "theme_description": rule["description"],
            "direct_score": round(score, 3),
            "evidence_source": " + ".join(sources),
            "evidence_terms": " | ".join(evidence_terms),
        })
    return found


def _build_theme_outputs(
    books: pd.DataFrame,
    neighborhoods: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build separate direct-evidence profiles and neighbor discoveries."""

    required_books = {"canonical_book_id", "title", "author"}
    missing = required_books - set(books.columns)
    if missing:
        raise ValueError(
            f"semantic_books.csv is missing required columns: {sorted(missing)}"
        )

    required_edges = {"query_book_id", "neighbor_book_id", "similarity"}
    missing = required_edges - set(neighborhoods.columns)
    if missing:
        raise ValueError(
            f"semantic_neighborhoods.csv is missing required columns: {sorted(missing)}"
        )

    book_records = books.to_dict(orient="records")
    direct_by_id = {}
    meta_by_id = {}

    for book in book_records:
        book_id = _clean(book.get("canonical_book_id", ""))
        if not book_id:
            continue

        meta_by_id[book_id] = book
        direct_by_id[book_id] = detect_direct_themes(book)

    # Prepare neighbor evidence. Only direct themes from neighboring books
    # can contribute; discovery candidates never propagate recursively.
    edges = neighborhoods.copy()
    edges["query_book_id"] = edges["query_book_id"].astype(str)
    edges["neighbor_book_id"] = edges["neighbor_book_id"].astype(str)
    edges["similarity"] = pd.to_numeric(
        edges["similarity"], errors="coerce"
    )
    edges = edges.dropna(subset=["similarity"])
    edges = edges[edges["similarity"] >= 0.50]

    neighbor_support = defaultdict(list)

    for edge in edges.itertuples(index=False):
        query_id = str(edge.query_book_id)
        neighbor_id = str(edge.neighbor_book_id)
        similarity = float(edge.similarity)

        for theme_row in direct_by_id.get(neighbor_id, []):
            weighted = similarity * float(theme_row["direct_score"])

            if weighted < 0.30:
                continue

            neighbor = meta_by_id.get(neighbor_id, {})

            neighbor_support[(query_id, theme_row["theme"])].append({
                "score": weighted,
                "similarity": similarity,
                "title": _clean(neighbor.get("title", "")),
                "theme_direct_score": float(theme_row["direct_score"]),
                "evidence_terms": theme_row["evidence_terms"],
            })

    profile_output = []
    discovery_output = []

    for book_id, book in meta_by_id.items():
        direct_rows = {
            row["theme"]: row
            for row in direct_by_id.get(book_id, [])
        }

        # Direct profiles: only evidence from this book's own metadata.
        for theme, direct in direct_rows.items():
            profile_output.append({
                "canonical_book_id": book_id,
                "title": _clean(book.get("title", "")),
                "author": _clean(book.get("author", "")),
                "theme": theme,
                "evidence_type": "direct",
                "evidence_quality": (
                "multiple metadata sources"
                if " + " in direct["evidence_source"]
                else "description supported"
                if "description" in direct["evidence_source"]
                else "subject metadata supported"
                ),
                "theme_description": direct["theme_description"],
                "support_score": direct["direct_score"],
                "evidence_source": direct["evidence_source"],
                "evidence_terms": direct["evidence_terms"],
                "supporting_neighbors": "",
                "direct_score": direct["direct_score"],
                "neighbor_score": 0.0,
            })

        # Neighbor support is used only for discovery candidates.
        for (target_id, theme), supports in neighbor_support.items():
            if target_id != book_id:
                continue

            # Do not repeat themes already established by direct evidence.
            if theme in direct_rows:
                continue

            supports = sorted(
                supports,
                key=lambda item: item["score"],
                reverse=True,
            )

            if not supports:
                continue

            best = supports[0]

            # Preserve the original qualification rules.
            qualifies = len(supports) >= 2 or (
                best["similarity"] >= 0.55
                and best["theme_direct_score"] >= 0.62
            )

            if not qualifies:
                continue

            neighbors_text = "; ".join(
                f"{item['title']} ({item['similarity']:.3f})"
                for item in supports[:3]
                if item["title"]
            )

            evidence_terms = "Theme signals in: " + ", ".join(
                item["title"]
                for item in supports[:3]
                if item["title"]
            )

            rule = next(
                rule for rule in THEME_RULES
                if rule["theme"] == theme
            )

            discovery_output.append({
                "canonical_book_id": book_id,
                "title": _clean(book.get("title", "")),
                "author": _clean(book.get("author", "")),
                "theme": theme,
                "evidence_type": "indirect",
                "evidence_quality": "similarity-based, unverified",
                "theme_description": rule["description"],
                "support_score": round(min(0.78, best["score"]), 3),
                "evidence_source": "similar books (indirect evidence)",
                "evidence_terms": evidence_terms,
                "supporting_neighbors": neighbors_text,
                "direct_score": 0.0,
                "neighbor_score": round(best["score"], 3),
            })

    columns = [
        "canonical_book_id",
        "title",
        "author",
        "theme",
        "evidence_type",
        "evidence_quality",
        "theme_description",
        "support_score",
        "evidence_source",
        "evidence_terms",
        "supporting_neighbors",
        "direct_score",
        "neighbor_score",
    ]

    profiles = pd.DataFrame(profile_output, columns=columns)
    discoveries = pd.DataFrame(discovery_output, columns=columns)

    for result in (profiles, discoveries):
        if not result.empty:
            result.sort_values(
                ["canonical_book_id", "support_score", "theme"],
                ascending=[True, False, True],
                inplace=True,
            )
            result.drop(
                result.groupby("canonical_book_id").cumcount().loc[
                    lambda counts: counts >= 6
                ].index,
                inplace=True,
            )
            result.reset_index(drop=True, inplace=True)

    return profiles, discoveries


def build_theme_profiles(
    books: pd.DataFrame,
    neighborhoods: pd.DataFrame,
) -> pd.DataFrame:
    """Build theme profiles using only direct metadata evidence."""
    profiles, _ = _build_theme_outputs(books, neighborhoods)
    return profiles


def build_theme_discovery_candidates(
    books: pd.DataFrame,
    neighborhoods: pd.DataFrame,
) -> pd.DataFrame:
    """Build unverified theme suggestions from similar books."""
    _, discoveries = _build_theme_outputs(books, neighborhoods)
    return discoveries




def main() -> None:
    if not SEMANTIC_BOOKS_PATH.exists():
        raise FileNotFoundError(
            f"Missing input artifact: {SEMANTIC_BOOKS_PATH}"
        )

    if not SEMANTIC_NEIGHBORHOODS_PATH.exists():
        raise FileNotFoundError(
            f"Missing input artifact: {SEMANTIC_NEIGHBORHOODS_PATH}"
        )

    books = pd.read_csv(SEMANTIC_BOOKS_PATH)
    neighborhoods = pd.read_csv(SEMANTIC_NEIGHBORHOODS_PATH)

    profiles, discoveries = _build_theme_outputs(
        books,
        neighborhoods,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    profiles.to_csv(OUTPUT_PATH, index=False)
    discoveries.to_csv(DISCOVERY_OUTPUT_PATH, index=False)

    print(f"Books in metadata: {books['canonical_book_id'].nunique():,}")
    print(f"Direct profile assignments: {len(profiles):,}")
    print(f"Books with direct themes: {profiles['canonical_book_id'].nunique():,}")
    print(f"Discovery candidates: {len(discoveries):,}")
    print(f"Books with discovery candidates: {discoveries['canonical_book_id'].nunique():,}")
    print(f"Direct profiles output: {OUTPUT_PATH}")
    print(f"Discovery candidates output: {DISCOVERY_OUTPUT_PATH}")
    print(
        "Note: support_score is a heuristic, not a probability. "
        "Discovery candidates are unverified suggestions."
    )


if __name__ == "__main__":
    main()
