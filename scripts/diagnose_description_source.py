from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASETS = [
    ("you enriched", PROJECT_ROOT / "data" / "raw" / "you_books_enriched.csv"),
    ("sarah enriched", PROJECT_ROOT / "data" / "raw" / "sarah_books_enriched.csv"),
    ("shannon enriched", PROJECT_ROOT / "data" / "raw" / "shannon_books_enriched.csv"),
    ("canonical", PROJECT_ROOT / "data" / "processed" / "canonical" / "canonical_books.csv"),
    ("semantic", PROJECT_ROOT / "data" / "processed" / "canonical" / "semantic_books.csv"),
]


def clean(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Trace a book description across enriched source files, "
            "canonical metadata, and semantic metadata. Read-only."
        )
    )
    parser.add_argument(
        "title",
        help='Book title or title fragment, e.g. "House of Earth and Blood".',
    )
    parser.add_argument(
        "--chars",
        type=int,
        default=1200,
        help="Maximum description characters to display per match (default: 1200).",
    )
    args = parser.parse_args()

    print("=" * 88)
    print("DESCRIPTION SOURCE TRACE (READ ONLY)")
    print(f"Search: {args.title}")
    print("=" * 88)

    found_any = False

    for label, path in DATASETS:
        print(f"\n[{label}] {path}")

        if not path.exists():
            print("  File not found; skipped.")
            continue

        df = pd.read_csv(path)

        if "title" not in df.columns:
            print("  No title column; skipped.")
            continue

        title_mask = df["title"].fillna("").astype(str).str.contains(
            args.title,
            case=False,
            regex=False,
            na=False,
        )
        matches = df.loc[title_mask]

        if matches.empty:
            print("  No matching title.")
            continue

        found_any = True
        print(f"  Matches: {len(matches)}")

        for index, row in matches.head(10).iterrows():
            title = clean(row.get("title"))
            author = clean(row.get("author"))
            description = clean(row.get("description"))
            semantic_text = clean(row.get("semantic_text"))

            print(f"\n  Row index: {index}")
            print(f"  Title: {title}")
            print(f"  Author: {author}")
            print(f"  Description length: {len(description)}")
            if description:
                print(f"  Description repr: {description[:args.chars]!r}")
            else:
                print("  Description: <empty or missing>")

            if semantic_text:
                print(f"  Semantic text length: {len(semantic_text)}")
                print(f"  Semantic text repr: {semantic_text[:args.chars]!r}")
                if description:
                    print(
                        "  Description occurs verbatim in semantic text: "
                        f"{description in semantic_text}"
                    )

    if not found_any:
        print("\nNo matching titles were found in any available dataset.")

    print("\nInterpretation:")
    print("- If the words are already joined in an enriched file, inspect the enrichment/source step.")
    print("- If enriched text looks correct but canonical text differs, inspect canonicalization.")
    print("- If canonical text looks correct but semantic text differs, inspect metadata normalization.")
    print("- This script only reads files; it does not modify or regenerate anything.")


if __name__ == "__main__":
    main()
