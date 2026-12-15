"""Load a CSV of comments into the feedback database.

Expected columns: `text` (required), and optionally `id`, `rating`, `created_at`.

    python -m setup.ingest data/yelp_sample.csv --source yelp_review_full
"""

from __future__ import annotations

import argparse
import csv
import re
from collections.abc import Iterable, Iterator
from datetime import datetime
from pathlib import Path

from feedback_insights.db import comments as comments_db
from feedback_insights.models.feedback import Comment

MIN_CHARS = 20  # skip one-word comments; they add noise to retrieval


# Backslash escapes as JSON writes them. A run of \uXXXX is matched whole, so an
# emoji written as two (a UTF-16 surrogate pair) decodes to one character.
_ESCAPE = re.compile(r'(?:\\u[0-9a-fA-F]{4})+|\\(.)', re.DOTALL)
_SIMPLE = {'n': '\n', 't': '\t', 'r': '\r', '"': '"', '\\': '\\', '/': '/'}


def _unescape(match: re.Match) -> str:
    if match.group(1) is None:  # \uXXXX, one or more
        units = bytes.fromhex(match.group(0).replace('\\u', ''))
        return units.decode('utf-16-be', errors='replace')
    char = match.group(1)
    return _SIMPLE.get(char, '\\' + char)  # unknown escapes stay as they were


def clean_text(text: str) -> str:
    """Decode the backslash escapes some datasets store literally, then collapse
    all whitespace to single spaces.

    The Yelp data has \\" for quotation marks, \\n for line breaks, \\u00e9 for
    accented letters and \\\\ for a backslash. It's one pass from left to
    right, so \\\\n is a backslash followed by "n", not a line break.

    Only for raw text: cleaning the result again can decode a real backslash
    (C:\\new becomes "C:", a line break, "ew"). setup.clean_bodies therefore
    always starts from the raw CSV.
    """
    return ' '.join(_ESCAPE.sub(_unescape, text).split())


def _parse_rating(value: str | None) -> int | None:
    if value is None or value.strip() == '':
        return None
    rating = int(float(value))
    if not 1 <= rating <= 5:
        raise ValueError(f'rating out of range 1-5: {value!r}')
    return rating


def _parse_date(value: str | None) -> datetime | None:
    if value is None or value.strip() == '':
        return None
    return datetime.fromisoformat(value.strip())  # 3.11+ accepts a trailing 'Z'


def parse_rows(rows: Iterable[dict[str, str]]) -> Iterator[Comment]:
    """Turn CSV dict rows into Comments, skipping empty or very short text.

    Rows without an `id` get their 1-based row number, so reloading the same
    file is idempotent.
    """
    for n, row in enumerate(rows, start=1):
        body = clean_text(row.get('text') or '')
        if len(body) < MIN_CHARS:
            continue
        yield Comment(
            source_id=(row.get('id') or '').strip() or str(n),
            body=body,
            rating=_parse_rating(row.get('rating')),
            created_at=_parse_date(row.get('created_at')),
        )


def read_csv(path: Path) -> list[Comment]:
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or 'text' not in reader.fieldnames:
            raise ValueError(f"{path} needs a 'text' column; found {reader.fieldnames}")
        return list(parse_rows(reader))


def load(comments: list[Comment], source: str, database_url: str) -> int:
    """Store comments; return how many were new (already-stored ones are skipped)."""
    return comments_db.save_comments(source, comments, database_url)


def main() -> None:
    from feedback_insights.config import DATABASE_URL

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('csv_path', type=Path)
    parser.add_argument(
        '--source', required=True, help='dataset name stored with each row'
    )
    args = parser.parse_args()

    comments = read_csv(args.csv_path)
    added = load(comments, args.source, DATABASE_URL)
    print(f'Read {len(comments)} comments, {added} of them new.')


if __name__ == '__main__':
    main()
