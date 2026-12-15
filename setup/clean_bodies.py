"""Clean comments that were stored before ingest decoded backslash escapes.

    python -m setup.clean_bodies            # show what would change
    python -m setup.clean_bodies --apply    # change it, then: python -m setup.embed

Each changed comment gets the same cleaning as ingest and loses its embedding,
so `python -m setup.embed` re-embeds exactly those comments. Re-running it is
safe: comments that are already clean are left alone. Uses DATABASE_URL, so
for Neon run it as `DATABASE_URL="$NEON_URL" python -m setup.clean_bodies`.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable

from setup.ingest import clean_text

# Every escape has a backslash, so only these comments can change.
CANDIDATES_SQL = "SELECT id, body FROM comments WHERE position('\\' in body) > 0"
UPDATE_SQL = 'UPDATE comments SET body = %s, embedding = NULL WHERE id = %s'


def changes(rows: Iterable[tuple[int, str]]) -> list[tuple[int, str, str]]:
    """(id, old body, new body) for each comment that cleaning would change."""
    out = []
    for comment_id, body in rows:
        cleaned = clean_text(body)
        if cleaned != body:
            out.append((comment_id, body, cleaned))
    return out


def main(argv: list[str] | None = None) -> None:
    from feedback_insights.config import DATABASE_URL
    from feedback_insights.db import connect

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--apply',
        action='store_true',
        help='write the changes (default: only show them)',
    )
    args = parser.parse_args(argv)

    with connect(DATABASE_URL) as conn:  # one transaction: all rows or none
        found = changes(conn.execute(CANDIDATES_SQL).fetchall())
        for comment_id, old, new in found[:3]:
            print(
                f'comment {comment_id}:\n  before: {old[:120]}\n  after:  {new[:120]}'
            )
        if not args.apply:
            print(
                f'\n{len(found)} comments would change. Run with --apply to change them.'
            )
            return
        with conn.cursor() as cur:
            cur.executemany(UPDATE_SQL, [(new, cid) for cid, _old, new in found])
    print(f'\nCleaned {len(found)} comments. Now re-embed them: python -m setup.embed')


if __name__ == '__main__':
    main()
