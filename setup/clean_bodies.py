"""Bring stored comment text in line with what ingest makes of the source CSV.

    python -m setup.clean_bodies data/yelp_sample.csv --source yelp_review_full
    python -m setup.clean_bodies data/yelp_sample.csv --source yelp_review_full --apply

The first command only shows what would change. After --apply, run
`python -m setup.embed`: changed comments lose their embedding, so it
re-embeds exactly those. Uses DATABASE_URL, so for Neon put
`DATABASE_URL="$NEON_URL"` in front.

Ingest skips comments it has already stored, so rows stored before a cleaning
fix keep their old text; this updates them. Each new body is computed from the
raw CSV, never from the stored text: decoding stored text again would read a
real backslash as an escape (C:\\new -> "C:", line break, "ew"). So running it
again changes nothing, and no per-row "already cleaned" flag is needed.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
from pathlib import Path

from feedback_insights.config import DATABASE_URL
from feedback_insights.db import connect
from setup.ingest import read_csv

STORED_SQL = 'SELECT id, source_id, body FROM comments WHERE source = %s'
# Only if the body is still the one we read: nothing else rewrites bodies
# today (ingest skips stored rows), but a future writer's newer text must win.
UPDATE_SQL = (
    'UPDATE comments SET body = %s, embedding = NULL WHERE id = %s AND body = %s'
)

Change = tuple[int, str, str]  # (comment id, stored body, body from the CSV)


def stored_bodies(conn, source: str) -> list[tuple[int, str, str]]:
    """(id, source_id, body) for every stored comment of one dataset."""
    with conn.cursor() as cur:
        cur.execute(STORED_SQL, (source,))
        return cur.fetchall()


def update_bodies(conn, found: Iterable[Change]) -> list[int]:
    """Store the new bodies and clear their embeddings. Doesn't commit.

    Returns the ids skipped because their body changed since it was read.
    """
    skipped = []
    with conn.cursor() as cur:
        for cid, old, new in found:
            cur.execute(UPDATE_SQL, (new, cid, old))
            if cur.rowcount == 0:
                skipped.append(cid)
    return skipped


def changes(
    stored: Iterable[tuple[int, str, str]], fresh: Mapping[str, str]
) -> list[Change]:
    """The stored comments whose body differs from ingest's body for the same row.

    `fresh` maps source_id -> body as ingest makes it from the CSV today.
    Comments that aren't in the CSV are left alone.
    """
    return [
        (cid, body, fresh[sid])
        for cid, sid, body in stored
        if sid in fresh and fresh[sid] != body
    ]


def resync(
    csv_path: Path, source: str, apply: bool, database_url: str | None = None
) -> tuple[list[Change], list[int]]:
    """Find, and with `apply` store, the changed bodies.

    Returns the changes and the ids skipped because another writer changed
    them in between.
    """
    fresh = {c.source_id: c.body for c in read_csv(csv_path)}
    with connect(database_url) as conn:  # one transaction: all rows or none
        found = changes(stored_bodies(conn, source), fresh)
        skipped = update_bodies(conn, found) if apply else []
    return found, skipped


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('csv_path', type=Path, help='the CSV the comments came from')
    parser.add_argument(
        '--source', required=True, help='the dataset name used when ingesting'
    )
    parser.add_argument(
        '--apply',
        action='store_true',
        help='write the changes (default: only show them)',
    )
    args = parser.parse_args(argv)

    found, skipped = resync(args.csv_path, args.source, args.apply, DATABASE_URL)
    for cid, old, new in found[:3]:
        print(f'comment {cid}:\n  before: {old[:120]}\n  after:  {new[:120]}')
    if not args.apply:
        print(f'\n{len(found)} comments would change. Run with --apply to change them.')
    elif found:
        print(
            f'\nUpdated {len(found) - len(skipped)} comments. '
            'Now re-embed them: python -m setup.embed'
        )
        if skipped:
            print(
                f'Skipped {len(skipped)} changed by something else meanwhile: '
                f'{skipped[:10]}. Run again to check them.'
            )
    else:
        print('\nNothing to update: every stored comment matches the CSV.')


if __name__ == '__main__':
    main()
