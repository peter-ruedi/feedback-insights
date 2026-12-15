"""Check the citations in Claude's answers (collected by eval/collect_answers.py).

    python eval/check_citations.py                  # eval/answers/answers.jsonl
    python eval/check_citations.py --name second-run --save

For every answer it checks each cited comment:

  exists     the id is a comment in the database
  retrieved  the id was among the comments that answer's searches returned
  quote      each quote appears in the comment it names, word for word; only
             spacing, letter case, curly vs straight quotes, dashes and "..."
             for left-out words may differ

Run it against the same database the answers were collected from: comment ids
differ between databases.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
ANSWERS_DIR = EVAL_DIR / 'answers'
RESULTS_DIR = EVAL_DIR / 'results'

_ELLIPSIS = re.compile(r'\s*(?:\.\s*\.\s*\.|…|\[\s*(?:\.\.\.|…)\s*\])\s*')
_TRANSLATE = str.maketrans(
    {
        '‘': "'",
        '’': "'",
        '“': '"',
        '”': '"',
        '–': '-',
        '—': '-',
        ' ': ' ',
    },
)


# ---- quote matching (pure, tested) ----------------------------------------------------


def normalize(text: str) -> str:
    """Unify quotes, dashes, spacing and letter case; keep the words.

    The Yelp data escapes newlines as a literal \\n and quotation marks as \\",
    which Claude quotes as a plain space and ".
    """
    text = text.translate(_TRANSLATE).replace('\\n', ' ').replace('\\"', '"')
    return ' '.join(text.split()).casefold()


_QUOTE_PAIRS = {'"': '"', "'": "'", '“': '”', '‘': '’'}


def unquote(text: str) -> str:
    """Trim spacing and remove quotation marks that enclose the whole text as a
    matching pair; an unmatched quotation mark at either edge is kept."""
    text = text.strip()
    while len(text) >= 2 and _QUOTE_PAIRS.get(text[0]) == text[-1]:
        text = text[1:-1].strip()
    return text


def quote_fragments(quote: str) -> list[str]:
    """Split a quote at its "..." into the pieces that must appear, in order.

    Empty pieces are dropped, but punctuation-only pieces are kept: in
    'Great ... !' the '!' must still appear after 'Great'.
    """
    cleaned = unquote(normalize(quote))
    return [f.strip() for f in _ELLIPSIS.split(cleaned) if f.strip()]


def find_words(haystack: str, needle: str, start: int = 0) -> int:
    """Index of `needle` in `haystack` from `start`, only where it begins and
    ends at a word boundary (so "fair" doesn't match inside "fairly"); -1 if
    absent. An edge that is punctuation needs no boundary."""
    if not needle:
        return -1
    before = r'(?<!\w)' if needle[0].isalnum() or needle[0] == '_' else ''
    after = r'(?!\w)' if needle[-1].isalnum() or needle[-1] == '_' else ''
    match = re.compile(before + re.escape(needle) + after).search(haystack, start)
    return match.start() if match else -1


def quote_in_comment(quote: str, body: str) -> str:
    """'exact', 'normalized', or 'missing': how well the quote matches the comment.

    Both paths require complete words at the start and end of the quote and of
    each piece around a "...", so a quote can't end inside a longer word.
    """
    # A quote needs at least one word; '...' or '!' alone cites nothing, even
    # where it appears in the comment. Checked before both paths below.
    # Punctuation is kept in the pieces, so 'Great!' doesn't match 'Great?'.
    fragments = quote_fragments(quote)
    if not any(re.search(r'\w', f) for f in fragments):
        return 'missing'
    plain = unquote(quote)
    if find_words(body, plain) >= 0:
        return 'exact'
    haystack = normalize(body)
    pos = 0
    for fragment in fragments:
        found = find_words(haystack, fragment, pos)
        if found < 0:
            return 'missing'
        pos = found + len(fragment)
    return 'normalized'


# ---- checking one answer --------------------------------------------------------------


def check_answer(record: dict, bodies: dict[int, str]) -> dict:
    """Check one collected answer. `bodies` maps comment id -> text for cited ids."""
    answer = record.get('answer') or {}
    retrieved = set(record.get('retrieved_ids', []))
    cited: list[int] = []
    for theme in answer.get('themes', []):
        cited += [int(c) for c in theme.get('comment_ids', [])]
        cited += [
            int(q['comment_id']) for q in theme.get('quotes', []) if 'comment_id' in q
        ]
    cited = list(dict.fromkeys(cited))  # unique, in order

    problems: list[str] = []
    for cid in cited:
        if cid not in bodies:
            problems.append(f'id {cid} is not a comment in the database')
        elif cid not in retrieved:
            problems.append(f'id {cid} was cited but never returned by a search')

    quotes = {'exact': 0, 'normalized': 0, 'missing': 0}
    for theme in answer.get('themes', []):
        for q in theme.get('quotes', []):
            body = bodies.get(int(q.get('comment_id', -1)))
            verdict = (
                quote_in_comment(q.get('text', ''), body)
                if body is not None
                else 'missing'
            )
            quotes[verdict] += 1
            if verdict == 'missing':
                problems.append(
                    f'quote not found in comment {q.get("comment_id")}: "{q.get("text", "")[:80]}"'
                )

    return {
        'id': record['id'],
        'question': record.get('question'),
        # Failure is decided by the flag; the message may be missing or empty.
        'failed': bool(record.get('is_error')),
        'error': (record.get('error') or 'failed (no error message)')
        if record.get('is_error')
        else None,
        'themes': len(answer.get('themes', [])),
        'cited': len(cited),
        'cited_existing': sum(c in bodies for c in cited),
        'cited_retrieved': sum(c in retrieved for c in cited),
        'quotes': quotes,
        'problems': problems,
    }


def summarize(checks: list[dict]) -> dict:
    ok = [c for c in checks if not c['failed']]
    total = {
        k: sum(c['quotes'][k] for c in ok) for k in ('exact', 'normalized', 'missing')
    }
    quotes = sum(total.values())
    cited = sum(c['cited'] for c in ok)
    return {
        'answers': len(checks),
        'failed_runs': len(checks) - len(ok),
        'cited_ids': cited,
        'ids_existing': sum(c['cited_existing'] for c in ok),
        'ids_retrieved': sum(c['cited_retrieved'] for c in ok),
        'quotes': quotes,
        'quotes_exact': total['exact'],
        'quotes_normalized': total['normalized'],
        'quotes_missing': total['missing'],
        'quote_accuracy': round((quotes - total['missing']) / quotes, 3)
        if quotes
        else None,
        'answers_without_problems': sum(not c['problems'] for c in ok),
    }


def report(checks: list[dict], summary: dict) -> str:
    s = summary
    totals = (
        f'  {s["answers"]} answers ({s["failed_runs"]} failed runs), '
        f'{s["cited_ids"]} cited comment ids, {s["quotes"]} quotes'
    )
    quotes = (
        f'  quotes found:            {s["quotes"] - s["quotes_missing"]}/{s["quotes"]} '
        f'({s["quotes_exact"]} exact, {s["quotes_normalized"]} after normalizing)'
    )
    lines = [
        totals,
        f'  ids that exist:          {s["ids_existing"]}/{s["cited_ids"]}',
        f'  ids that were retrieved: {s["ids_retrieved"]}/{s["cited_ids"]}',
        quotes,
        f'  answers with no problem: {s["answers_without_problems"]}/{s["answers"] - s["failed_runs"]}',
    ]
    failed = [c for c in checks if c['failed']]
    flagged = [c for c in checks if c['problems'] and not c['failed']]
    if flagged:
        lines.append('\n  Problems:')
        for c in flagged:
            lines.append(f'    {c["id"]}  {c["question"]}')
            lines += [f'        - {p}' for p in c['problems']]
    if failed:
        lines.append('\n  Runs that failed (collect them again):')
        lines += [f'    {c["id"]}  {str(c["error"])[:100]}' for c in failed]
    return '\n'.join(lines)


def latest_records(records: list[dict]) -> list[dict]:
    """One record per question: the newest, so a retried run replaces a failed one."""
    latest: dict[str, dict] = {}
    for record in records:
        latest.pop(record['id'], None)  # keep file order of the newest records
        latest[record['id']] = record
    return list(latest.values())


# ---- database ---------------------------------------------------------------------------


def fetch_bodies(ids: list[int]) -> dict[int, str]:
    from psycopg.rows import tuple_row

    from feedback_insights.db import connect

    if not ids:
        return {}
    # Ask for tuple rows here, so this works even if connect() ever switches
    # the connection to dict rows.
    with connect() as conn, conn.cursor(row_factory=tuple_row) as cur:
        cur.execute('SELECT id, body FROM comments WHERE id = ANY(%s)', (ids,))
        return {comment_id: body for comment_id, body in cur.fetchall()}


def check_all(
    records: list[dict], lookup: Callable[[list[int]], dict[int, str]]
) -> list[dict]:
    wanted: set[int] = set()
    for r in records:
        for theme in (r.get('answer') or {}).get('themes', []):
            wanted.update(int(c) for c in theme.get('comment_ids', []))
            wanted.update(
                int(q['comment_id'])
                for q in theme.get('quotes', [])
                if 'comment_id' in q
            )
    bodies = lookup(sorted(wanted))
    return [check_answer(r, bodies) for r in records]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--name', default='answers', help='read eval/answers/<name>.jsonl'
    )
    parser.add_argument(
        '--save',
        action='store_true',
        help='save to eval/results/<date>-citations-<name>.json',
    )
    args = parser.parse_args(argv)

    path = ANSWERS_DIR / f'{args.name}.jsonl'
    if not path.exists():
        sys.exit(f'No answers at {path}: run eval/collect_answers.py first.')
    sys.path.insert(0, str(EVAL_DIR))
    from collect_answers import read_records

    try:
        all_records, tail = read_records(path.read_text(encoding='utf-8'))
    except ValueError as err:
        sys.exit(f'{path}: {err}')
    if tail:
        print(
            f'Skipped an incomplete last record in {path.name} (an interrupted '
            f'write). Run eval/collect_answers.py --name {args.name} to ask it again.\n',
            file=sys.stderr,
        )
    # One record per question: a retried question's newest attempt replaces earlier ones.
    records = latest_records(all_records)

    checks = check_all(records, fetch_bodies)
    summary = summarize(checks)
    print(report(checks, summary))

    if args.save:
        RESULTS_DIR.mkdir(exist_ok=True)
        day = datetime.now().astimezone().date().isoformat()
        out = RESULTS_DIR / f'{day}-citations-{args.name}.json'
        out.write_text(
            json.dumps({'summary': summary, 'answers': checks}, indent=2) + '\n',
            encoding='utf-8',
        )
        print(f'\n  Saved {out}')


if __name__ == '__main__':
    main()
