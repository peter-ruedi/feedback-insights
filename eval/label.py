"""Label which comments are relevant to each eval question (step 2 of the eval).

For each question in eval/questions.yaml, this runs the real search, takes the
top candidates ("pooling"), and shows them to you one at a time:

    python eval/label.py                  # all questions, top 30 each
    python eval/label.py --only q05 q25   # just these questions
    python eval/label.py --k 40           # bigger pool; only new candidates are asked

Keys:  y = relevant   n = not relevant   ? = unsure   m = show the whole comment
       b = undo the last answer   s = skip to the next question   q = save and quit

Candidates are shuffled and shown without rank or similarity, so the system's
own ranking can't sway your judgment. Every answer is saved straight away to
eval/labels.yaml, keyed by `source_id` (the same in every database), so you can
stop at any time and resume later.
"""

from __future__ import annotations

import argparse
import os
import random
import tempfile
import textwrap
from collections.abc import Callable, Iterable
from pathlib import Path

import yaml

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = EVAL_DIR / 'questions.yaml'
LABELS_FILE = EVAL_DIR / 'labels.yaml'

VERDICTS = {'y': 'relevant', 'n': 'not_relevant', '?': 'unsure'}
PREVIEW_CHARS = 700


# ---- files -------------------------------------------------------------------


def load_questions(path: Path = QUESTIONS_FILE) -> tuple[str, list[dict]]:
    data = yaml.safe_load(path.read_text(encoding='utf-8'))
    return data['source'], data['questions']


def load_labels(path: Path = LABELS_FILE) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding='utf-8')) or {}


def save_labels(labels: dict, path: Path = LABELS_FILE) -> None:
    """Write atomically: a crash mid-write can't leave a half-written file."""
    text = yaml.safe_dump(labels, sort_keys=True, allow_unicode=True, width=100)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.labels-', suffix='.yaml')
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(text)
    os.replace(tmp, path)


# ---- label bookkeeping (pure, tested) -----------------------------------------


def entry_for(labels: dict, qid: str, question: str) -> dict:
    """The label record for one question, created empty if missing."""
    entry = labels.setdefault(qid, {})
    entry.setdefault('question', question)
    for key in VERDICTS.values():
        entry.setdefault(key, [])
    return entry


def judged(entry: dict) -> set[str]:
    return {sid for key in VERDICTS.values() for sid in entry.get(key, [])}


def record(entry: dict, source_id: str, key: str) -> None:
    """Store one verdict, replacing any earlier verdict for the same comment."""
    for k in VERDICTS.values():
        if source_id in entry[k]:
            entry[k].remove(source_id)
    entry[key].append(source_id)
    entry[key].sort()


def unrecord(entry: dict, source_id: str) -> None:
    for k in VERDICTS.values():
        if source_id in entry[k]:
            entry[k].remove(source_id)


def pending(candidates: list[dict], entry: dict, seed: str) -> list[dict]:
    """Candidates not judged yet, in a shuffled order that's stable per question."""
    done = judged(entry)
    todo = [c for c in candidates if c['source_id'] not in done]
    random.Random(seed).shuffle(todo)
    return todo


# ---- search (real database) ---------------------------------------------------


def make_candidate_finder(source: str) -> Callable[[str, int], list[dict]]:
    """Run the app's real search, then add each hit's stable source_id."""
    from feedback_insights.db import connect
    from feedback_insights.search import search

    def find(question: str, k: int) -> list[dict]:
        with connect() as conn:
            hits = search(conn, question, k, source=source)  # filter before LIMIT
            ids = [h.id for h in hits]
            rows = conn.execute(
                'SELECT id, source_id FROM comments WHERE id = ANY(%s) AND source = %s',
                (ids, source),
            ).fetchall()
        source_ids = dict(rows)
        if len(source_ids) != len(
            hits
        ):  # search is scoped to `source`, so this shouldn't happen
            raise RuntimeError(f'search returned comments outside source {source!r}')
        return [
            {'source_id': source_ids[h.id], 'body': h.body, 'rating': h.rating}
            for h in hits
        ]

    return find


# ---- the interactive loop -----------------------------------------------------


def show(
    candidate: dict, n: int, total: int, full: bool, out: Callable[[str], None]
) -> None:
    body = candidate['body']
    if not full and len(body) > PREVIEW_CHARS:
        body = (
            body[:PREVIEW_CHARS].rsplit(' ', 1)[0]
            + f' … [m = {len(candidate["body"])} chars, show all]'
        )
    stars = f'{candidate["rating"]}★' if candidate.get('rating') else 'no rating'
    out(f'\n  [{n}/{total}] {candidate["source_id"]} · {stars}')
    out(textwrap.indent(textwrap.fill(body, width=96), '    '))


def label_question(
    q: dict,
    candidates: list[dict],
    labels: dict,
    save: Callable[[dict], None],
    ask: Callable[[str], str],
    out: Callable[[str], None],
) -> str:
    """Label one question's candidates. Returns "done", "skip" or "quit"."""
    entry = entry_for(labels, q['id'], q['question'])
    todo = pending(candidates, entry, seed=q['id'])
    if not todo:
        return 'done'

    out(f'\n=== {q["id"]} ({q.get("type", "")}): {q["question"]}')
    if q.get('notes'):
        out(f'    rule: {q["notes"]}')
    out(f'    {len(todo)} to judge, {len(judged(entry))} already done')

    history: list[str] = []
    i, full = 0, False
    while i < len(todo):
        c = todo[i]
        show(c, len(judged(entry)) + 1, len(judged(entry)) + len(todo) - i, full, out)
        key = (
            ask('    relevant? [y/n/?]  m=more b=back s=skip q=quit > ').strip().lower()
        )
        full = False
        if key in VERDICTS:
            record(entry, c['source_id'], VERDICTS[key])
            save(labels)
            history.append(c['source_id'])
            i += 1
        elif key == 'm':
            full = True
        elif key == 'b':
            if history:
                unrecord(entry, history.pop())
                save(labels)
                i -= 1
            else:
                out('    nothing to undo in this question')
        elif key == 's':
            return 'skip'
        elif key == 'q':
            return 'quit'
        else:
            out('    type y, n, ?, m, b, s or q')
    return 'done'


def summary(questions: Iterable[dict], labels: dict) -> str:
    lines = [f'  {"id":<5} {"relevant":>8} {"not":>5} {"unsure":>6}  question']
    for q in questions:
        e = labels.get(q['id'], {})
        lines.append(
            f'  {q["id"]:<5} {len(e.get("relevant", [])):>8} {len(e.get("not_relevant", [])):>5} '
            f'{len(e.get("unsure", [])):>6}  {q["question"]}'
        )
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--k', type=int, default=30, help='candidates per question (pool size)'
    )
    parser.add_argument(
        '--only', nargs='+', metavar='ID', help='label only these question ids'
    )
    args = parser.parse_args(argv)

    source, questions = load_questions()
    if args.only:
        unknown = set(args.only) - {q['id'] for q in questions}
        if unknown:
            parser.error(f'unknown question ids: {", ".join(sorted(unknown))}')
        questions = [q for q in questions if q['id'] in args.only]

    labels = load_labels()
    find = make_candidate_finder(source)
    print(__doc__.split('Keys:')[1].split('Candidates')[0].rstrip())

    for q in questions:
        result = label_question(
            q, find(q['question'], args.k), labels, save_labels, input, print
        )
        if result == 'quit':
            break
    print('\nSaved to eval/labels.yaml\n' + summary(questions, labels))


if __name__ == '__main__':
    main()
