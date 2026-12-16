"""Score search quality against your labels (step 3 of the eval).

    python eval/run_retrieval.py                 # print the scores
    python eval/run_retrieval.py --save baseline # also save to eval/results/<date>-baseline.json

For every question in eval/questions.yaml that has labels in eval/labels.yaml,
it runs the real search and compares the results with your judgments:

  precision@k  share of the top k results you labeled relevant
  recall@k     share of your relevant comments in the top k, out of the most
               that fit: min(k, number relevant)  (1 = nothing missed)
  R-precision  precision in the top R, R = number of relevant comments
               (1 = every relevant comment outranks every irrelevant one)
  MRR          1 / rank of the first relevant result (1 = it came first)
  sim          similarity of the best result (compare with the questions
               that have no relevant comments)
  hit@10       1 if at least one relevant result is in the top 10, else 0

Comments labeled "unsure" are left out of the counts. Results you never judged
(possible after changing the model or settings) count as not relevant and are
reported, so you know when to run eval/label.py again.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from collections.abc import Set as AbstractSet
from datetime import datetime
from pathlib import Path
from statistics import mean

RESULTS_DIR = Path(__file__).resolve().parent / 'results'
SEARCH_K = 20  # deepest cut-off used below


def today() -> str:
    """Today's local date as YYYY-MM-DD (timezone-aware, for result file names)."""
    return datetime.now().astimezone().date().isoformat()


# ---- metrics (pure, tested) -----------------------------------------------------


def precision_at(
    ranked: list[str],
    relevant: set[str],
    k: int,
    ignore: AbstractSet[str] = frozenset(),
) -> float:
    """Share of the top k (after dropping `ignore`d ids) that are relevant."""
    top = [sid for sid in ranked if sid not in ignore][:k]
    return sum(sid in relevant for sid in top) / k if top else 0.0


def recall_at(
    ranked: list[str],
    relevant: set[str],
    k: int,
    ignore: AbstractSet[str] = frozenset(),
) -> float:
    """Share of the relevant comments that made the top k, out of the most that
    could: min(k, number relevant). A top 10 holds at most 10 of 28 relevant
    comments, so dividing by 28 would cap a perfect top 10 at 0.36."""
    if not relevant:
        return 0.0
    top = [sid for sid in ranked if sid not in ignore][:k]
    return sum(sid in relevant for sid in top) / min(k, len(relevant))


def r_precision(
    ranked: list[str], relevant: set[str], ignore: AbstractSet[str] = frozenset()
) -> float:
    """Precision at R, where R = number of relevant comments: the share of the
    top R that are relevant. 1.0 means every relevant comment outranks every
    irrelevant one; unlike precision@10 it isn't capped when R < 10."""
    if not relevant:
        return 0.0
    return precision_at(ranked, relevant, len(relevant), ignore)


def reciprocal_rank(
    ranked: list[str], relevant: set[str], ignore: AbstractSet[str] = frozenset()
) -> float:
    for rank, sid in enumerate((s for s in ranked if s not in ignore), start=1):
        if sid in relevant:
            return 1.0 / rank
    return 0.0


def overlap(a: list[str], b: list[str]) -> float:
    """Jaccard overlap of two result lists: 1 = same comments, 0 = none shared."""
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


def score_question(ranked: list[str], entry: dict) -> dict:
    """Score one question. `ranked` must be long enough to leave SEARCH_K results
    after removing "unsure" ids (evaluate() fetches extra for that)."""
    relevant = set(entry.get('relevant', []))
    unsure = set(entry.get('unsure', []))
    judged = relevant | unsure | set(entry.get('not_relevant', []))
    # Drop unsure ids first, then cut: every cut-off below counts judged results only.
    judged_ranked = [s for s in ranked if s not in unsure]
    top = judged_ranked[:SEARCH_K]
    return {
        'relevant_labeled': len(relevant),
        'precision@5': precision_at(top, relevant, 5),
        'precision@10': precision_at(top, relevant, 10),
        'recall@10': recall_at(top, relevant, 10),
        'recall@20': recall_at(top, relevant, 20),
        'r_precision': r_precision(judged_ranked, relevant),
        'mrr': reciprocal_rank(top, relevant),
        'hit@10': float(any(s in relevant for s in top[:10])),
        'unjudged_in_top20': sum(s not in judged for s in top),
    }


METRICS = [
    'precision@5',
    'precision@10',
    'recall@10',
    'recall@20',
    'r_precision',
    'mrr',
    'hit@10',
]


def evaluate(
    questions: list[dict],
    labels: dict,
    search: Callable[[str, int], list[tuple[str, float]]],
) -> dict:
    """Run every labeled question through `search` and score it.

    `search(question, k)` returns [(source_id, similarity), ...], best first.
    """
    per_question, rankings = {}, {}
    for q in questions:
        entry = labels.get(q['id'])
        if not entry:
            continue
        # Fetch enough for the deepest cut-off (top 20, or top R for R-precision)
        # plus extra so that many remain once "unsure" ids are dropped.
        depth = max(SEARCH_K, len(entry.get('relevant', [])))
        results = search(q['question'], depth + len(entry.get('unsure', [])))
        ranked = [sid for sid, _ in results]
        rankings[q['id']] = ranked
        row = score_question(ranked, entry)
        row.update(
            question=q['question'],
            type=q.get('type', ''),
            top_similarity=round(results[0][1], 3) if results else None,
        )
        per_question[q['id']] = row

    with_relevant = [r for r in per_question.values() if r['relevant_labeled'] > 0]
    averages = (
        {m: round(mean(r[m] for r in with_relevant), 3) for m in METRICS}
        if with_relevant
        else {}
    )
    averages['questions_scored'] = len(with_relevant)

    no_relevant = {
        qid: r['top_similarity']
        for qid, r in per_question.items()
        if r['relevant_labeled'] == 0
    }
    paraphrases = {
        f'{q["id"]}~{q["paraphrase_of"]}': round(
            overlap(rankings[q['id']][:10], rankings[q['paraphrase_of']][:10]), 3
        )
        for q in questions
        if q.get('paraphrase_of')
        and q['id'] in rankings
        and q['paraphrase_of'] in rankings
    }
    return {
        'averages': averages,
        'per_question': per_question,
        'no_relevant_top_similarity': no_relevant,
        'paraphrase_overlap@10': paraphrases,
    }


# ---- real search ------------------------------------------------------------------


def make_search(source: str) -> Callable[[str, int], list[tuple[str, float]]]:
    from feedback_insights.db import connect
    from feedback_insights.search import search

    def run(question: str, k: int) -> list[tuple[str, float]]:
        with connect() as conn:
            hits = search(conn, question, k, source=source)  # filter before LIMIT
            rows = conn.execute(
                'SELECT id, source_id FROM comments WHERE id = ANY(%s) AND source = %s',
                ([h.id for h in hits], source),
            ).fetchall()
        source_ids = dict(rows)
        if len(source_ids) != len(
            hits
        ):  # search is scoped to `source`, so this shouldn't happen
            raise RuntimeError(f'search returned comments outside source {source!r}')
        return [(source_ids[h.id], 1 - h.distance) for h in hits]

    return run


# ---- report -----------------------------------------------------------------------


def report(result: dict) -> str:
    header = (
        f'  {"id":<5} {"P@5":>5} {"P@10":>5} {"R@10":>5} {"R@20":>5} {"R-P":>5} '
        f'{"MRR":>5} {"sim":>5} {"rel":>4} {"new":>4}  question'
    )
    lines = [header]
    for qid, r in result['per_question'].items():
        if r['relevant_labeled'] == 0:
            continue
        lines.append(
            f'  {qid:<5} {r["precision@5"]:>5.2f} {r["precision@10"]:>5.2f} {r["recall@10"]:>5.2f} '
            f'{r["recall@20"]:>5.2f} {r["r_precision"]:>5.2f} {r["mrr"]:>5.2f} '
            f'{r["top_similarity"] or 0:>5.2f} {r["relevant_labeled"]:>4} '
            f'{r["unjudged_in_top20"]:>4}  {r["question"]}'
        )
    a = result['averages']
    if a.get('questions_scored'):
        lines.append(
            f'\n  Average over {a["questions_scored"]} questions: '
            + '  '.join(f'{m} {a[m]:.2f}' for m in METRICS)
        )
    answerable = [
        r['top_similarity']
        for r in result['per_question'].values()
        if r['relevant_labeled'] > 0 and r['top_similarity'] is not None
    ]
    if answerable:
        lines.append(
            f'\n  Top similarity on answerable questions: lowest {min(answerable):.2f}, '
            f'average {mean(answerable):.2f}'
        )
    if result['no_relevant_top_similarity']:
        lines.append(
            '\n  Questions with no relevant comment labeled (top similarity shown):'
        )
        for qid, sim in result['no_relevant_top_similarity'].items():
            lines.append(f'    {qid}  {sim}  {result["per_question"][qid]["question"]}')
    if result['paraphrase_overlap@10']:
        lines.append('\n  Paraphrase overlap in the top 10 (1 = same results):')
        for pair, value in result['paraphrase_overlap@10'].items():
            lines.append(f'    {pair}  {value}')
    unjudged = sum(r['unjudged_in_top20'] for r in result['per_question'].values())
    if unjudged:
        lines.append(
            f"\n  Note: {unjudged} results in the top 20 were never labeled (column 'new'); "
            'they count as not relevant. Run eval/label.py to judge them.'
        )
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from label import load_labels, load_questions

    from feedback_insights import config

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--save', metavar='NAME', help='save results as eval/results/<date>-NAME.json'
    )
    args = parser.parse_args(argv)

    source, questions = load_questions()
    labels = load_labels()
    if not labels:
        sys.exit('No labels yet: run eval/label.py first.')

    result = evaluate(questions, labels, make_search(source))
    result['settings'] = {
        'embedding_model': config.EMBEDDING_MODEL,
        'search_k': SEARCH_K,
        'date': today(),
    }
    print(report(result))

    if args.save:
        RESULTS_DIR.mkdir(exist_ok=True)
        path = RESULTS_DIR / f'{today()}-{args.save}.json'
        path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        print(
            f'\n  Saved {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}'
        )


if __name__ == '__main__':
    main()
