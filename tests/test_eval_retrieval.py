"""The eval scorer's metrics, checked against hand-computed numbers."""

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip('yaml')

EVAL_DIR = Path(__file__).resolve().parent.parent / 'eval'
sys.path.insert(0, str(EVAL_DIR))
_spec = importlib.util.spec_from_file_location(
    'eval_run_retrieval', EVAL_DIR / 'run_retrieval.py'
)
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

# ranked: r1 relevant, n1 not, r2 relevant, u1 unsure, n2 not, r3 relevant
RANKED = ['n1', 'r1', 'u1', 'r2', 'n2', 'x9', 'r3']
RELEVANT = {'r1', 'r2', 'r3', 'r4'}  # r4 was labeled but search didn't return it


def test_precision_counts_relevant_in_top_k_and_skips_unsure():
    # without ignoring: top 5 = n1 r1 u1 r2 n2 -> 2 relevant
    assert ev.precision_at(RANKED, RELEVANT, 5) == pytest.approx(2 / 5)
    # ignoring u1: top 5 = n1 r1 r2 n2 x9 -> 2 relevant
    assert ev.precision_at(RANKED, RELEVANT, 5, {'u1'}) == pytest.approx(2 / 5)
    # top 3 ignoring u1 = n1 r1 r2 -> 2/3
    assert ev.precision_at(RANKED, RELEVANT, 3, {'u1'}) == pytest.approx(2 / 3)


def test_precision_divides_by_k_even_when_fewer_results():
    assert ev.precision_at(['r1'], RELEVANT, 5) == pytest.approx(1 / 5)
    assert ev.precision_at([], RELEVANT, 5) == 0.0


def test_recall_divides_by_all_labeled_relevant():
    # r4 never returned
    assert ev.recall_at(RANKED, RELEVANT, 10, {'u1'}) == pytest.approx(3 / 4)
    assert ev.recall_at(RANKED, RELEVANT, 2, {'u1'}) == pytest.approx(1 / 4)
    assert ev.recall_at(RANKED, set(), 10) == 0.0


def test_reciprocal_rank_of_first_relevant():
    assert ev.reciprocal_rank(RANKED, RELEVANT) == pytest.approx(1 / 2)
    # unsure skipped -> r1 is first
    assert ev.reciprocal_rank(['u1', 'r1'], RELEVANT, {'u1'}) == 1.0
    assert ev.reciprocal_rank(['n1', 'n2'], RELEVANT) == 0.0


def test_overlap_is_jaccard():
    assert ev.overlap(['a', 'b', 'c'], ['b', 'c', 'd']) == pytest.approx(2 / 4)
    assert ev.overlap(['a'], ['a']) == 1.0
    assert ev.overlap([], []) == 1.0


def test_score_question_reports_unjudged_results():
    entry = {
        'relevant': ['r1', 'r2', 'r3', 'r4'],
        'not_relevant': ['n1', 'n2'],
        'unsure': ['u1'],
    }
    row = ev.score_question(RANKED, entry)
    assert row['unjudged_in_top20'] == 1  # x9 was never labeled
    assert row['hit@10'] == 1.0
    assert row['mrr'] == pytest.approx(1 / 2)
    assert row['relevant_labeled'] == 4


def test_evaluate_averages_only_questions_with_relevant_labels():
    questions = [
        {'id': 'q1', 'question': 'prices', 'type': 'topic'},
        {'id': 'q2', 'question': 'crypto', 'type': 'rare'},
        {'id': 'q3', 'question': 'value', 'type': 'paraphrase', 'paraphrase_of': 'q1'},
        {'id': 'q4', 'question': 'unlabeled', 'type': 'topic'},
    ]
    labels = {
        'q1': {'relevant': ['a', 'b'], 'not_relevant': ['c'], 'unsure': []},
        'q2': {'relevant': [], 'not_relevant': ['a', 'b', 'c'], 'unsure': []},
        'q3': {'relevant': ['b'], 'not_relevant': ['a', 'c'], 'unsure': []},
    }
    results = {
        'prices': [('a', 0.8), ('c', 0.7), ('b', 0.6)],
        'crypto': [('c', 0.31), ('a', 0.29)],
        'value': [('b', 0.75), ('a', 0.7), ('d', 0.5)],
    }
    out = ev.evaluate(questions, labels, lambda q, k: results[q])

    assert set(out['per_question']) == {'q1', 'q2', 'q3'}  # q4 has no labels: skipped
    assert out['averages']['questions_scored'] == 2  # q2 has no relevant: not averaged
    # both rank a relevant one first
    assert out['averages']['mrr'] == pytest.approx(1.0)
    assert out['averages']['precision@5'] == pytest.approx(
        (2 / 5 + 1 / 5) / 2, abs=1e-3
    )
    assert out['no_relevant_top_similarity'] == {'q2': 0.31}
    assert out['paraphrase_overlap@10'] == {
        'q3~q1': pytest.approx(2 / 4)
    }  # {a,b} vs {a,b,c,d}
    assert out['per_question']['q3']['unjudged_in_top20'] == 1  # d unlabeled
    assert 'Average over 2 questions' in ev.report(out)


def test_unsure_results_do_not_push_a_relevant_one_out_of_the_top_20():
    # q10's case: an unsure comment ranks first and a relevant one ranks 21st.
    # With the unsure one dropped, the relevant one is 20th, so it must count.
    ranked = ['train-607'] + [f'n{i}' for i in range(19)] + ['train-1142']
    entry = {
        'relevant': ['train-1142'],
        'not_relevant': [f'n{i}' for i in range(19)],
        'unsure': ['train-607'],
    }
    row = ev.score_question(ranked, entry)
    assert row['recall@20'] == 1.0
    assert row['mrr'] == pytest.approx(1 / 20)  # cut-off applied after filtering
    assert row['recall@10'] == 0.0


def test_evaluate_fetches_extra_results_to_make_up_for_unsure_ones():
    ranked = ['train-607'] + [f'n{i}' for i in range(19)] + ['train-1142', 'n99']
    requested = []

    def search(question, k):
        requested.append(k)
        return [(sid, 0.5) for sid in ranked[:k]]  # a real search returns at most k

    labels = {
        'q10': {
            'relevant': ['train-1142'],
            'not_relevant': [f'n{i}' for i in range(19)],
            'unsure': ['train-607'],
        }
    }
    out = ev.evaluate([{'id': 'q10', 'question': 'vegan?'}], labels, search)
    assert requested == [21]  # 20 + 1 unsure
    assert out['per_question']['q10']['recall@20'] == 1.0
