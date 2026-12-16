"""The labeling tool's logic, with scripted answers instead of a person."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip('yaml')

_spec = importlib.util.spec_from_file_location(
    'eval_label', Path(__file__).resolve().parent.parent / 'eval' / 'label.py'
)
assert _spec is not None and _spec.loader is not None
label = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(label)

Q = {'id': 'q01', 'type': 'topic', 'question': 'What about prices?'}
CANDIDATES = [
    {'source_id': f'train-{n}', 'body': f'Comment {n} about prices.', 'rating': 3}
    for n in range(1, 5)
]


def run(answers, labels=None, candidates=CANDIDATES, q=Q):
    """Label with scripted answers; return (result, labels, number of saves, output)."""
    labels = {} if labels is None else labels
    answers = iter(answers)
    saves, out = [], []
    result = label.label_question(
        q, candidates, labels, saves.append, lambda prompt: next(answers), out.append
    )
    return result, labels, len(saves), '\n'.join(out)


def shown_order(q=Q):
    return [
        c['source_id']
        for c in label.pending(
            CANDIDATES, label.entry_for({}, q['id'], q['question']), q['id']
        )
    ]


def test_answers_are_stored_by_verdict_and_saved_each_time():
    order = shown_order()
    result, labels, saves, _ = run(['y', 'n', '?', 'y'])
    e = labels['q01']
    assert result == 'done' and saves == 4
    assert e['question'] == 'What about prices?'
    assert e['relevant'] == sorted([order[0], order[3]])
    assert e['not_relevant'] == [order[1]] and e['unsure'] == [order[2]]


def test_resume_only_asks_about_unjudged_candidates():
    _, labels, _, _ = run(['y', 'n', 'q'])  # judge two, then quit
    result, labels, saves, out = run(['n', 'n'], labels)
    assert result == 'done' and saves == 2
    assert '2 to judge, 2 already done' in out
    assert len(label.judged(labels['q01'])) == 4


def test_undo_removes_the_last_answer_and_asks_again():
    order = shown_order()
    _, labels, _, _ = run(['y', 'b', 'n', 'n', 'n', 'n'])
    e = labels['q01']
    assert order[0] in e['not_relevant'] and e['relevant'] == []


def test_skip_and_quit_stop_without_losing_answers():
    result, labels, _, _ = run(['y', 's'])
    assert result == 'skip' and len(label.judged(labels['q01'])) == 1
    result, labels, _, _ = run(['q'], labels)
    assert result == 'quit' and len(label.judged(labels['q01'])) == 1


def test_order_is_shuffled_but_stable_per_question():
    first = shown_order()
    assert first == shown_order()  # same order on every run
    assert sorted(first) == [c['source_id'] for c in CANDIDATES]
    other = shown_order({'id': 'q99', 'question': 'x'})
    assert sorted(other) == sorted(first)


def test_unknown_keys_and_more_do_not_record_anything():
    long = [{'source_id': 'train-9', 'body': 'word ' * 400, 'rating': None}]
    result, _labels, saves, out = run(['x', 'm', 'y'], candidates=long)
    assert result == 'done' and saves == 1
    assert 'type y, n' in out and 'show all' in out and 'no rating' in out


def test_rejudging_a_comment_replaces_the_old_verdict():
    e = label.entry_for({}, 'q01', 'x')
    label.record(e, 'train-1', 'relevant')
    label.record(e, 'train-1', 'not_relevant')
    assert e['relevant'] == [] and e['not_relevant'] == ['train-1']


def test_labels_file_round_trips_atomically(tmp_path):
    path = tmp_path / 'labels.yaml'
    assert label.load_labels(path) == {}
    data = {
        'q01': {
            'question': 'What about prices?',
            'relevant': ['train-2'],
            'not_relevant': [],
            'unsure': [],
        }
    }
    label.save_labels(data, path)
    assert label.load_labels(path) == data
    assert [p.name for p in tmp_path.iterdir()] == ['labels.yaml']  # no temp file left


def test_questions_file_is_valid():
    source, questions = label.load_questions()
    ids = [q['id'] for q in questions]
    assert source == 'yelp_review_full'
    assert len(ids) == len(set(ids))
    assert all(
        q.get('paraphrase_of') in ids
        for q in questions
        if q.get('type') == 'paraphrase'
    )
