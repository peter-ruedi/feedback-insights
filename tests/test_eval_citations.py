"""Citation eval: reading Claude Code's event stream, and checking quotes and ids."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

EVAL_DIR = Path(__file__).resolve().parent.parent / 'eval'


def _load(name):
    spec = importlib.util.spec_from_file_location(
        f'eval_{name}', EVAL_DIR / f'{name}.py'
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


collect = _load('collect_answers')
check = _load('check_citations')

BODY = 'Make sure to get in the face of the wait staff or count on being ignored. Food was “fine” — nothing more.'


# ---- quote matching ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ('quote', 'expected'),
    [
        ('count on being ignored', 'exact'),
        ('"Make sure to get in the face of the wait staff"', 'exact'),
        ('Count on being ignored', 'normalized'),  # capital first letter
        ('Food was "fine" - nothing more', 'normalized'),  # straight quotes, plain dash
        (
            'Make sure to get in the face ... being ignored',
            'normalized',
        ),  # words left out
        (
            'Make sure to get … being ignored.',
            'normalized',
        ),  # unicode ellipsis, trailing dot
        ('count  on   being\nignored', 'normalized'),  # spacing
        ('count on being totally ignored', 'missing'),  # an added word
        ('being ignored ... Make sure', 'missing'),  # pieces in the wrong order
        ('The food was great', 'missing'),
        ('', 'missing'),
        ('“count on being ignored”', 'exact'),  # curly enclosing pair removed
        ('"count on being ignored', 'missing'),  # unmatched edge quote is kept
        ('Food was “fine', 'exact'),  # unmatched quote that is in the comment
        ('Food was "fine', 'normalized'),
    ],
)
def test_quote_in_comment(quote, expected):
    assert check.quote_in_comment(quote, BODY) == expected


# The Yelp data stores quotation marks inside a review as \" (a backslash and a quote).
ESCAPED = r'No greeting, no \"how can I help you\"....and when you ask it bothers them.'


@pytest.mark.parametrize(
    ('quote', 'expected'),
    [
        ('no "how can I help you"....and when you ask', 'normalized'),
        ('no “how can I help you”....and when you ask', 'normalized'),  # curly
        (r'no \"how can I help you\"', 'exact'),  # quoted with the backslashes
        ('no "how can I help me"', 'missing'),  # still has to be the same words
    ],
)
def test_escaped_quotation_marks_in_the_data(quote, expected):
    assert check.quote_in_comment(quote, ESCAPED) == expected


# ---- reading the stream -------------------------------------------------------------------


def _event(kind, **fields):
    return json.dumps({'type': kind, **fields})


SEARCH_RESULT = json.dumps(
    {'question': 'q', 'comments': [{'id': 7, 'text': 'a'}, {'id': 9, 'text': 'b'}]}
)
STREAM = [
    _event(
        'system',
        subtype='init',
        model='claude-test',
        tools=['StructuredOutput', collect.STATS_TOOL, collect.SEARCH_TOOL],
    ),
    _event(
        'assistant',
        message={
            'content': [
                {'type': 'text', 'text': 'Searching'},
                {
                    'type': 'tool_use',
                    'id': 't1',
                    'name': collect.SEARCH_TOOL,
                    'input': {'question': 'q'},
                },
            ],
        },
    ),
    _event(
        'user',
        message={
            'content': [
                {
                    'type': 'tool_result',
                    'tool_use_id': 't1',
                    'content': [{'type': 'text', 'text': SEARCH_RESULT}],
                }
            ]
        },
    ),
    _event(
        'assistant',
        message={
            'content': [
                {
                    'type': 'tool_use',
                    'id': 't2',
                    'name': collect.STATS_TOOL,
                    'input': {},
                }
            ]
        },
    ),
    _event(
        'user',
        message={
            'content': [
                {
                    'type': 'tool_result',
                    'tool_use_id': 't2',
                    'content': '{"total_comments": 3, "id": 99}',
                }
            ]
        },
    ),
    'not json at all',
    '',
    _event(
        'result',
        structured_output={
            'themes': [{'title': 't', 'summary': 's', 'comment_ids': [7], 'quotes': []}]
        },
        total_cost_usd=0.01,
        num_turns=3,
    ),
]


def test_parse_stream_collects_answer_calls_and_retrieved_ids():
    out = collect.parse_stream(STREAM)
    assert out['model'] == 'claude-test'
    assert out['answer']['themes'][0]['comment_ids'] == [7]
    assert out['is_error'] is False and out['error'] is None
    assert [c['tool'] for c in out['tool_calls']] == [
        collect.SEARCH_TOOL,
        collect.STATS_TOOL,
    ]
    assert out['retrieved_ids'] == [
        7,
        9,
    ]  # only from search results, not the stats result
    assert out['cost_usd'] == 0.01 and out['turns'] == 3


def test_parse_stream_marks_a_run_without_structured_output_as_failed():
    out = collect.parse_stream(
        [_event('result', result='I could not do that', is_error=False)]
    )
    assert out['is_error'] is True and out['answer'] is None
    assert out['error'] == 'I could not do that'
    assert collect.parse_stream([])['is_error'] is True


def test_search_result_ids_from_plain_json_wrapped_json_or_text():
    assert collect.ids_in_search_result(SEARCH_RESULT) == [7, 9]
    wrapped = json.dumps({'structuredContent': json.loads(SEARCH_RESULT)})
    assert collect.ids_in_search_result(wrapped) == [7, 9]
    assert collect.ids_in_search_result('Results: {"id": 4, ...} {"id": 5, ...}') == [
        4,
        5,
    ]


def test_claude_command_allows_only_the_feedback_tools():
    cmd = collect.claude_command('What about prices?', Path('/tmp/mcp.json'))
    assert cmd[:2] == ['claude', '-p'] and 'What about prices?' in cmd[2]
    assert set(cmd[cmd.index('--allowedTools') + 1].split(',')) == {
        collect.SEARCH_TOOL,
        collect.STATS_TOOL,
    }
    assert '--strict-mcp-config' in cmd  # no MCP servers from the user's own config
    assert cmd[cmd.index('--tools') + 1] == ''  # no built-in tools such as Read
    assert json.loads(cmd[cmd.index('--json-schema') + 1])['required'] == ['themes']
    assert (
        '--bare' not in cmd
    )  # bare mode would need an API key instead of the subscription login


# ---- checking answers ------------------------------------------------------------------------


def _record(themes, retrieved, **extra):
    return {
        'id': 'q1',
        'question': 'q?',
        'answer': {'themes': themes},
        'retrieved_ids': retrieved,
        'is_error': False,
        **extra,
    }


BODIES = {7: BODY, 9: 'Prices are fair.', 11: 'Never searched for this one.'}


def test_clean_answer_has_no_problems():
    theme = {
        'title': 't',
        'summary': 's',
        'comment_ids': [7, 9],
        'quotes': [{'comment_id': 7, 'text': 'count on being ignored'}],
    }
    result = check.check_answer(_record([theme], [7, 9, 10]), BODIES)
    assert result['problems'] == []
    assert (
        result['cited'] == 2
        and result['cited_existing'] == 2
        and result['cited_retrieved'] == 2
    )
    assert result['quotes'] == {'exact': 1, 'normalized': 0, 'missing': 0}


def test_flags_unknown_ids_unretrieved_ids_and_invented_quotes():
    theme = {
        'title': 't',
        'summary': 's',
        'comment_ids': [7, 404, 11],
        'quotes': [
            {'comment_id': 7, 'text': 'the staff were wonderful'},  # not in comment 7
            {
                'comment_id': 9,
                'text': 'Prices are fair',
            },  # real, but 9 never cited in comment_ids
        ],
    }
    result = check.check_answer(_record([theme], [7, 9]), BODIES)
    problems = ' | '.join(result['problems'])
    assert 'id 404 is not a comment' in problems
    assert 'id 11 was cited but never returned' in problems
    assert 'quote not found in comment 7' in problems
    assert result['quotes'] == {'exact': 1, 'normalized': 0, 'missing': 1}
    assert result['cited'] == 4  # 7, 404, 11 from comment_ids + 9 from a quote


def test_summary_and_report_count_failed_runs_separately():
    good = check.check_answer(
        _record(
            [
                {
                    'title': 't',
                    'summary': 's',
                    'comment_ids': [9],
                    'quotes': [{'comment_id': 9, 'text': 'prices are fair'}],
                }
            ],
            [9],
        ),
        BODIES,
    )
    failed = check.check_answer(
        {
            'id': 'q2',
            'question': 'x?',
            'answer': None,
            'is_error': True,
            'error': 'timeout',
        },
        BODIES,
    )
    summary = check.summarize([good, failed])
    assert summary['answers'] == 2 and summary['failed_runs'] == 1
    assert (
        summary['quotes'] == 1
        and summary['quotes_normalized'] == 1
        and summary['quote_accuracy'] == 1.0
    )
    text = check.report([good, failed], summary)
    assert (
        'quotes found:            1/1' in text
        and 'Runs that failed' in text
        and 'timeout' in text
    )


def test_check_all_looks_up_every_cited_id_once():
    asked = []

    def lookup(ids):
        asked.append(ids)
        return {i: BODIES[i] for i in ids if i in BODIES}

    records = [
        _record(
            [
                {
                    'title': 't',
                    'summary': 's',
                    'comment_ids': [9, 7],
                    'quotes': [{'comment_id': 7, 'text': 'x'}],
                }
            ],
            [7, 9],
        ),
        _record(
            [{'title': 't', 'summary': 's', 'comment_ids': [9], 'quotes': []}], [9]
        ),
    ]
    checks = check.check_all(records, lookup)
    assert asked == [[7, 9]]
    assert len(checks) == 2


def test_failed_runs_are_retried_and_the_newest_record_wins(tmp_path):
    path = tmp_path / 'answers.jsonl'
    lines = [
        json.dumps({'id': 'q01', 'is_error': False}),
        json.dumps({'id': 'q11', 'is_error': True, 'error': 'overloaded'}),
    ]
    path.write_text('\n'.join(lines) + '\n')
    assert collect.done_ids(path) == {'q01'}  # q11 failed: a rerun retries it

    lines.append(json.dumps({'id': 'q11', 'is_error': False}))
    path.write_text('\n'.join(lines) + '\n')
    assert collect.done_ids(path) == {'q01', 'q11'}
    newest = check.latest_records([json.loads(line) for line in lines])
    assert [(r['id'], r['is_error']) for r in newest] == [
        ('q01', False),
        ('q11', False),
    ]


@pytest.mark.parametrize(
    ('quote', 'expected'),
    [
        ('Prices are fair', 'missing'),  # ends inside "fairly": a changed word
        ('prices are fair', 'missing'),  # same, on the normalized path
        ('Prices are fairly', 'exact'),
        ('prices are fairly high', 'normalized'),
        ('rices are fairly', 'missing'),  # starts inside "Prices"
        ('Prices ... high', 'normalized'),  # complete-word pieces, in order
        ('Prices are fair ... high', 'missing'),  # a piece ends inside "fairly"
        ('Pri ... high', 'missing'),  # a piece that is part of a word
        ('fairly high.', 'exact'),  # trailing punctuation is fine
    ],
)
def test_quotes_must_match_complete_words(quote, expected):
    assert check.quote_in_comment(quote, 'Prices are fairly high.') == expected


@pytest.mark.parametrize(
    ('quote', 'body', 'expected'),
    [
        ('Great!', 'Great?', 'missing'),  # changed punctuation, exact path fails first
        ('great!', 'Great?', 'missing'),  # same on the normalized path
        (
            'Great ... lunch!',
            'Great place. Average lunch?',
            'missing',
        ),  # in a piece after "..."
        ('great!', 'Great!', 'normalized'),  # only the case differs
        ('Great ... lunch?', 'Great place. Average lunch?', 'normalized'),
        (
            'Average lunch.',
            'Great place. Average lunch.',
            'exact',
        ),  # a trailing period still matches
        ('Great ... !', 'Great place?', 'missing'),  # a '!' piece must appear
        ('Great ... !', 'Great place!', 'normalized'),  # and it does here
        ('! ... Great', 'Great place!', 'missing'),  # pieces must be in order
        ('...', 'Great place!', 'missing'),  # no pieces at all
        ('! ... ?', 'Wow! Really?', 'missing'),  # punctuation alone cites nothing
        ('!', 'Great!', 'missing'),  # even when it's in the comment word for word
        ('...', 'Wait... what?', 'missing'),  # same for a literal "..."
        ('"!"', 'Great!', 'missing'),  # and inside quotation marks
        ('Great!', 'Great!', 'exact'),  # a quote with a word still matches exactly
    ],
)
def test_punctuation_in_a_quote_must_match(quote, body, expected):
    assert check.quote_in_comment(quote, body) == expected


def test_main_reports_only_the_newest_attempt_per_question(
    tmp_path, monkeypatch, capsys
):
    theme = {
        'title': 't',
        'summary': 's',
        'comment_ids': [9],
        'quotes': [{'comment_id': 9, 'text': 'Prices are fair.'}],
    }
    good = {
        'question': 'q?',
        'answer': {'themes': [theme]},
        'retrieved_ids': [9],
        'is_error': False,
    }
    lines = [
        {'id': 'q01', **good},
        {
            'id': 'q11',
            'question': 'kids?',
            'answer': None,
            'is_error': True,
            'error': 'overloaded',
        },
        {'id': 'q11', **good},  # the retry succeeded
        {'id': 'q01', **good},  # q01 collected twice: must not double the totals
    ]
    (tmp_path / 'run.jsonl').write_text('\n'.join(json.dumps(r) for r in lines) + '\n')
    monkeypatch.setattr(check, 'ANSWERS_DIR', tmp_path)
    monkeypatch.setattr(check, 'RESULTS_DIR', tmp_path / 'results')
    monkeypatch.setattr(check, 'fetch_bodies', lambda ids: {9: 'Prices are fair.'})

    check.main(['--name', 'run', '--save'])

    out = capsys.readouterr().out
    assert '2 answers (0 failed runs), 2 cited comment ids, 2 quotes' in out
    assert 'Runs that failed' not in out and 'overloaded' not in out
    saved = json.loads(
        next((tmp_path / 'results').glob('*-citations-run.json')).read_text()
    )
    assert saved['summary']['answers'] == 2 and saved['summary']['quotes'] == 2
    assert [a['id'] for a in saved['answers']] == ['q11', 'q01']


@pytest.mark.parametrize('error', [None, '', 'missing'])
def test_failed_run_counts_as_failed_whatever_its_error_message(error):
    record = {'id': 'q11', 'question': 'kids?', 'answer': None, 'is_error': True}
    if error != 'missing':
        record['error'] = error
    result = check.check_answer(record, BODIES)
    assert result['failed'] is True and result['error'] == 'failed (no error message)'
    summary = check.summarize([result])
    assert summary['failed_runs'] == 1 and summary['answers_without_problems'] == 0
    text = check.report([result], summary)
    assert 'Runs that failed' in text and 'q11' in text


def test_parse_stream_gives_a_failed_run_with_an_answer_a_message():
    out = collect.parse_stream(
        [_event('result', is_error=True, result='', structured_output={'themes': []})],
    )
    assert out['is_error'] is True and out['error'] == 'no result from claude'


def test_ask_claude_names_a_silent_crash(tmp_path, monkeypatch):
    class Silent:
        returncode, stdout, stderr = 1, '', ''

    monkeypatch.setattr(collect.subprocess, 'run', lambda *a, **k: Silent())
    record = collect.ask_claude('q?', tmp_path, tmp_path / 'raw.jsonl')
    assert record['is_error'] is True
    assert record['error'] == 'claude exited with code 1 and printed nothing'


def test_ask_claude_fails_a_nonzero_exit_even_with_an_answer(tmp_path, monkeypatch):
    answer = {'themes': []}

    def fake_run(*_a, stdout, **_k):
        stdout.write(json.dumps({'type': 'result', 'structured_output': answer}) + '\n')

        class Crashed:
            returncode, stderr = 2, 'boom'

        return Crashed()

    monkeypatch.setattr(collect.subprocess, 'run', fake_run)
    record = collect.ask_claude('q?', tmp_path, tmp_path / 'raw.jsonl')
    assert record['is_error'] is True
    assert record['answer'] == answer  # kept for diagnosis
    assert record['error'] == 'claude exited with code 2: boom'


# ---- an interrupted write ---------------------------------------------------------------

Q01 = json.dumps({'id': 'q01', 'is_error': False})
Q02 = json.dumps({'id': 'q02', 'is_error': False})


def test_an_incomplete_last_record_is_cut_off_and_its_question_retried(tmp_path):
    path = tmp_path / 'answers.jsonl'
    path.write_text(f'{Q01}\n{Q02}\n{{"id": "q03", "answ', encoding='utf-8')

    assert collect.repair_tail(path) == '{"id": "q03", "answ'
    assert path.read_text(encoding='utf-8') == f'{Q01}\n{Q02}\n'  # earlier records kept
    assert collect.done_ids(path) == {'q01', 'q02'}  # q03 gets asked again

    with path.open('a', encoding='utf-8') as f:  # what the retry appends
        f.write(json.dumps({'id': 'q03', 'is_error': False}) + '\n')
    records, tail = collect.read_records(path.read_text(encoding='utf-8'))
    assert [r['id'] for r in records] == ['q01', 'q02', 'q03']
    assert tail == ''


def test_a_write_cut_inside_a_utf8_character_is_cut_off(tmp_path):
    path = tmp_path / 'answers.jsonl'
    path.write_bytes(f'{Q01}\n{{"text": "caf'.encode() + 'é'.encode()[:1])
    assert collect.repair_tail(path)
    assert path.read_text(encoding='utf-8') == f'{Q01}\n'


def test_a_complete_last_record_without_newline_is_kept(tmp_path):
    path = tmp_path / 'answers.jsonl'
    path.write_text(f'{Q01}\n{Q02}', encoding='utf-8')
    assert collect.repair_tail(path) == ''
    assert path.read_text(encoding='utf-8') == f'{Q01}\n{Q02}\n'  # safe to append
    assert collect.done_ids(path) == {'q01', 'q02'}


@pytest.mark.parametrize('text', ['', f'{Q01}\n', f'{Q01}\n{Q02}\n'])
def test_a_complete_file_is_left_alone(tmp_path, text):
    path = tmp_path / 'answers.jsonl'
    path.write_text(text, encoding='utf-8')
    assert collect.repair_tail(path) == ''
    assert path.read_text(encoding='utf-8') == text


def test_a_bad_line_before_the_end_is_an_error_not_a_guess(tmp_path):
    path = tmp_path / 'answers.jsonl'
    path.write_text(f'{Q01}\n{{"id": "q0\n{Q02}\n', encoding='utf-8')
    assert collect.repair_tail(path) == ''  # not a cut-off write: left alone
    with pytest.raises(ValueError, match='line 2'):
        collect.done_ids(path)


def test_checker_skips_an_incomplete_last_record(tmp_path, monkeypatch, capsys):
    answers = tmp_path / 'answers'
    answers.mkdir()
    record = {
        'id': 'q01',
        'question': 'Q?',
        'answer': {'themes': []},
        'is_error': False,
    }
    (answers / 'trial.jsonl').write_text(
        json.dumps(record) + '\n{"id": "q02", "answ', encoding='utf-8'
    )
    monkeypatch.setattr(check, 'ANSWERS_DIR', answers)
    seen = []
    monkeypatch.setattr(
        check, 'check_all', lambda records, fetch: seen.extend(records) or []
    )
    monkeypatch.setattr(check, 'summarize', lambda checks: {})
    monkeypatch.setattr(check, 'report', lambda checks, summary: 'report')

    check.main(['--name', 'trial'])

    assert [r['id'] for r in seen] == ['q01']
    assert 'incomplete last record' in capsys.readouterr().err


# ---- only the feedback tools ------------------------------------------------------------


@pytest.mark.parametrize(
    ('tools', 'problem'),
    [
        (None, "didn't report its tools"),
        (['mcp__userfiles__read_text_file'], 'mcp__userfiles__read_text_file'),
        (['Read'], 'other tools were available: Read'),
        ([], 'expected tools were missing: mcp__feedback-insights__feedback_stats'),
        (['EndConversation', 'Read'], 'other tools were available: Read'),
    ],
)
def test_a_run_with_other_tools_fails_even_with_an_answer(tools, problem):
    init = {'subtype': 'init', 'model': 'claude-test'}
    if tools is not None:
        init['tools'] = sorted(collect.EXPECTED_TOOLS) + tools
        if not tools:  # one feedback tool missing
            init['tools'] = ['StructuredOutput', collect.SEARCH_TOOL]
    stream = [_event('system', **init), *STREAM[1:]]
    out = collect.parse_stream(stream)
    assert out['is_error'] is True
    assert problem in out['error']


# ---- raw streams --------------------------------------------------------------------------


def test_each_attempt_gets_its_own_raw_stream_file(tmp_path):
    first = collect.new_raw_path(tmp_path, 'baseline', 'q11')
    first.write_text('failed run\n', encoding='utf-8')
    second = collect.new_raw_path(tmp_path, 'baseline', 'q11')  # the retry

    assert (first.name, second.name) == ('baseline-q11-1.jsonl', 'baseline-q11-2.jsonl')
    assert first.read_text(encoding='utf-8') == 'failed run\n'  # not overwritten
    assert (
        collect.new_raw_path(tmp_path, 'baseline', 'q12').name == 'baseline-q12-1.jsonl'
    )
    assert collect.new_raw_path(tmp_path, 'trial', 'q11').name == 'trial-q11-1.jsonl'


def test_a_retry_keeps_both_streams_and_each_record_names_its_own(
    tmp_path, monkeypatch
):
    import types

    label = types.ModuleType('label')
    label.load_questions = lambda: ('yelp', [{'id': 'q11', 'question': 'Kids?'}])
    monkeypatch.setitem(sys.modules, 'label', label)
    monkeypatch.setattr(collect, 'PROJECT_DIR', tmp_path)
    monkeypatch.setattr(collect, 'ANSWERS_DIR', tmp_path / 'eval' / 'answers')
    runs = iter([(True, 'overloaded'), (False, None)])

    def fake_ask(question, workdir, raw_path, timeout=300):
        is_error, error = next(runs)
        raw_path.write_text(f'stream for error={error}\n', encoding='utf-8')
        return {
            'answer': None if is_error else {'themes': []},
            'is_error': is_error,
            'error': error,
        }

    monkeypatch.setattr(collect, 'ask_claude', fake_ask)
    monkeypatch.setattr(collect, 'check_auth', lambda workdir: None)  # no claude needed
    collect.main(['--name', 'baseline'])  # fails
    collect.main(['--name', 'baseline'])  # retried

    lines = (tmp_path / 'eval' / 'answers' / 'baseline.jsonl').read_text().splitlines()
    streams = [json.loads(line)['raw_stream'] for line in lines]
    assert streams == [
        'eval/answers/raw/baseline-q11-1.jsonl',
        'eval/answers/raw/baseline-q11-2.jsonl',
    ]
    assert 'overloaded' in (tmp_path / streams[0]).read_text()  # first attempt kept


@pytest.mark.parametrize('partial', [STREAM[0] + '\n', ''])
def test_a_timeout_is_a_failed_run_with_its_partial_stream_kept(
    tmp_path, monkeypatch, partial
):
    def timed_out(cmd, timeout, **kwargs):
        kwargs['stdout'].write(partial)  # what claude printed before it was killed
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(collect.subprocess, 'run', timed_out)
    raw = tmp_path / 'raw.jsonl'

    record = collect.ask_claude('Kids?', tmp_path, raw, timeout=5)

    assert record['is_error'] is True and record['answer'] is None
    assert record['error'] == 'claude timed out after 5 s'
    assert raw.read_text(encoding='utf-8') == partial


def test_a_timeout_does_not_stop_the_batch(tmp_path, monkeypatch):
    import types

    label = types.ModuleType('label')
    label.load_questions = lambda: (
        'yelp',
        [{'id': 'q01', 'question': 'Slow?'}, {'id': 'q02', 'question': 'Fast?'}],
    )
    monkeypatch.setitem(sys.modules, 'label', label)
    monkeypatch.setattr(collect, 'PROJECT_DIR', tmp_path)
    monkeypatch.setattr(collect, 'ANSWERS_DIR', tmp_path / 'eval' / 'answers')
    full = '\n'.join(STREAM) + '\n'
    results = iter([(STREAM[0], True), (full, False)])

    def fake_run(cmd, **kwargs):
        output, times_out = next(results)
        kwargs['stdout'].write(output)  # claude writes into the raw stream file
        if times_out:
            raise subprocess.TimeoutExpired(cmd, 300)
        return subprocess.CompletedProcess(cmd, 0, stdout=None, stderr='')

    monkeypatch.setattr(collect.subprocess, 'run', fake_run)
    monkeypatch.setattr(collect, 'check_auth', lambda workdir: None)
    collect.main(['--name', 'baseline'])

    path = tmp_path / 'eval' / 'answers' / 'baseline.jsonl'
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r['id'], r['is_error']) for r in records] == [
        ('q01', True),
        ('q02', False),
    ]
    assert collect.done_ids(path) == {'q02'}  # a rerun retries q01


SUBSCRIPTION = {
    'loggedIn': True,
    'authMethod': 'claude.ai',
    'apiProvider': 'firstParty',
}


@pytest.mark.parametrize(
    'extra, ok',
    [
        ({}, True),
        ({'apiKeySource': 'none'}, True),
        ({'apiKeySource': 'ANTHROPIC_API_KEY'}, False),  # authMethod stays claude.ai
        ({'apiKeySource': 'apiKeyHelper'}, False),
        ({'authMethod': 'oauth_token'}, False),  # ANTHROPIC_AUTH_TOKEN
        ({'authMethod': 'third_party', 'apiProvider': 'bedrock'}, False),
        ({'loggedIn': False}, False),
    ],
)
def test_auth_problem_accepts_only_the_subscription_login(extra, ok):
    problem = collect.auth_problem({**SUBSCRIPTION, **extra})
    assert (problem is None) is ok


def test_main_stops_before_asking_when_an_api_key_would_be_used(tmp_path, monkeypatch):
    import types

    label = types.ModuleType('label')
    label.load_questions = lambda: ('yelp', [{'id': 'q01', 'question': 'Slow?'}])
    monkeypatch.setitem(sys.modules, 'label', label)
    monkeypatch.setattr(collect, 'PROJECT_DIR', tmp_path)
    monkeypatch.setattr(collect, 'ANSWERS_DIR', tmp_path / 'eval' / 'answers')
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        status = {**SUBSCRIPTION, 'apiKeySource': 'ANTHROPIC_API_KEY'}
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(status), stderr='')

    monkeypatch.setattr(collect.subprocess, 'run', fake_run)
    with pytest.raises(SystemExit) as exc:
        collect.main(['--name', 'baseline'])

    assert 'ANTHROPIC_API_KEY' in str(exc.value.code)
    assert calls == [['claude', 'auth', 'status', '--json']]  # no claude -p run
    assert not (tmp_path / 'eval' / 'answers' / 'baseline.jsonl').exists()


def test_end_conversation_is_allowed_but_not_required():
    tools = sorted(collect.EXPECTED_TOOLS)
    assert collect.check_tools(tools) is None
    assert collect.check_tools([*tools, 'EndConversation']) is None


def test_the_run_records_its_claude_code_version_and_tools():
    init = _event(
        'system',
        subtype='init',
        model='claude-test',
        claude_code_version='2.1.346',
        tools=sorted(collect.EXPECTED_TOOLS),
    )
    out = collect.parse_stream([init, *STREAM[1:]])
    assert out['claude_code_version'] == '2.1.346'
    assert out['tools'] == sorted(collect.EXPECTED_TOOLS)
    assert out['is_error'] is False


def test_a_second_collector_on_the_same_name_is_refused(tmp_path):
    out = tmp_path / 'run.jsonl'
    out.write_text('{"id": "q01", "is_err', encoding='utf-8')  # another run mid-write
    with (
        collect.run_lock(out),
        pytest.raises(SystemExit, match='another collector'),
        collect.run_lock(out),
    ):
        collect.repair_tail(out)
    assert out.read_text(encoding='utf-8') == '{"id": "q01", "is_err'
    with collect.run_lock(out):  # released once the first run is done
        pass
