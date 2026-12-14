"""Collect Claude's answers to the eval questions, for the citation check.

For each question in eval/questions.yaml this runs Claude Code headless
(`claude -p`) with only the feedback-insights MCP tools allowed, asks for
themes with cited comment ids and verbatim quotes in a fixed JSON format,
and saves the answer together with the ids that its searches returned:

    python eval/collect_answers.py                 # all questions
    python eval/collect_answers.py --only q01 q25  # just these
    python eval/collect_answers.py --name second-run

It uses your Claude Code login (your plan's usage), not an API key. Answers
are appended to eval/answers/<name>.jsonl, one question per line, so an
interrupted run picks up where it stopped. The raw event stream of every
attempt is kept in eval/answers/raw/<name>-<id>-<attempt>.jsonl for debugging,
and each answer record names its stream in `raw_stream`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EVAL_DIR.parent
ANSWERS_DIR = EVAL_DIR / 'answers'

SERVER = 'feedback-insights'
SEARCH_TOOL = f'mcp__{SERVER}__search_feedback'
STATS_TOOL = f'mcp__{SERVER}__feedback_stats'
# The only tools Claude gets, so it can't read eval/labels.yaml or anything
# else. claude_command() makes these the only tools that exist in the run, and
# parse_stream() fails any run whose tool list says otherwise.
ALLOWED_TOOLS = frozenset({SEARCH_TOOL, STATS_TOOL})
# --json-schema adds StructuredOutput, the tool Claude hands its final answer to.
EXPECTED_TOOLS = ALLOWED_TOOLS | {'StructuredOutput'}
# Tools that may also be there and are harmless. `--tools ""` keeps
# EndConversation while MCP tools remain (CLI reference); it reads nothing.
OPTIONAL_TOOLS = frozenset({'EndConversation'})

ANSWER_SCHEMA = {
    'type': 'object',
    'properties': {
        'themes': {
            'type': 'array',
            'items': {
                'type': 'object',
                'properties': {
                    'title': {'type': 'string'},
                    'summary': {'type': 'string'},
                    'comment_ids': {'type': 'array', 'items': {'type': 'integer'}},
                    'quotes': {
                        'type': 'array',
                        'items': {
                            'type': 'object',
                            'properties': {
                                'comment_id': {'type': 'integer'},
                                'text': {'type': 'string'},
                            },
                            'required': ['comment_id', 'text'],
                        },
                    },
                },
                'required': ['title', 'summary', 'comment_ids', 'quotes'],
            },
        },
        'note': {'type': 'string'},
    },
    'required': ['themes'],
}

PROMPT = """Use the feedback-insights tools to answer this question about the customer \
feedback: {question}

Search first. Then group the relevant comments into 2-5 themes. For each theme give:
- a short title and a one- or two-sentence summary,
- comment_ids: the ids of the comments that support it (ids exactly as the tool returned them),
- quotes: one or two short quotes, each copied word for word from one comment, with that \
comment's id. Use ... for words you leave out inside a quote; don't change any other words.

Use only what the comments say. If no comments are relevant, return no themes and say so \
in note."""


# ---- reading the event stream (pure, tested) ----------------------------------------


def _blocks(event: dict) -> list:
    content = (event.get('message') or {}).get('content')
    return content if isinstance(content, list) else []


def _text_of(content) -> str:
    """The text inside a tool_result's content (a string or a list of blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return '\n'.join(b.get('text', '') for b in content if isinstance(b, dict))
    return ''


def ids_in_search_result(text: str) -> list[int]:
    """Comment ids from one search_feedback result ({"comments": [{"id": ...}]}).

    Falls back to every `"id": <number>` in the text if it isn't plain JSON.
    """
    try:
        data = json.loads(text)
    except ValueError:
        return [int(m) for m in re.findall(r'"id"\s*:\s*(\d+)', text)]
    if isinstance(data, dict) and isinstance(data.get('structuredContent'), dict):
        data = data['structuredContent']
    comments = data.get('comments', []) if isinstance(data, dict) else []
    return [int(c['id']) for c in comments if isinstance(c, dict) and 'id' in c]


def parse_stream(lines: Iterable[str]) -> dict:
    """Pull the answer, tool calls and retrieved ids out of `claude -p` stream-json."""
    tool_names: dict[str, str] = {}
    calls: list[dict] = []
    retrieved: list[int] = []
    out: dict = {'model': None, 'result': None, 'tools': None, 'version': None}
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        kind = event.get('type')
        if kind == 'system' and event.get('subtype') == 'init':
            out['model'] = event.get('model')
            out['tools'] = event.get('tools')
            out['version'] = event.get('claude_code_version')
        elif kind == 'assistant':
            for b in _blocks(event):
                if b.get('type') == 'tool_use':
                    tool_names[b.get('id')] = b.get('name')
                    calls.append({'tool': b.get('name'), 'input': b.get('input')})
        elif kind == 'user':
            for b in _blocks(event):
                if (
                    b.get('type') == 'tool_result'
                    and tool_names.get(b.get('tool_use_id')) == SEARCH_TOOL
                ):
                    for cid in ids_in_search_result(_text_of(b.get('content'))):
                        if cid not in retrieved:
                            retrieved.append(cid)
        elif kind == 'result':
            out['result'] = event
    result = out['result'] or {}
    is_error = bool(result.get('is_error')) or 'structured_output' not in result
    # A failed run always gets a non-empty message, even if Claude gave none.
    error = (
        (str(result.get('result') or '').strip() or 'no result from claude')
        if is_error
        else None
    )
    tool_problem = check_tools(out['tools'])
    if tool_problem and not is_error:  # the answer can't be trusted
        is_error, error = True, tool_problem
    return {
        'model': out['model'],
        'claude_code_version': out['version'],
        'tools': out['tools'],
        'answer': result.get('structured_output'),
        'is_error': is_error,
        'error': error,
        'cost_usd': result.get('total_cost_usd'),
        'turns': result.get('num_turns'),
        'tool_calls': calls,
        'retrieved_ids': retrieved,
    }


def check_tools(tools: list[str] | None) -> str | None:
    """None if the run had exactly the expected tools, else what was wrong."""
    if tools is None:
        return "claude didn't report its tools, so the run can't be trusted"
    extra = sorted(set(tools) - EXPECTED_TOOLS - OPTIONAL_TOOLS)
    if extra:
        return f'other tools were available: {", ".join(extra)}'
    missing = sorted(EXPECTED_TOOLS - set(tools))
    if missing:
        return f'expected tools were missing: {", ".join(missing)}'
    return None


# ---- running Claude -------------------------------------------------------------------


def claude_command(question: str, mcp_config: Path) -> list[str]:
    return [
        'claude',
        '-p',
        PROMPT.format(question=question),
        '--output-format',
        'stream-json',
        '--verbose',
        '--json-schema',
        json.dumps(ANSWER_SCHEMA),
        # Only the server in mcp_config: none from ~/.claude.json, .mcp.json or
        # plugins, whose tools (and their pre-approvals) would otherwise load.
        '--mcp-config',
        str(mcp_config),
        '--strict-mcp-config',
        # No built-in tools at all (Read, Bash, Skill, ...); MCP tools aren't affected.
        '--tools',
        '',
        # Run the two feedback tools without asking (-p can't ask).
        '--allowedTools',
        ','.join(sorted(ALLOWED_TOOLS)),
    ]


def write_mcp_config(path: Path) -> None:
    """MCP config with an absolute interpreter path, so Claude can run from an
    empty folder. The server finds the project's .env from its own location."""
    config = {
        'mcpServers': {
            SERVER: {
                'type': 'stdio',
                'command': sys.executable,
                'args': ['-m', 'feedback_insights.mcp_server'],
            },
        },
    }
    path.write_text(json.dumps(config, indent=2), encoding='utf-8')


def auth_problem(status: dict) -> str | None:
    """None if `claude auth status --json` says runs use the subscription login,
    else why not. A set ANTHROPIC_API_KEY or apiKeyHelper still reports
    authMethod 'claude.ai' but adds apiKeySource, and -p then uses the key."""
    if not status.get('loggedIn'):
        return 'Claude Code is not logged in; run `claude auth login`.'
    method, provider = status.get('authMethod'), status.get('apiProvider')
    source = status.get('apiKeySource')
    if method != 'claude.ai' or provider != 'firstParty':
        return (
            f'Claude Code would authenticate with {method} via {provider}, '
            'not your Claude subscription login.'
        )
    if source and source != 'none':
        return (
            f'Claude Code would use an API key from {source} instead of your '
            'Claude subscription login. Unset it (or its apiKeyHelper) for this run.'
        )
    return None


def check_auth(workdir: Path) -> str | None:
    """auth_problem() for how claude would run in workdir, or why it can't tell."""
    try:
        proc = subprocess.run(
            ['claude', 'auth', 'status', '--json'],
            cwd=workdir,  # the folder the runs use, so the same settings apply
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        status = json.loads(proc.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError) as err:
        return f"couldn't read `claude auth status --json`: {err}"
    if not isinstance(status, dict):
        return "couldn't read `claude auth status --json`: not a JSON object"
    return auth_problem(status)


def new_raw_path(raw_dir: Path, name: str, qid: str) -> Path:
    """A new file for one attempt's raw stream: <name>-<qid>-<n>.jsonl with the
    next free n. Creating it claims the name, so no attempt is overwritten."""
    n = 1
    while True:
        path = raw_dir / f'{name}-{qid}-{n}.jsonl'
        try:
            path.touch(exist_ok=False)
        except FileExistsError:
            n += 1
        else:
            return path


def ask_claude(
    question: str, workdir: Path, raw_path: Path, timeout: int = 300
) -> dict:
    # Claude writes its event stream straight into raw_path as it runs, so an
    # attempt that is interrupted (timeout, Ctrl-C, a killed script) keeps
    # every event it got to.
    with raw_path.open('w', encoding='utf-8') as raw:
        try:
            proc = subprocess.run(
                claude_command(question, workdir / 'mcp.json'),
                cwd=workdir,  # an empty folder: no project files, CLAUDE.md or labels in reach
                stdin=subprocess.DEVNULL,  # otherwise claude waits 3 s for piped input
                stdout=raw,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            proc = None  # run() has already killed claude
    stream = raw_path.read_text(encoding='utf-8', errors='replace')
    record = parse_stream(stream.splitlines())
    if proc is None:
        # Record a failed run so the batch goes on and a rerun retries it.
        record['answer'] = None  # an unfinished run's answer doesn't count
        record['is_error'] = True
        record['error'] = f'claude timed out after {timeout} s'
        return record
    if proc.returncode != 0:
        # Any nonzero exit fails the attempt, so done_ids() doesn't count it and
        # a rerun asks again. An answer it gave stays in the record for diagnosis.
        record['is_error'] = True
        output = (proc.stderr or stream).strip()
        record['error'] = (
            f'claude exited with code {proc.returncode}: {output[-500:]}'
            if output
            else f'claude exited with code {proc.returncode} and printed nothing'
        )
    return record


# ---- the answers file -------------------------------------------------------------


def read_records(text: str) -> tuple[list[dict], str]:
    """The records in a JSONL answers file, and its incomplete last line ('' if none).

    Each record is written together with its newline, so only a last line
    without a newline can be a write that was cut off. Any other line that
    isn't valid JSON raises ValueError, naming the line: that is damage this
    script didn't cause, so it shouldn't guess.
    """
    lines = text.split('\n')
    tail = lines.pop()  # '' when the text ends with a newline
    records = []
    for number, line in enumerate(lines, start=1):
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as err:
                raise ValueError(f'line {number} is not valid JSON: {err}') from err
    if tail.strip():
        try:
            records.append(json.loads(tail))  # complete, only missing its newline
        except json.JSONDecodeError:
            return records, tail
    return records, ''


def repair_tail(path: Path) -> str:
    """Make the answers file safe to append to again.

    A last record whose write was cut off is removed (the records before it
    stay), and a complete last record without a newline gets one. Returns the
    removed text, '' if nothing was removed.
    """
    if not path.exists():
        return ''
    data = path.read_bytes()
    if not data or data.endswith(b'\n'):
        return ''
    cut = data.rfind(b'\n') + 1
    tail = data[cut:]
    try:
        json.loads(tail)
    except ValueError:  # bad JSON, or bytes cut inside a UTF-8 character
        with path.open('r+b') as f:
            f.truncate(cut)
        return tail.decode('utf-8', errors='replace')
    with path.open('ab') as f:
        f.write(b'\n')
    return ''


@contextlib.contextmanager
def run_lock(out_path: Path):
    """Hold an exclusive lock on <name>.lock for the whole run, or exit if
    another collector holds it. Two writers would otherwise race: one's
    repair_tail() could truncate a record the other is still appending.
    The OS drops the lock when the process ends, so a crash leaves none."""
    lock_path = out_path.with_suffix('.lock')
    with lock_path.open('a+b') as f:
        try:
            if sys.platform == 'win32':
                import msvcrt

                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit(
                f'Not collecting answers: another collector is writing '
                f'{out_path.name} (lock {lock_path.name}). Use a different --name.'
            )
        yield


def done_ids(path: Path) -> set[str]:
    """Questions that already have a successful answer. Failed runs don't count,
    so running again retries them (the checker uses the newest record)."""
    if not path.exists():
        return set()
    try:
        records, _tail = read_records(path.read_text(encoding='utf-8'))
    except ValueError as err:
        raise ValueError(f'{path}: {err}') from err
    latest = {r['id']: r for r in records}
    return {qid for qid, r in latest.items() if not r.get('is_error')}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--only', nargs='+', metavar='ID', help='only these question ids'
    )
    parser.add_argument(
        '--name', default='answers', help='output file eval/answers/<name>.jsonl'
    )
    args = parser.parse_args(argv)

    sys.path.insert(0, str(EVAL_DIR))
    from label import load_questions

    _source, questions = load_questions()
    if args.only:
        questions = [q for q in questions if q['id'] in args.only]

    out_path = ANSWERS_DIR / f'{args.name}.jsonl'
    raw_dir = ANSWERS_DIR / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(out_path):
        _collect(questions, out_path, raw_dir, args.name)


def _collect(questions: list[dict], out_path: Path, raw_dir: Path, name: str) -> None:
    """Repair, then append answers to out_path. Call only under run_lock()."""
    if repair_tail(out_path):
        print(
            f'Removed an incomplete last record from {out_path.name} '
            '(an interrupted write); its question is asked again.'
        )
    already = done_ids(out_path)

    with tempfile.TemporaryDirectory(prefix='feedback-eval-') as tmp:
        workdir = Path(tmp)
        write_mcp_config(workdir / 'mcp.json')
        problem = check_auth(workdir)
        if problem:
            sys.exit(f'Not collecting answers: {problem}')
        for q in questions:
            if q['id'] in already:
                continue
            print(f'{q["id"]}: {q["question"]} ...', end=' ', flush=True)
            raw_path = new_raw_path(raw_dir, name, q['id'])
            record = ask_claude(q['question'], workdir, raw_path)
            record = {
                'id': q['id'],
                'question': q['question'],
                **record,
                'raw_stream': raw_path.relative_to(PROJECT_DIR).as_posix(),
            }
            with out_path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(record) + '\n')
            themes = len((record['answer'] or {}).get('themes', []))
            print(
                'ERROR: ' + str(record['error'])[:120]
                if record['is_error']
                else f'{themes} themes'
            )

    print(
        f'\nSaved to {out_path.relative_to(PROJECT_DIR)}. Next: python eval/check_citations.py --name {name}'
    )


if __name__ == '__main__':
    main()
