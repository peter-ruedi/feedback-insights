"""setup.clean_bodies: stored text is brought in line with the raw CSV, once."""

import os

import pytest

from setup import clean_bodies
from setup.ingest import clean_text

RAW = {
    '1': r'the \"elegant\" dining room',
    '2': r'Please open C:\\new before continuing.',  # a real backslash
    '3': r'stuffed jalape\u00f1os',
}
FRESH = {sid: clean_text(text) for sid, text in RAW.items()}


def test_lists_only_comments_whose_text_differs_from_the_csv():
    stored = [
        (11, '1', r'the \"elegant\" dining room'),  # stored before the fix
        (12, '2', r'Please open C:\new before continuing.'),  # already right
        (13, '3', 'stuffed jalapeños'),  # already right
        (14, '99', r'not in the CSV \"at all\"'),  # left alone
    ]
    assert clean_bodies.changes(stored, FRESH) == [
        (11, r'the \"elegant\" dining room', 'the "elegant" dining room'),
    ]


def test_a_real_backslash_is_never_decoded_again():
    stored = [(12, '2', r'Please open C:\new before continuing.')]
    assert clean_bodies.changes(stored, FRESH) == []  # not "C: ew"


def test_text_from_an_older_cleaning_is_corrected_from_the_csv():
    # The old cleaning turned the "\n" in "C:\\new" into a space.
    stored = [(12, '2', r'Please open C:\ ew before continuing.')]
    assert clean_bodies.changes(stored, FRESH) == [
        (12, r'Please open C:\ ew before continuing.', FRESH['2'])
    ]


class FakeCursor:
    """Matches an UPDATE only for ids whose body is still `current`."""

    def __init__(self, current):
        self.current, self.params = current, []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params):
        _new, cid, old = params
        self.params.append(params)
        self.rowcount = int(self.current.get(cid) == old)


def test_update_checks_the_body_it_read_and_reports_skips():
    cur = FakeCursor({11: 'old one', 12: 'changed meanwhile'})
    conn = type('Conn', (), {'cursor': lambda self: cur})()
    found = [(11, 'old one', 'new one'), (12, 'old two', 'new two')]

    assert clean_bodies.update_bodies(conn, found) == [12]
    assert cur.params == [('new one', 11, 'old one'), ('new two', 12, 'old two')]


# ---- against a real database ------------------------------------------------------------

URL = os.environ.get('TEST_DATABASE_URL')
needs_db = pytest.mark.skipif(not URL, reason='TEST_DATABASE_URL not set')


@pytest.fixture
def conn():
    import psycopg

    with psycopg.connect(URL) as c:
        # A temp table named `comments` shadows the real one for this session only.
        c.execute(
            'CREATE TEMP TABLE comments (id BIGINT PRIMARY KEY, source TEXT, '
            'source_id TEXT, body TEXT, embedding TEXT)'
        )
        c.cursor().executemany(
            'INSERT INTO comments VALUES (%s, %s, %s, %s, %s)',
            [
                (11, 'yelp', '1', RAW['1'], 'old vector'),
                (12, 'yelp', '2', FRESH['2'], 'kept vector'),
                (13, 'other', '1', RAW['1'], 'other source'),
            ],
        )
        yield c
        c.rollback()


@needs_db
def test_running_twice_changes_only_the_legacy_row_once(conn):
    for _ in range(2):
        found = clean_bodies.changes(clean_bodies.stored_bodies(conn, 'yelp'), FRESH)
        clean_bodies.update_bodies(conn, found)
    rows = conn.execute(
        'SELECT id, body, embedding FROM comments ORDER BY id'
    ).fetchall()
    assert rows == [
        (11, 'the "elegant" dining room', None),  # cleaned, to be re-embedded
        (12, r'Please open C:\new before continuing.', 'kept vector'),  # untouched
        (13, RAW['1'], 'other source'),  # another dataset: untouched
    ]


@needs_db
def test_a_body_changed_since_it_was_read_is_not_overwritten(conn):
    found = clean_bodies.changes(clean_bodies.stored_bodies(conn, 'yelp'), FRESH)
    conn.execute("UPDATE comments SET body = 'newer text' WHERE id = 11")  # meanwhile

    assert clean_bodies.update_bodies(conn, found) == [11]
    assert conn.execute('SELECT body FROM comments WHERE id = 11').fetchone() == (
        'newer text',
    )
