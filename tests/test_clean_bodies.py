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
