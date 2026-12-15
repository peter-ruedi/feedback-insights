from datetime import UTC, datetime

import pytest

from setup.clean_bodies import changes
from setup.ingest import clean_text, parse_rows, read_csv


def test_cleans_whitespace_and_escaped_newlines():
    [c] = parse_rows([{'text': 'Great   service.\\nWould come back again!'}])
    assert c.body == 'Great service. Would come back again!'


def test_skips_empty_and_short_comments():
    rows = [
        {'text': ''},
        {'text': 'ok'},
        {'text': 'The pricing page was confusing to read.'},
    ]
    comments = list(parse_rows(rows))
    # row number kept for idempotent reloads
    assert [c.source_id for c in comments] == ['3']


def test_uses_given_id_rating_and_date():
    [c] = parse_rows(
        [
            {
                'id': 'abc',
                'text': 'Support answered within an hour.',
                'rating': '4.0',
                'created_at': '2024-05-01T12:00:00Z',
            }
        ]
    )
    assert c.source_id == 'abc'
    assert c.rating == 4
    assert c.created_at == datetime(2024, 5, 1, 12, tzinfo=UTC)


def test_rejects_out_of_range_rating():
    with pytest.raises(ValueError):
        list(parse_rows([{'text': 'This is long enough to keep.', 'rating': '7'}]))


def test_read_csv_requires_text_column(tmp_path):
    path = tmp_path / 'bad.csv'
    path.write_text('comment\nhello there, this is a comment\n')
    with pytest.raises(ValueError, match="'text' column"):
        read_csv(path)


def test_read_csv_handles_quoted_commas(tmp_path):
    path = tmp_path / 'ok.csv'
    path.write_text('id,text,rating\n1,"Fast, friendly, and cheap. Loved it.",5\n')
    [c] = read_csv(path)
    assert c.body == 'Fast, friendly, and cheap. Loved it.'
    assert c.rating == 5


@pytest.mark.parametrize(
    ('raw', 'clean'),
    [
        (r'no \"how can I help you\"', 'no "how can I help you"'),
        (r'cr\u00e8me br\u00fbl\u00e9e for \u00a35', 'crème brûlée for £5'),
        (r'smile \ud83d\ude00 ok', 'smile 😀 ok'),  # emoji as a surrogate pair
        (r'pi\\zza and :\\', 'pi\\zza and :\\'),  # \\ is one backslash
        (r'C:\\new', r'C:\new'),  # a backslash, then "new", not a line break
        (r'line one\nline two\ttab', 'line one line two tab'),
        (r'odd \x and \u12', r'odd \x and \u12'),  # unknown escapes kept
        ('Already clean "text" é', 'Already clean "text" é'),
    ],
)
def test_clean_text_decodes_escapes(raw, clean):
    assert clean_text(raw) == clean


def test_cleaning_twice_changes_nothing_more():
    once = clean_text(r'pi\\zza \"hot\" \u00e9')
    assert clean_text(once) == once


def test_clean_bodies_lists_only_comments_that_change():
    rows = [
        (1, r'the \"elegant\" dining'),
        (2, r'pi\zza'),  # a real backslash: already clean
        (3, r'jalape\u00f1os'),
    ]
    assert changes(rows) == [
        (1, r'the \"elegant\" dining', 'the "elegant" dining'),
        (3, r'jalape\u00f1os', 'jalapeños'),
    ]
