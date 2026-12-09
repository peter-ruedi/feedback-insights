"""Runs the real pgvector query against a database.

Skipped unless TEST_DATABASE_URL is set. Uses a temporary table, so it never
touches your loaded comments:

    TEST_DATABASE_URL=postgresql://feedback:feedback@localhost:5432/feedback pytest
"""

import os

import pytest

from feedback_insights.db import comments as comments_db

URL = os.environ.get('TEST_DATABASE_URL')
pytestmark = pytest.mark.skipif(not URL, reason='TEST_DATABASE_URL not set')


def unit(*xs):
    """A 384-dim unit vector with the given leading values (rest zero)."""
    import numpy as np

    v = np.zeros(384, dtype=np.float32)
    v[: len(xs)] = xs
    return v / np.linalg.norm(v)


def _crowd(conn):
    """400 'other' comments nearer the query than 30 'yelp' ones, behind an HNSW index."""
    import numpy as np

    rng = np.random.default_rng(0)

    def near(base, noise):
        v = np.zeros(384, dtype=np.float32)
        v[:2] = base
        v[2:] = rng.normal(0, noise, 382)
        return v / np.linalg.norm(v)

    rows = [(1000 + i, 'other', 'o', 3, near((1.0, 0.0), 0.01)) for i in range(400)]
    rows += [(2000 + i, 'yelp', 'y', 3, near((1.0, 0.6), 0.01)) for i in range(30)]
    conn.cursor().executemany(
        'INSERT INTO comments (id, source, body, rating, embedding) VALUES (%s, %s, %s, %s, %s)',
        rows,
    )
    conn.execute('CREATE INDEX ON comments USING hnsw (embedding vector_cosine_ops)')


@pytest.fixture
def conn():
    import psycopg
    from pgvector.psycopg import register_vector

    with psycopg.connect(URL) as c:
        c.execute('CREATE EXTENSION IF NOT EXISTS vector')
        register_vector(c)
        # A temp table named `comments` shadows the real one for this session only.
        c.execute("""CREATE TEMP TABLE comments (
            id BIGINT PRIMARY KEY, source TEXT NOT NULL DEFAULT 'yelp',
            body TEXT, rating SMALLINT, embedding vector(384))""")
        rows = [
            (1, 'about prices', 2, unit(1, 0)),
            (2, 'mostly prices', 3, unit(0.9, 0.1)),
            (3, 'about service', 5, unit(0, 1)),
            (4, 'not embedded yet', 4, None),
        ]
        c.cursor().executemany(
            'INSERT INTO comments (id, body, rating, embedding) VALUES (%s, %s, %s, %s)',
            rows,
        )
        yield c


def test_returns_nearest_first(conn):

    hits = comments_db.nearest(conn, unit(1, 0), k=3)
    assert [h.id for h in hits] == [1, 2, 3]
    assert hits[0].distance == pytest.approx(0, abs=1e-5)
    assert hits[0].distance < hits[1].distance < hits[2].distance


def test_respects_k_and_skips_rows_without_embeddings(conn):

    assert [h.id for h in comments_db.nearest(conn, unit(0, 1), k=2)] == [3, 2]
    assert 4 not in [h.id for h in comments_db.nearest(conn, unit(1, 1), k=10)]


def test_stats_counts_totals_and_ratings(conn):

    stats = comments_db.stats(conn)
    assert stats.total_comments == 4
    assert stats.embedded_comments == 3
    assert stats.by_rating == {'2': 1, '3': 1, '4': 1, '5': 1}
    assert stats.sources == ['yelp']


def test_source_filter_applies_before_the_limit(conn):
    from feedback_insights.db.comments import nearest

    # the two nearest to unit(1, 0)
    conn.execute("UPDATE comments SET source = 'other' WHERE id IN (1, 2)")

    # all sources: other wins
    assert [h.id for h in nearest(conn, unit(1, 0), k=2)] == [1, 2]
    # only yelp, still up to k
    assert [h.id for h in nearest(conn, unit(1, 0), k=2, source='yelp')] == [3]


def test_filtered_search_fills_k_even_when_another_source_is_nearer(conn):
    """400 'other' comments sit closer to the query than all 30 'yelp' ones.
    A plain HNSW scan sees only ~40 candidates, all 'other', so filtering
    leaves too few; iterative scanning must still return 20 yelp results."""
    import numpy as np

    from feedback_insights.db.comments import nearest

    rng = np.random.default_rng(0)

    def near(base, noise):
        v = np.zeros(384, dtype=np.float32)
        v[:2] = base
        v[2:] = rng.normal(0, noise, 382)
        return v / np.linalg.norm(v)

    rows = [(1000 + i, 'other', 'o', 3, near((1.0, 0.0), 0.01)) for i in range(400)]
    rows += [(2000 + i, 'yelp', 'y', 3, near((1.0, 0.6), 0.01)) for i in range(30)]
    conn.cursor().executemany(
        'INSERT INTO comments (id, source, body, rating, embedding) VALUES (%s, %s, %s, %s, %s)',
        rows,
    )
    conn.execute('CREATE INDEX ON comments USING hnsw (embedding vector_cosine_ops)')
    conn.execute('SET LOCAL enable_seqscan = off')  # force the approximate index path

    query = unit(1, 0)
    plain = conn.execute(
        "SELECT count(*) FROM (SELECT id FROM comments WHERE embedding IS NOT NULL AND source = 'yelp' "
        'ORDER BY embedding <=> %s LIMIT 20) t',
        (query,),
    ).fetchone()[0]
    assert plain < 20  # the problem, reproduced

    hits = nearest(conn, query, k=20, source='yelp')
    assert len(hits) == 20  # fixed: k results despite the crowding
    assert [h.distance for h in hits] == sorted(h.distance for h in hits)


def test_filtered_search_fills_k_on_an_autocommit_connection(conn):
    from feedback_insights.db.comments import nearest

    _crowd(conn)
    conn.commit()  # temp table and data persist for the session
    conn.autocommit = True  # no surrounding transaction from here on
    conn.execute('SET enable_seqscan = off')  # session-wide: force the index path

    hits = nearest(conn, unit(1, 0), k=20, source='yelp')
    assert len(hits) == 20  # SET LOCAL took effect inside nearest's own transaction
