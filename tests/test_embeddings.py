"""Embedding wrapper, with a fake model so the test needs no download."""

from typing import ClassVar

import numpy as np
import pytest

from feedback_insights import embeddings


class FakeModel:
    """Each text gets its own direction, so rows in the wrong order are caught.

    "a" points along axis 0 with length 2, "b" along axis 1 with length 3,
    "c" along axes 0 and 2 (3, 4) with length 5: different directions and
    lengths, so both the order and the normalizing are tested.
    """

    DIRECTIONS: ClassVar[dict[str, dict[int, float]]] = {
        'a': {0: 2.0},
        'b': {1: 3.0},
        'c': {0: 3.0, 2: 4.0},
    }

    def __init__(self):
        self.calls = []

    def embed(self, texts, batch_size=None):
        self.calls.append(list(texts))
        for text in texts:
            v = np.zeros(384, dtype=np.float32)
            for axis, value in self.DIRECTIONS[text].items():
                v[axis] = value
            yield v


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(embeddings, 'get_model', lambda: model)
    return model


def test_one_unit_length_vector_per_text_in_order(fake_model):
    out = embeddings.embed_texts(['a', 'b', 'c'])
    assert out.shape == (3, 384)
    assert out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)
    # Each row must be its own text's direction, so rows that are swapped,
    # reversed or assigned to the wrong text fail here.
    assert np.allclose(out[0, :3], [1.0, 0.0, 0.0])  # "a"
    assert np.allclose(out[1, :3], [0.0, 1.0, 0.0])  # "b"
    assert np.allclose(out[2, :3], [0.6, 0.0, 0.8])  # "c"
    assert np.allclose(out[:, 3:], 0.0)
    assert fake_model.calls == [['a', 'b', 'c']]


def test_order_follows_the_input_not_a_fixed_pattern(fake_model):
    out = embeddings.embed_texts(['c', 'a'])
    assert np.allclose(out[0, :3], [0.6, 0.0, 0.8])  # "c" first
    assert np.allclose(out[1, :3], [1.0, 0.0, 0.0])  # then "a"


def test_empty_input_skips_the_model(fake_model):
    out = embeddings.embed_texts([])
    assert out.shape == (0, 384)
    assert fake_model.calls == []


def test_normalize_leaves_zero_vectors_alone():
    out = embeddings.normalize(np.array([[0.0, 0.0], [3.0, 4.0]]))
    assert np.allclose(out, [[0.0, 0.0], [0.6, 0.8]])


def test_wrong_size_model_is_rejected_on_every_call(monkeypatch):
    # A model whose vectors don't match the table must never be kept, so a
    # second call fails again rather than returning the rejected model.
    import sys
    import types

    class WrongSizeModel:
        created = 0

        def __init__(self, **kwargs):
            WrongSizeModel.created += 1

        def embed(self, texts, batch_size=None):
            for _ in texts:
                yield np.ones(768, dtype=np.float32)

    monkeypatch.setitem(
        sys.modules, 'fastembed', types.SimpleNamespace(TextEmbedding=WrongSizeModel)
    )
    monkeypatch.setattr(embeddings, '_model', None)

    for _ in range(2):
        with pytest.raises(RuntimeError, match='768 dims'):
            embeddings.get_model()
        assert embeddings._model is None
    assert WrongSizeModel.created == 2  # rebuilt and re-checked each time
    with pytest.raises(RuntimeError):
        embeddings.embed_texts(['still refused'])
