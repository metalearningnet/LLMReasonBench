"""Unit tests for the EvoLib-style test-time learning evaluation (test_time.py)."""

import pytest

test_time = pytest.importorskip("test_time")
from test_time import (  # noqa: E402
    EvolvingLibrary,
    evaluate_test_time,
    token_overlap,
    cosine_similarity,
    make_llm_reflect,
    make_self_consistency_reward,
)


class _FakeDataset:
    def __init__(self, pairs):
        self.x = [q for q, _ in pairs]
        self.y = [a for _, a in pairs]

    def is_correct(self, completion, gold):
        return gold in completion


def test_token_overlap():
    assert token_overlap("a b c", "a b c") == 1.0
    assert token_overlap("a b c", "d e f") == 0.0
    assert token_overlap("", "a b") == 0.0


def test_library_retrieve_and_update():
    lib = EvolvingLibrary(max_entries=4, retrieval_k=2)
    assert len(lib) == 0
    assert lib.retrieve("any problem") == []
    assert lib.context("any problem") == ""

    lib.update("solve 2+2", "addition of small integers", 1.0)
    lib.update("solve 7*8", "multiplication facts", 0.5)
    assert len(lib) == 2

    # retrieval returns entries and increments hits
    got = lib.retrieve("solve 2+2", k=1)
    assert len(got) == 1
    assert got[0].abstraction == "addition of small integers"
    assert got[0].hits == 1

    # context builds a prefix
    ctx = lib.context("solve 2+2", k=1)
    assert "Previously learned insight" in ctx


def test_library_evicts_lowest_score_when_full():
    lib = EvolvingLibrary(max_entries=3, retrieval_k=1)
    for i in range(6):
        lib.update(f"problem {i}", f"skill {i}", 0.5)
    assert len(lib) == 3  # capped by max_entries


def test_library_refreshes_near_duplicate():
    lib = EvolvingLibrary(max_entries=4, retrieval_k=1)
    lib.update("problem one", "the same insight", 1.0)
    lib.update("problem one", "the same insight", 0.0)
    assert len(lib) == 1  # refreshed, not duplicated
    assert lib.entries[0].score < 1.0  # score decayed toward 0


def test_evaluate_test_time_curve():
    pairs = [("What is 2+2?", "4"), ("What is 3+5?", "8"), ("What is 2+2?", "4")]
    ds = _FakeDataset(pairs)

    def generate(prompt):
        # toy model: answer correctly only when the library has seeded the answer
        return f"The answer is 4" if "4" in prompt else "The answer is 8"

    lib = EvolvingLibrary(max_entries=8, retrieval_k=2)
    result = evaluate_test_time(generate, ds, library=lib)

    assert result["n"] == 3
    assert len(result["curve"]) == 3
    assert isinstance(result["accuracy"], float)
    assert result["library_size"] == len(lib)
    assert all("running_accuracy" in d for d in result["details"])


def test_evaluate_test_time_respects_max_problems():
    pairs = [("q1", "a1"), ("q2", "a2"), ("q3", "a3"), ("q4", "a4")]
    ds = _FakeDataset(pairs)

    def generate(prompt):
        return "a"

    result = evaluate_test_time(generate, ds, max_problems=2)
    assert result["n"] == 2
    assert len(result["curve"]) == 2


def test_cosine_similarity():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0
    with pytest.raises(ValueError):
        cosine_similarity([1.0], [1.0, 2.0])


def test_embed_fn_retrieval():
    vocab = ["addition", "multiplication", "2+2", "7*8"]

    def embed(text: str):
        toks = text.lower().split()
        return [1.0 if w in toks else 0.0 for w in vocab]

    lib = EvolvingLibrary(max_entries=4, retrieval_k=1, embed_fn=embed)
    lib.update("addition 2+2", "addition skill", 1.0)
    lib.update("multiplication 7*8", "multiplication skill", 0.5)
    got = lib.retrieve("addition 2+2", k=1)
    assert got[0].abstraction == "addition skill"


def test_make_llm_reflect():
    def generate(prompt):
        return "factor before multiplying"

    reflect = make_llm_reflect(generate, max_chars=100)
    assert reflect("what is 3*4?", "12", True) == "factor before multiplying"


def test_make_self_consistency_reward():
    def generate(prompt):
        return "the answer is 4"

    reward = make_self_consistency_reward(generate, n_samples=3, extract_answer=lambda c: c.split()[-1])
    assert reward("q", "c") == pytest.approx(1.0)
