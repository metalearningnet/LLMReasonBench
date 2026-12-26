"""Test-time learning evaluation (EvoLib-style evolving library).

This module ports the core idea of *EvoLib* (``microsoft/EvoLib`` — "Test-Time
Learning with an Evolving Library") into LLMReasonBench so it can serve as a
test-time baseline alongside MD's TTT memory.

EvoLib lets a model accumulate, reuse, and evolve knowledge **across a sequence
of problem instances without any parameter update or external supervision**. It
does this with an *evolving library* of abstractions (skills + reflective
insights) that is retrieved from before each problem and updated after each
problem. The defining metric is therefore a **test-time learning curve**
(per-problem / running accuracy over the sequence), not a single-shot pass@1.

Fidelity upgrades (vs. a minimal port):
  * ``embed_fn`` — semantic retrieval via embeddings (cosine similarity) instead
    of lexical token-overlap; pass any ``text -> vector`` callable.
  * ``make_llm_reflect`` — LLM-based abstraction: a second generation distills a
    general skill/insight instead of a template.
  * ``make_self_consistency_reward`` — self-supervised update signal via
    majority-vote agreement across sampled solutions (no gold labels).

This module is self-contained: it only needs a ``generate(prompt)`` callback and
a dataset exposing ``.x``, ``.y``, and ``.is_correct``. It does not import torch /
transformers, so it can be unit-tested without a GPU.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

__all__ = [
    "LibraryEntry",
    "EvolvingLibrary",
    "evaluate_test_time",
    "default_reflect",
    "make_llm_reflect",
    "make_self_consistency_reward",
    "token_overlap",
    "cosine_similarity",
]


# --------------------------------------------------------------------------- #
# Similarity
# --------------------------------------------------------------------------- #

def token_overlap(a: str, b: str) -> float:
    """Cheap, embedding-free Jaccard similarity on whitespace tokens."""
    ta = set(a.lower().split())
    tb = set(b.lower().split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity between two numeric vectors."""
    if len(a) != len(b):
        raise ValueError("vectors must have equal length")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


# --------------------------------------------------------------------------- #
# Library
# --------------------------------------------------------------------------- #

@dataclass
class LibraryEntry:
    """One abstraction in the evolving library."""

    problem: str
    abstraction: str  # the (ideally generalised) skill / reflective insight
    score: float = 0.0  # running estimate of future information gain
    hits: int = 0  # how often this entry was retrieved

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"LibraryEntry(score={self.score:.2f}, hits={self.hits}, "
            f"abstraction={self.abstraction[:40]!r})"
        )


class EvolvingLibrary:
    """EvoLib-style library that evolves across a problem sequence.

    * ``retrieve`` returns the top-k entries by similarity, biased by their
      future-IG score (so useful entries surface more).
    * ``update`` adds a new abstraction or refreshes a near-duplicate, and
      evicts the lowest-score entry when full — the "evolution" step.

    If ``embed_fn`` is provided, retrieval/update similarity is cosine similarity
    between embeddings (semantic retrieval); otherwise it falls back to lexical
    token-overlap.
    """

    def __init__(
        self,
        max_entries: int = 64,
        retrieval_k: int = 3,
        similarity: Optional[Callable[[str, str], float]] = None,
        embed_fn: Optional[Callable[[str], Sequence[float]]] = None,
    ):
        self.entries: List[LibraryEntry] = []
        self.max_entries = max_entries
        self.retrieval_k = retrieval_k
        self.similarity = similarity or token_overlap
        self.embed_fn = embed_fn

    def __len__(self) -> int:
        return len(self.entries)

    def _sim(self, a: str, b: str) -> float:
        if self.embed_fn is not None:
            return cosine_similarity(self.embed_fn(a), self.embed_fn(b))
        return self.similarity(a, b)

    def _sim_entry(self, problem: str, e: LibraryEntry) -> float:
        # match against the entry's problem AND abstraction, take the max
        return max(self._sim(problem, e.problem), self._sim(problem, e.abstraction))

    def retrieve(self, problem: str, k: Optional[int] = None) -> List[LibraryEntry]:
        k = k if k is not None else self.retrieval_k
        if not self.entries:
            return []
        scored = [(self._sim_entry(problem, e) * (1.0 + e.score), e) for e in self.entries]
        scored.sort(key=lambda t: t[0], reverse=True)
        out = [e for _, e in scored[:k]]
        for e in out:
            e.hits += 1
        return out

    def update(self, problem: str, abstraction: str, reward: float) -> None:
        """Add/refresh an abstraction. ``reward`` is a self-supervised signal in [0, 1]."""
        for e in self.entries:
            if self._sim(e.abstraction, abstraction) > 0.85:
                e.problem = problem
                e.abstraction = abstraction
                e.score = 0.9 * e.score + 0.1 * reward
                return
        if len(self.entries) >= self.max_entries:
            self.entries.sort(key=lambda e: e.score)
            self.entries.pop(0)
        self.entries.append(LibraryEntry(problem, abstraction, float(reward)))

    def context(self, problem: str, k: Optional[int] = None) -> str:
        entries = self.retrieve(problem, k)
        if not entries:
            return ""
        lines = [f"Previously learned insight {i + 1}: {e.abstraction}" for i, e in enumerate(entries)]
        return "\n".join(lines) + "\n\n"


# --------------------------------------------------------------------------- #
# Reflection (self-supervised abstraction)
# --------------------------------------------------------------------------- #

def default_reflect(problem: str, completion: str, correct: bool) -> str:
    """Default abstraction template (no second LLM call)."""
    status = "solved" if correct else "failed"
    snippet = " ".join(problem.strip().split())[:240]
    return f"[{status}] {snippet}"


def make_llm_reflect(
    generate: Callable[[str], str],
    max_chars: int = 240,
) -> Callable[[str, str, bool], str]:
    """Return a reflection callback that distills a general skill via ``generate``.

    Higher-fidelity EvoLib-style abstraction: a second LLM call extracts a
    reusable skill/principle instead of storing the raw problem.
    """

    def reflect(problem: str, completion: str, correct: bool) -> str:
        status = "solved" if correct else "failed"
        prompt = (
            f"Task outcome: {status}.\n"
            f"Problem: {problem}\n"
            f"Solution: {completion[:400]}\n\n"
            f"Extract ONE general, reusable skill or principle (a single concise sentence)."
        )
        insight = generate(prompt)
        return insight.strip()[:max_chars]

    return reflect


# --------------------------------------------------------------------------- #
# Self-supervised reward
# --------------------------------------------------------------------------- #

def make_self_consistency_reward(
    generate: Callable[[str], str],
    n_samples: int = 3,
    extract_answer: Optional[Callable[[str], str]] = None,
) -> Callable[[str, str], float]:
    """Return a reward function based on majority-vote agreement across samples.

    Samples ``n_samples`` solutions for a problem and returns the fraction
    agreeing with the majority answer — a self-supervised signal in [0, 1] that
    does not use the gold label.
    """

    def reward_fn(problem: str, completion: str) -> float:
        answers: List[str] = []
        for _ in range(n_samples):
            c = generate(problem)
            a = extract_answer(c) if extract_answer is not None else c.strip().split()[-1]
            answers.append(a)
        if not answers:
            return 0.0
        majority = Counter(answers).most_common(1)[0][1]
        return majority / len(answers)

    return reward_fn


# --------------------------------------------------------------------------- #
# Evaluation loop
# --------------------------------------------------------------------------- #

def evaluate_test_time(
    generate: Callable[[str], str],
    dataset: Any,
    library: Optional[EvolvingLibrary] = None,
    max_problems: Optional[int] = None,
    reflect: Optional[Callable[[str, str, bool], str]] = None,
    reward_fn: Optional[Callable[[str, str], float]] = None,
    is_correct: Optional[Callable[[str, str], bool]] = None,
) -> Dict[str, Any]:
    """Run a test-time learning evaluation over ``dataset`` **in order**.

    Args:
        generate: ``(prompt) -> completion``; must be stateless w.r.t. the
            library (the library is passed via the prompt prefix).
        dataset: object with ``.x`` (prompts), ``.y`` (gold), and
            ``.is_correct(completion, gold) -> bool``.
        library: optional pre-seeded :class:`EvolvingLibrary`.
        max_problems: cap the sequence length.
        reflect: ``(problem, completion, correct) -> abstraction``; defaults to
            :func:`default_reflect`.
        reward_fn: ``(problem, completion) -> float`` self-supervised update
            signal; defaults to gold correctness (1.0 / 0.0).
        is_correct: ``(completion, gold) -> bool`` scorer; defaults to
            ``dataset.is_correct``. Pass a wrapper that pre-cleans the completion
            (e.g. via ``scoring.clean_for_scoring``) to match the main eval path.

    Returns:
        dict with ``n``, ``correct``, ``accuracy``, ``curve`` (per-problem
        bools), ``details`` (running accuracy / library size per step), and
        ``library_size``.
    """
    library = library if library is not None else EvolvingLibrary()
    reflect = reflect or default_reflect
    scorer = is_correct or dataset.is_correct

    n = min(len(dataset.x), max_problems if max_problems is not None else len(dataset.x))
    curve: List[bool] = []
    details: List[Dict[str, Any]] = []
    running_correct = 0

    for i in range(n):
        problem = dataset.x[i]
        gold = dataset.y[i]

        prompt = library.context(problem) + problem
        completion = generate(prompt)
        ok = bool(scorer(completion, gold))

        running_correct += int(ok)
        curve.append(ok)

        abstraction = reflect(problem, completion, ok)
        reward = reward_fn(problem, completion) if reward_fn is not None else (1.0 if ok else 0.0)
        library.update(problem, abstraction, reward)

        details.append({
            "index": i,
            "correct": ok,
            "running_accuracy": running_correct / (i + 1),
            "library_size": len(library),
        })

    return {
        "n": n,
        "correct": running_correct,
        "accuracy": running_correct / n if n else 0.0,
        "curve": curve,
        "details": details,
        "library_size": len(library),
    }
