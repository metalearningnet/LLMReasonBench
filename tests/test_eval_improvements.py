"""Unit tests for the P0 evaluation fixes (eval.py)."""

from types import SimpleNamespace

import torch
import pytest

eval_mod = pytest.importorskip("eval")

from eval import BatchEvaluator  # noqa: E402


class FakeTokenizer:
    chat_template = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}ASSISTANT: "

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        parts = [f"{m['role'].upper()}: {m['content']}" for m in messages]
        text = "\n".join(parts)
        if add_generation_prompt:
            text += "\nASSISTANT: "
        return text


def test_format_prompt_texts_chat_wrapping():
    tok = FakeTokenizer()
    x = ["What is 2+2?"]
    out = BatchEvaluator._format_prompt_texts(x, tok, use_chat_prompt=True)
    assert out[0] == "USER: What is 2+2?\nASSISTANT: "


def test_format_prompt_texts_plain_passthrough():
    tok = FakeTokenizer()
    x = ["What is 2+2?"]
    assert BatchEvaluator._format_prompt_texts(x, tok, use_chat_prompt=False) == x


def test_format_prompt_texts_no_template_fallback():
    tok = SimpleNamespace(chat_template=None)
    x = ["What is 2+2?"]
    assert BatchEvaluator._format_prompt_texts(x, tok, use_chat_prompt=True) == x


def test_error_records_structure():
    records = BatchEvaluator._error_records(["q1", "q2"], ["a1", "a2"], RuntimeError("boom"))
    assert len(records) == 2
    assert all(r["result"] == "error" for r in records)
    assert all(r["error"] == "boom" for r in records)
    assert records[0]["input"] == "q1" and records[0]["target"] == "a1"


def _make_capture_model(gen_config):
    model = SimpleNamespace()
    model.config = SimpleNamespace(pad_token_id=None, eos_token_id=None)
    model.generation_config = SimpleNamespace(
        to_dict=lambda: dict(gen_config)
    )
    model.captured = {}

    def generate(**kwargs):
        model.captured = kwargs
        return torch.tensor([[1, 2]])

    model.generate = generate
    return model


def test_generate_default_scheme_forces_greedy():
    model = _make_capture_model({"do_sample": True, "temperature": 0.9, "max_new_tokens": 200})
    encoding = {"input_ids": torch.tensor([[1]])}
    BatchEvaluator._generate_text(
        model, "fake-model", encoding, max_length=100,
        decoding_scheme="default", generation_kwargs=None
    )
    assert model.captured["do_sample"] is False
    assert "temperature" not in model.captured


def test_generate_default_scheme_respects_explicit_sampling():
    model = _make_capture_model({"do_sample": True, "temperature": 0.9})
    encoding = {"input_ids": torch.tensor([[1]])}
    BatchEvaluator._generate_text(
        model, "fake-model", encoding, max_length=100,
        decoding_scheme="default", generation_kwargs={"temperature": 0.7}
    )
    assert model.captured["temperature"] == 0.7
    assert model.captured["do_sample"] is True  # inherited from model config


def test_generate_beam_scheme_unchanged():
    model = _make_capture_model({"do_sample": True, "temperature": 0.9})
    encoding = {"input_ids": torch.tensor([[1]])}
    BatchEvaluator._generate_text(
        model, "fake-model", encoding, max_length=100,
        decoding_scheme="beam", generation_kwargs=None
    )
    assert model.captured["num_beams"] == 4
    assert model.captured["do_sample"] is False


def test_wilson_interval_bounds_and_symmetry():
    assert eval_mod.wilson_interval(0, 0) == (0.0, 0.0)
    lo, hi = eval_mod.wilson_interval(100, 100)
    assert lo <= 1.0 and hi == pytest.approx(1.0)
    lo, hi = eval_mod.wilson_interval(0, 100)
    assert lo == 0.0 and hi >= 0.0
    lo, hi = eval_mod.wilson_interval(50, 100)
    assert lo < 0.5 < hi
    lo2, hi2 = eval_mod.wilson_interval(50, 100)
    assert (lo, hi) == (lo2, hi2)


def test_mcnemar_no_discordant():
    stat, p = eval_mod.mcnemar_test([True, True, False], [True, True, False])
    assert (stat, p) == (0.0, 1.0)


def test_mcnemar_lopsided_significant():
    a = [True] * 20
    b = [False] * 20
    stat, p = eval_mod.mcnemar_test(a, b)
    assert stat > 0 and p < 0.01


def test_mcnemar_continuity_reduces_statistic():
    a = [True] + [False] * 9
    b = [False] * 10
    stat_c, _ = eval_mod.mcnemar_test(a, b, continuity=True)
    stat_nc, _ = eval_mod.mcnemar_test(a, b, continuity=False)
    assert stat_c < stat_nc


def test_mcnemar_length_mismatch_raises():
    with pytest.raises(ValueError):
        eval_mod.mcnemar_test([True], [True, False])


def test_generation_stats():
    tok = SimpleNamespace(eos_token_id=2, pad_token_id=0)
    encoding = {"input_ids": torch.tensor([[1, 1]])}
    # row0: [3, 2, 0] -> len 1 + stop; row1: [4, 5, 0] -> len 2
    generated = torch.tensor([[1, 1, 3, 2, 0], [1, 1, 4, 5, 0]])
    stats = BatchEvaluator._generation_stats(generated, encoding, tok, wall_seconds=10.0)
    assert stats["gen_lens"] == [1, 2]
    assert stats["n_stopped"] == 1
    assert stats["total_tokens"] == 3
    assert stats["wall_time_seconds"] == 10.0


def test_aggregate_stats():
    agg = BatchEvaluator._aggregate_stats([
        {"gen_lens": [1, 2], "n_stopped": 1, "total_tokens": 3, "wall_time_seconds": 10.0},
        {"gen_lens": [5], "n_stopped": 0, "total_tokens": 5, "wall_time_seconds": 10.0},
    ])
    assert agg["gen_len_min"] == 1 and agg["gen_len_max"] == 5
    assert agg["eos_rate"] == 0.3333  # round(1/3, 4)
    assert agg["tokens_per_second"] == pytest.approx(8 / 20)


def test_config_cli_flag_wins_over_yaml(monkeypatch):
    from dataclasses import dataclass, field
    import config as config_mod

    @dataclass
    class Args:
        parameter_efficient_mode: str = field(default="none")
        model: str = field(default=None)

    monkeypatch.setattr(
        config_mod.sys, "argv",
        ["eval.py", "--parameter_efficient_mode", "none", "--model", "x"],
    )
    cfg = {"common": {"parameter_efficient_mode": "lora", "model": "y"}}
    args = config_mod.update_dataclass_from_config(Args(), cfg, ["common"])
    assert args.parameter_efficient_mode == "none"  # CLI wins


def test_config_yaml_applies_without_cli_flag(monkeypatch):
    from dataclasses import dataclass, field
    import config as config_mod

    @dataclass
    class Args:
        parameter_efficient_mode: str = field(default="none")
        model: str = field(default=None)

    monkeypatch.setattr(config_mod.sys, "argv", ["eval.py"])
    cfg = {"common": {"parameter_efficient_mode": "lora", "model": "y"}}
    args = config_mod.update_dataclass_from_config(Args(), cfg, ["common"])
    assert args.parameter_efficient_mode == "lora"  # YAML applies
    assert args.model == "y"


class _FakeEvalModel:
    def __init__(self):
        self.config = SimpleNamespace(pad_token_id=None, eos_token_id=None)
        self.generation_config = SimpleNamespace(to_dict=lambda: {})
        self.is_quantized = False
        self._p = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return iter([self._p])

    def generate(self, **kwargs):
        enc = kwargs["input_ids"]
        b, t = enc.shape
        return torch.cat([enc, torch.full((b, 3), 7)], dim=1)


class _FakeEvalTokenizer:
    eos_token_id = None
    pad_token_id = None

    def __call__(self, texts, **kwargs):
        ids = [[1, 2] for _ in texts]
        return {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.ones_like(torch.tensor(ids)),
        }

    def batch_decode(self, ids, skip_special_tokens=True):
        return [f"answer {row.tolist()[-1]}" for row in ids]


class _FakeEvalDataset:
    def extract_answer(self, text):
        return text

    def is_correct(self, text, y):
        return True


def test_batch_evaluator_full_path():
    correct, size, outputs, stats = BatchEvaluator.evaluate(
        model=_FakeEvalModel(),
        model_name="fake",
        tokenizer=_FakeEvalTokenizer(),
        x_text=["q1"],
        y_text=["y1"],
        dataset=_FakeEvalDataset(),
        max_length=100,
        decoding_scheme="default",
        generation_kwargs=None,
        use_chat_prompt=False,
    )
    assert size == 1 and correct == 1
    assert stats["gen_lens"] == [3]
    assert stats["total_tokens"] == 3
    assert outputs[0]["result"] == "correct"
    assert outputs[0]["result_raw"] == "correct"
    assert "raw_generated_text" in outputs[0]


def test_scoring_clean_structured_answer():
    import scoring
    assert scoring.clean_for_scoring("Let me think...\nThe answer is: 42", "GSM8K") == "42"
    assert scoring.clean_for_scoring("", "GSM8K") == ""


def test_scoring_clean_boxed_math():
    import scoring
    out = scoring.clean_for_scoring("We compute \\boxed{7} and finish.", "GSM8K")
    assert out == "7"


def test_scoring_clean_multiple_choice():
    import scoring
    out = scoring.clean_for_scoring("The options are:\nA) one\nB) two\nI choose B.", "MMLUPro")
    assert out == "B"


def test_scoring_clean_numeric_last_number():
    import scoring
    out = scoring.clean_for_scoring("First 3 then 5 then equals 9", "GSM8K")
    assert out == "9"


def test_compute_pass_at_k():
    records = [
        {"input": "q1", "result": "wrong"},
        {"input": "q1", "result": "correct"},
        {"input": "q2", "result": "wrong"},
        {"input": "q2", "result": "wrong"},
        {"input": "q3", "result": "correct"},
    ]
    assert eval_mod.compute_pass_at_k(records, k=1) == pytest.approx(1 / 3)
    assert eval_mod.compute_pass_at_k(records, k=2) == pytest.approx(2 / 3)
    assert eval_mod.compute_pass_at_k([], k=1) == 0.0


def test_compare_eval_aggregate():
    pytest.importorskip("eval")
    import sys
    from pathlib import Path
    _root = Path(__file__).resolve().parent.parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))
    from scripts.compare_eval import aggregate_results
    res_a = {"predictions": [
        {"input": "q1", "result": "correct", "sample_index": 0},
        {"input": "q2", "result": "wrong", "sample_index": 0},
        {"input": "q2", "result": "correct", "sample_index": 1},
    ]}
    res_b = {"predictions": [
        {"input": "q1", "result": "correct", "sample_index": 0},
        {"input": "q2", "result": "correct", "sample_index": 0},
    ]}
    agg = aggregate_results({"a": res_a, "b": res_b})
    assert agg["models"]["a"]["accuracy"] == 0.5
    assert agg["models"]["b"]["accuracy"] == 1.0
    assert agg["models"]["a"]["wilson_ci_95"][0] <= 0.5 <= agg["models"]["a"]["wilson_ci_95"][1]
    assert len(agg["pairs"]) == 1
    assert agg["pairs"][0]["n_matched"] == 2
    # a: [True, False], b: [True, True] -> a_only=0, b_only=1 -> Yates-corrected
    # statistic 0 -> p = 1.0 (not significant at one discordant sample).
    assert agg["pairs"][0]["p_value"] == 1.0
