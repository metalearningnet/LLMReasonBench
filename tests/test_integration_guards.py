"""Integration-guard tests for the faithfulness bugs found during the audit.

The pure unit tests use fake tokenizers/models, so the training / model-loading /
PEFT-config layer was never exercised. These tests lock in the fixes for:

* ``create_peft_config`` — ``modules_to_save`` must be empty for plain LoRA.
* ``create_cot_tokens`` — the planning/prompt prefixes and the delimiter list.
* ``clean_for_scoring`` — markdown-bold currency answers (``**$9.60**``).
* ``CausalLM.from_pretrained`` — resize the padded embedding to the tokenizer vocab.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for d in (ROOT / "src", ROOT / "conf"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))


class _FakeCogTokenizer:
    """Minimal tokenizer for ``create_cot_tokens`` (add_tokens / ids / len)."""

    def __init__(self, base: int = 1000):
        self.vocab = {}
        self.size = base

    def __len__(self):
        return self.size

    def add_tokens(self, tokens):
        added = 0
        for t in tokens:
            if t not in self.vocab:
                self.vocab[t] = self.size
                self.size += 1
                added += 1
        return added

    def convert_tokens_to_ids(self, token):
        if isinstance(token, list):
            return [self.vocab.get(t, -1) for t in token]
        return self.vocab.get(token, -1)


def test_create_peft_config_plain_lora_freezes_embedding():
    from train import ModelArguments, create_peft_config

    args = ModelArguments(parameter_efficient_mode="lora", model="Qwen/Qwen3.5-0.8B")
    cfg = create_peft_config(args, "Qwen/Qwen3.5-0.8B")
    assert cfg is not None
    assert cfg.modules_to_save == []


def test_create_peft_config_cog_mode_saves_embedding():
    from train import ModelArguments, create_peft_config

    args = ModelArguments(parameter_efficient_mode="lora-cog-plan", model="Qwen/Qwen3.5-0.8B")
    cfg = create_peft_config(args, "Qwen/Qwen3.5-0.8B")
    assert "embed_tokens" in cfg.modules_to_save
    assert "lm_head" in cfg.modules_to_save


def test_create_cot_tokens_planning_prefix():
    import config as config_module
    from train import create_cot_tokens

    config_module.planning_prefix = ""
    config = {"common": {"parameter_efficient_mode": "lora-cog-plan"}}
    ids = create_cot_tokens(config, _FakeCogTokenizer())
    assert config_module.planning_prefix == "<plan_0><plan_1><plan_2><plan_3>"
    assert len(ids) == 4


def test_create_cot_tokens_prompt_tuning_prefix():
    import config as config_module
    from train import create_cot_tokens

    config_module.planning_prefix = ""
    config = {"common": {"parameter_efficient_mode": "cog-prompt-tuning"}}
    ids = create_cot_tokens(config, _FakeCogTokenizer())
    assert config_module.planning_prefix == "<memory><reason>"
    assert len(ids) == 2


def test_create_cot_tokens_delimiters_have_no_prefix():
    import config as config_module
    from train import create_cot_tokens

    config_module.planning_prefix = ""
    config = {"common": {"parameter_efficient_mode": "lora-cog-tuned"}}
    ids = create_cot_tokens(config, _FakeCogTokenizer())
    assert config_module.planning_prefix == ""
    assert len(ids) == 4  # <memory> </memory> <reason> </reason>


def test_clean_for_scoring_bold_currency():
    import scoring

    assert scoring.clean_for_scoring("James spends **$9.60** on candles.", "GSM8K") == "9.60"
    assert scoring.clean_for_scoring("Jordan would earn **$140** in one week.", "GSM8K") == "140"
    assert scoring.clean_for_scoring("The total is **$144**.", "GSM8K") == "144"


def test_from_pretrained_resizes_embedding_to_tokenizer_vocab(monkeypatch):
    import torch

    from model_loader import CausalLM

    class _Emb(torch.nn.Module):
        def __init__(self, n, d):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(n, d))
            self.bias = None

    class _FakeModel:
        def __init__(self):
            self._emb = _Emb(10, 4)
            self.config = type("C", (), {"vocab_size": 10})()
            self.resized = []

        def get_input_embeddings(self):
            return self._emb

        def get_output_embeddings(self):
            return _Emb(10, 4)

        def resize_token_embeddings(self, size):
            self.resized.append(size)
            self._emb = _Emb(size, 4)

        def set_input_embeddings(self, emb):
            self._emb = emb

        def set_output_embeddings(self, emb):
            self._out = emb

        @property
        def device(self):
            return torch.device("cpu")

    def fake_from_pretrained(**kwargs):
        return _FakeModel()

    monkeypatch.setattr("model_loader.AutoModelForCausalLM.from_pretrained", fake_from_pretrained)

    model = CausalLM.from_pretrained(
        n_tokens=2,
        tokenizer_vocab_size=7,
        parameter_efficient_mode="lora",
        pretrained_model_name_or_path="Qwen/Qwen3.5-0.8B",
    )
    assert 7 in model.resized, "embedding should be resized down to the tokenizer vocab"
