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

try:
    import torch
except ImportError:  # pragma: no cover - torch is required only for the smoke test
    torch = None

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


@pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="requires GPU")
def test_cog_training_smoke_aligned_tokens_and_loRA_only_trainable():
    """End-to-end smoke: the planning tokens are added at the tokenizer's real IDs,
    the embedding is resized to match, and only LoRA + tokens are trainable."""
    import torch
    from transformers import AutoTokenizer

    from model_loader import CausalLM
    from peft_model import PeftModelForCausalLMWrapper
    from train import ModelArguments, create_cot_tokens, create_peft_config, enable_cog_tuning

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    orig_vocab = len(tok)

    config = {"common": {"parameter_efficient_mode": "lora-cog-plan"}}
    ids = create_cot_tokens(config, tok)
    assert len(ids) == 4
    # the planning tokens must sit at the tokenizer's real end
    assert tok.convert_tokens_to_ids("<plan_0>") == orig_vocab

    model = CausalLM.from_pretrained(
        n_tokens=4,
        tokenizer_vocab_size=orig_vocab,
        parameter_efficient_mode="lora-cog-plan",
        pretrained_model_name_or_path="Qwen/Qwen3.5-0.8B",
        dtype=torch.bfloat16,
    )
    # after the resize, the new tokens start at the tokenizer's real vocab
    assert model.get_input_embeddings().num_original_tokens == orig_vocab

    args = ModelArguments(parameter_efficient_mode="lora-cog-plan", model="Qwen/Qwen3.5-0.8B")
    cfg = create_peft_config(args, "Qwen/Qwen3.5-0.8B")
    wrapped = PeftModelForCausalLMWrapper(model, cfg, add_tokens=True)
    enable_cog_tuning(wrapped)

    trainable = sum(p.numel() for p in wrapped.parameters() if p.requires_grad)
    assert trainable < 10_000_000, (
        f"expected LoRA + new tokens only, got {trainable:,} trainable params"
    )
