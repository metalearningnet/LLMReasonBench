#!/usr/bin/env python
"""Run a test-time learning evaluation (EvoLib-style evolving library).

Loads a standard HuggingFace model, builds the requested dataset, then runs
``test_time.evaluate_test_time``: the model solves the dataset **in order**
while conditioning on, and updating, an evolving library of abstractions. The
output is the test-time learning curve (per-problem / running accuracy).

Example::

    .venv/bin/python scripts/test_time_eval.py \
        --model Qwen/Qwen3.5-0.8B \
        --dataset gsm8k \
        --num-problems 100 \
        --max-entries 64 --retrieval-k 3

Note: this loads a *standard* HF checkpoint (no PEFT/reserved-MD wiring). To
compare against MD's TTT memory, load the MD checkpoint through the reserved
``targets/md`` path in ``src/eval.py`` and pass its generate callable here.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "conf"))

from config import load_datasets_config, logger  # noqa: E402
from dataset import DATASET_MAP  # noqa: E402
from preprocess import DataConfig  # noqa: E402
from test_time import (  # noqa: E402
    EvolvingLibrary,
    evaluate_test_time,
    make_llm_reflect,
    make_self_consistency_reward,
)
from scoring import clean_for_scoring  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="HF model name or path")
    p.add_argument("--dataset", required=True, help="dataset key in conf/datasets.yaml")
    p.add_argument("--split", default="test", choices=["train", "test"])
    p.add_argument("--num-problems", type=int, default=None, help="cap the sequence length")
    p.add_argument("--max-entries", type=int, default=64)
    p.add_argument("--retrieval-k", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--embed", action="store_true", help="use model-embedding retrieval (else lexical)")
    p.add_argument("--llm-reflect", action="store_true", help="LLM-distilled reflection (else template)")
    p.add_argument("--self-consistency", type=int, default=0, help="N>0: self-consistency reward with N samples")
    p.add_argument("--output", default=None, help="optional JSON path for the full curve")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    import torch  # deferred so --help works without torch

    torch.manual_seed(args.seed)

    # --- dataset ------------------------------------------------------------
    datasets_config = load_datasets_config()
    if args.dataset not in datasets_config:
        raise SystemExit(f"Unknown dataset '{args.dataset}'. Available: {sorted(datasets_config)}")
    data_class = DATASET_MAP[args.dataset]
    data_config = DataConfig()
    data_config.dataset = datasets_config[args.dataset]
    dataset = data_class(args.dataset, args.split, config=data_config)
    logger.info(f"Loaded {args.dataset}/{args.split}: {len(dataset)} examples")

    # --- model + tokenizer --------------------------------------------------
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model).to(args.device)
    model.eval()

    def generate(prompt: str) -> str:
        inputs = tokenizer(prompt, return_tensors="pt").to(args.device)
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        new = out[0][inputs["input_ids"].shape[1]:]
        return tokenizer.decode(new, skip_special_tokens=True)

    # --- fidelity upgrades ---------------------------------------------------
    embed_fn = None
    if args.embed:
        def embed_fn(text: str):
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(args.device)
            with torch.no_grad():
                emb = model.get_input_embeddings()(inputs["input_ids"])
            return emb.mean(dim=1)[0].cpu().tolist()

    reflect = make_llm_reflect(generate) if args.llm_reflect else None

    reward_fn = None
    if args.self_consistency and args.self_consistency > 0:
        reward_fn = make_self_consistency_reward(
            generate, n_samples=args.self_consistency, extract_answer=dataset.extract_answer
        )

    # Unify scoring with the main eval path: pre-clean with the same extractor
    # eval.py uses (scoring.clean_for_scoring), then fall back to dataset.is_correct.
    dataset_type = dataset.get_answer_type()
    def is_correct(completion: str, gold: str) -> bool:
        cleaned = clean_for_scoring(completion, dataset_type)
        return dataset.is_correct(cleaned, gold)

    # --- run the test-time learning loop ------------------------------------
    library = EvolvingLibrary(
        max_entries=args.max_entries, retrieval_k=args.retrieval_k, embed_fn=embed_fn
    )
    result = evaluate_test_time(
        generate, dataset, library=library, max_problems=args.num_problems,
        reflect=reflect, reward_fn=reward_fn, is_correct=is_correct,
    )

    # --- report -------------------------------------------------------------
    n = result["n"]
    half = n // 2 or 1
    first_half = sum(result["curve"][:half]) / half
    second_half = sum(result["curve"][half:]) / (n - half) if n > half else float("nan")

    print(f"\nTest-time learning curve ({args.dataset}, n={n})")
    print(f"  final accuracy       : {result['accuracy']:.4f}")
    print(f"  first-half accuracy  : {first_half:.4f}")
    print(f"  second-half accuracy : {second_half:.4f}")
    print(f"  delta (2nd - 1st)    : {second_half - first_half:+.4f}")
    print(f"  library size         : {result['library_size']}")

    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2, default=str))
        print(f"  curve saved to       : {args.output}")


if __name__ == "__main__":
    main()
