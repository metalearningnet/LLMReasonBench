#!/usr/bin/env python
"""Manifest-driven multi-model evaluation comparison.

Runs ``src/eval.py`` once per model in an isolated subprocess (same dataset,
seed, and sample subset), then aggregates per-model accuracy with Wilson 95% CIs
and pairwise McNemar significance tests on the matched samples.

Manifest format (JSON)::

    {
      "defaults": {"dataset": "gsm8k", "num_test": 100, "seed": 42},
      "models": [
        {"id": "base", "model": "/path/to/model", "parameter_efficient_mode": "none"},
        {"id": "md", "model": "targets/md"}
      ]
    }
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "conf"))

from config import logger  # noqa: E402
from eval import mcnemar_test, wilson_interval  # noqa: E402


def run_model(entry: dict, defaults: dict, output_dir: Path) -> dict:
    model_id = entry["id"]
    out_dir = output_dir / model_id
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, str(ROOT / "src" / "eval.py"),
        "--model", entry["model"],
        "--dataset", str(entry.get("dataset") or defaults.get("dataset")),
        "--num-test", str(entry.get("num_test", defaults.get("num_test", 100))),
        "--seed", str(entry.get("seed", defaults.get("seed", 42))),
        "--parameter_efficient_mode", str(entry.get("parameter_efficient_mode", "none")),
        "--output_dir", str(out_dir),
    ]
    for flag, key in (("--config", "config"), ("--dtype", "dtype"),
                      ("--min-accuracy", "min_accuracy"), ("--num-samples", "num_samples"),
                      ("--temperature", "temperature"), ("--backend", "backend"),
                      ("--ckpt-path", "ckpt_path"), ("--md-settings", "md_settings"),
                      ("--repetition-penalty", "repetition_penalty")):
        val = entry.get(key) or defaults.get(key)
        if val is not None:
            cmd += [flag, str(val)]

    logger.info(f"[{model_id}] running: {' '.join(cmd[1:])}")
    subprocess.run(cmd, check=False, cwd=ROOT)

    files = sorted(out_dir.rglob("*_results.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        logger.error(f"[{model_id}] no results file produced under {out_dir}")
        return None
    with open(files[-1], encoding="utf-8") as f:
        return json.load(f)


def aggregate_results(model_results: dict) -> dict:
    """Per-model accuracy + Wilson CI and pairwise McNemar on matched samples."""
    summary = {}
    for mid, res in model_results.items():
        preds = res.get("predictions", [])
        pass0 = [p for p in preds if p.get("sample_index", 0) == 0]
        correct = sum(1 for p in pass0 if p.get("result") == "correct")
        n = len(pass0)
        lo, hi = wilson_interval(correct, n)
        summary[mid] = {
            "accuracy": round(correct / n, 4) if n else 0.0,
            "correct": correct,
            "n": n,
            "wilson_ci_95": [round(lo, 4), round(hi, 4)],
        }

    ids = list(model_results.keys())
    pairs = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            pa = {str(p["input"]): p.get("result") == "correct"
                  for p in model_results[a]["predictions"] if p.get("sample_index", 0) == 0}
            pb = {str(p["input"]): p.get("result") == "correct"
                  for p in model_results[b]["predictions"] if p.get("sample_index", 0) == 0}
            common = [k for k in pa if k in pb]
            if len(common) >= 2:
                stat, pval = mcnemar_test([pa[k] for k in common], [pb[k] for k in common])
                pairs.append({
                    "a": a, "b": b, "n_matched": len(common),
                    "mcnemar_statistic": round(stat, 4),
                    "p_value": round(pval, 6),
                    "significant": pval < 0.05,
                })
    return {"models": summary, "pairs": pairs}


def print_tables(aggregated: dict) -> None:
    header = f"{'model':24s} {'acc':>8s} {'n':>4s} {'95% CI':>18s}"
    print(header)
    print("-" * len(header))
    for mid, s in aggregated["models"].items():
        ci = f"[{s['wilson_ci_95'][0]:.3f}, {s['wilson_ci_95'][1]:.3f}]"
        print(f"{mid:24s} {s['accuracy']:8.4f} {s['n']:4d} {ci:>18s}")
    if aggregated["pairs"]:
        print()
        print("Pairwise McNemar (matched samples):")
        for p in aggregated["pairs"]:
            sig = "*" if p["significant"] else ""
            print(f"  {p['a']:24s} vs {p['b']:24s} n={p['n_matched']:4d} "
                  f"p={p['p_value']:.4f}{sig}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Manifest-driven model comparison")
    parser.add_argument("--manifest", required=True, help="Path to the comparison manifest JSON")
    parser.add_argument("--output-dir", default=str(ROOT / "output" / "compare_eval"))
    args = parser.parse_args()

    with open(args.manifest, encoding="utf-8") as f:
        manifest = json.load(f)
    defaults = manifest.get("defaults", {})
    models = manifest.get("models", [])
    if not models:
        logger.error("Manifest contains no models")
        return 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for entry in models:
        res = run_model(entry, defaults, output_dir)
        if res is None:
            logger.error(f"Model {entry['id']} produced no results; continuing with the rest")
            continue
        results[entry["id"]] = res

    if not results:
        logger.error("No model results available")
        return 1

    aggregated = aggregate_results(results)
    print_tables(aggregated)

    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(aggregated, f, ensure_ascii=False, indent=2)
    logger.info(f"Aggregated results saved to {output_dir / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
