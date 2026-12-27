"""Build strictly validated, unseen-schema split train.jsonl and eval.jsonl datasets."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from router.augment import apply_voice_stt_noise, inject_distractor_tools, tool_signature
from router.contract import build_messages, validate_router_output
from router.hf_loaders import load_hf_sources
from router.synthetic_data import BUSINESS_TOOLS, EVAL_ONLY_TOOL_NAMES, generate_curated_samples


def _primary_signature(sample: dict[str, Any]) -> str:
    """Identify the primary tool schema(s) used by a sample for strict train/eval isolation."""
    out = sample["output"]
    tool_map = {t["name"]: t for t in sample["tools"]}
    if out["type"] == "tool_calls":
        sigs = sorted(tool_signature(tool_map[c["name"]]) for c in out["calls"] if c["name"] in tool_map)
        return "|".join(sigs) if sigs else "unknown"
    if out["type"] == "missing_params":
        tool = tool_map.get(out["tool"])
        return tool_signature(tool) if tool else "unknown"
    # For no_tool / escalate, signature is the toolset signature
    sigs = sorted(tool_signature(t) for t in sample["tools"])
    return "set:" + "|".join(sigs[:3])


def _expand_curated_pool(
    base_samples: list[dict[str, Any]],
    target_train_curated: int,
    target_eval_curated: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Expand curated samples with distractor-tool and Voice-STT augmentations."""
    train_base = [s for s in base_samples if s["split_hint"] == "train"]
    eval_base = [s for s in base_samples if s["split_hint"] == "eval"]

    train_distractors = [t for name, t in BUSINESS_TOOLS.items() if name not in EVAL_ONLY_TOOL_NAMES]
    eval_distractors = [t for name, t in BUSINESS_TOOLS.items() if name in EVAL_ONLY_TOOL_NAMES]

    def _augment_list(pool: list[dict[str, Any]], target: int, distractors: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        idx = 0
        while len(out) < target and pool:
            src = pool[idx % len(pool)]
            idx += 1
            query = src["user_query"]
            if rng.random() < 0.25:
                allow_digits = src["output"]["type"] in {"tool_calls", "missing_params"} and src["domain"] == "ecommerce"
                query = apply_voice_stt_noise(query, rng, allow_spoken_digits=allow_digits)
            tools = inject_distractor_tools(src["tools"], distractors, rng, min_total=4, max_total=8)
            item = dict(src)
            item["user_query"] = query
            item["tools"] = tools
            out.append(item)
        return out

    return (
        _augment_list(train_base, target_train_curated, train_distractors),
        _augment_list(eval_base, target_eval_curated, eval_distractors),
    )


def build_datasets(
    output_dir: Path,
    target_train: int = 30000,
    target_eval: int = 1200,
    offline_only: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble, validate, split by unseen tool schemas, and write train/eval JSONL files."""
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    curated = generate_curated_samples(seed=seed)

    if offline_only:
        train_curated, eval_curated = _expand_curated_pool(
            curated,
            target_train_curated=min(target_train, 600),
            target_eval_curated=min(target_eval, 120),
            rng=rng,
        )
        hf_samples: list[dict[str, Any]] = []
    else:
        curated_train_target = max(4000, int(target_train * 0.22))
        curated_eval_target = max(250, int(target_eval * 0.25))
        train_curated, eval_curated = _expand_curated_pool(
            curated,
            target_train_curated=curated_train_target,
            target_eval_curated=curated_eval_target,
            rng=rng,
        )
        hf_samples = load_hf_sources(
            max_xlam=max(1000, int(target_train * 0.40)),
            max_glaive=max(1000, int(target_train * 0.40)),
            max_toolace=max(1000, int(target_train * 0.35)),
            max_hermes=max(500, int(target_train * 0.15)),
        )

    # Split HF samples strictly by tool schema signature so eval schemas are unseen in train
    hf_eval_target = max(0, target_eval - len(eval_curated))
    by_sig: dict[str, list[dict[str, Any]]] = {}
    for s in hf_samples:
        by_sig.setdefault(_primary_signature(s), []).append(s)

    sigs = list(by_sig.keys())
    rng.shuffle(sigs)

    hf_eval: list[dict[str, Any]] = []
    hf_train: list[dict[str, Any]] = []
    for sig in sigs:
        bucket = by_sig[sig]
        if len(hf_eval) < hf_eval_target and len(bucket) <= 25:
            hf_eval.extend(bucket)
        else:
            hf_train.extend(bucket)

    hf_eval = hf_eval[:hf_eval_target]

    # Collect distractor pool from HF tools + train business tools
    hf_tool_pool = [
        t
        for s in hf_train[:2000]
        for t in s["tools"]
    ][:300]
    train_distractors = [t for name, t in BUSINESS_TOOLS.items() if name not in EVAL_ONLY_TOOL_NAMES] + hf_tool_pool

    # Augment HF train samples with Voice-STT noise (12%) & shuffled distractors
    augmented_hf_train: list[dict[str, Any]] = []
    for s in hf_train:
        item = dict(s)
        if rng.random() < 0.12:
            item["user_query"] = apply_voice_stt_noise(item["user_query"], rng)
        if len(item["tools"]) < 5 and train_distractors:
            item["tools"] = inject_distractor_tools(item["tools"], train_distractors, rng, min_total=4, max_total=8)
        augmented_hf_train.append(item)

    all_train = train_curated + augmented_hf_train
    rng.shuffle(all_train)
    all_train = all_train[:target_train]

    all_eval = eval_curated + hf_eval
    rng.shuffle(all_eval)
    all_eval = all_eval[:target_eval]

    # Enforce strict zero schema overlap between train and eval
    train_sigs = {_primary_signature(s) for s in all_train}
    all_eval = [s for s in all_eval if _primary_signature(s) not in train_sigs]

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Counter[str]:
        action_counts: Counter[str] = Counter()
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                ok, err = validate_router_output(row["output"], row["tools"])
                if not ok:
                    continue
                record = {
                    "messages": build_messages(row["user_query"], row["tools"], row["output"]),
                    "tools": row["tools"],
                    "expected": row["output"],
                    "user_query": row["user_query"],
                    "domain": row["domain"],
                    "source": row["source"],
                    "schema_sig": _primary_signature(row),
                }
                f.write(json.dumps(record, ensure_ascii=True) + "\n")
                action_counts[row["output"]["type"]] += 1
        return action_counts

    train_counts = _write_jsonl(output_dir / "train.jsonl", all_train)
    eval_counts = _write_jsonl(output_dir / "eval.jsonl", all_eval)

    stats = {
        "train_total": sum(train_counts.values()),
        "eval_total": sum(eval_counts.values()),
        "train_actions": dict(train_counts),
        "eval_actions": dict(eval_counts),
        "offline_only": offline_only,
        "seed": seed,
    }
    (output_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build qwen3-tool-router train/eval datasets.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--target-train", type=int, default=30000)
    parser.add_argument("--target-eval", type=int, default=1200)
    parser.add_argument("--offline-only", action="store_true", help="Skip Hugging Face downloads (fast local test)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = build_datasets(
        output_dir=args.output_dir,
        target_train=args.target_train,
        target_eval=args.target_eval,
        offline_only=args.offline_only,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
