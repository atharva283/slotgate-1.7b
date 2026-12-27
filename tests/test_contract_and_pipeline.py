"""Tests for strict JSON contract validation, augmentations, and offline dataset build."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from build_dataset import build_datasets
from router.augment import apply_voice_stt_noise, is_clean_english
from router.contract import normalize_tool_schema, validate_router_output
from router.synthetic_data import BUSINESS_TOOLS, generate_curated_samples


def test_contract_validation_all_four_types() -> None:
    tools = [BUSINESS_TOOLS["get_order_status"], BUSINESS_TOOLS["initiate_refund"]]

    assert validate_router_output(
        {"type": "tool_calls", "calls": [{"name": "get_order_status", "arguments": {"order_id": "9821"}}]},
        tools,
    ) == (True, None)

    assert validate_router_output(
        {"type": "missing_params", "tool": "initiate_refund", "missing": ["order_id"]},
        tools,
    ) == (True, None)

    assert validate_router_output(
        {"type": "no_tool", "reason": "No matching tool"},
        tools,
    ) == (True, None)

    assert validate_router_output(
        {"type": "escalate", "reason": "Requires policy judgment"},
        tools,
    ) == (True, None)


def test_contract_rejects_invalid_outputs() -> None:
    tools = [BUSINESS_TOOLS["get_order_status"]]

    ok, _ = validate_router_output(
        {"type": "tool_calls", "calls": [{"name": "unknown_fn", "arguments": {}}]},
        tools,
    )
    assert not ok

    ok, _ = validate_router_output(
        {"type": "tool_calls", "calls": [{"name": "get_order_status", "arguments": {}}]},
        tools,
    )
    assert not ok

    ok, _ = validate_router_output(
        {"type": "missing_params", "tool": "get_order_status", "missing": ["nonexistent_arg"]},
        tools,
    )
    assert not ok

    ok, _ = validate_router_output("not valid json {", tools)
    assert not ok


def test_schema_normalization_and_voice_noise() -> None:
    norm = normalize_tool_schema({
        "type": "function",
        "function": {
            "name": "my test tool",
            "description": "Checks   something",
            "parameters": {
                "order_id": {"type": "str", "required": True},
                "count": {"type": "int"},
            },
        },
    })
    assert norm is not None
    assert norm["name"] == "my_test_tool"
    assert norm["parameters"]["properties"]["order_id"]["type"] == "string"
    assert norm["parameters"]["properties"]["count"]["type"] == "integer"
    assert norm["parameters"]["required"] == ["order_id"]

    rng = random.Random(7)
    noisy = apply_voice_stt_noise("Check order 9821 right now!", rng, allow_spoken_digits=True)
    assert is_clean_english(noisy)
    assert "!" not in noisy


def test_curated_samples_and_offline_build(tmp_path: Path) -> None:
    samples = generate_curated_samples(seed=42)
    assert len(samples) >= 50
    for s in samples:
        ok, err = validate_router_output(s["output"], s["tools"])
        assert ok, err

    stats = build_datasets(
        output_dir=tmp_path,
        target_train=200,
        target_eval=40,
        offline_only=True,
        seed=42,
    )
    assert stats["train_total"] == 200
    assert stats["eval_total"] == 40
    assert set(stats["train_actions"].keys()) == {"tool_calls", "missing_params", "no_tool", "escalate"}
    assert set(stats["eval_actions"].keys()) == {"tool_calls", "missing_params", "no_tool", "escalate"}

    train_sigs = {
        json.loads(line)["schema_sig"]
        for line in (tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines()
    }
    eval_sigs = {
        json.loads(line)["schema_sig"]
        for line in (tmp_path / "eval.jsonl").read_text(encoding="utf-8").splitlines()
    }
    assert train_sigs.isdisjoint(eval_sigs)
