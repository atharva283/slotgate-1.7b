"""Tests for evaluation scoring metrics and Colab notebook validity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "eval"))

from evaluate import evaluate, score_predictions
from router.synthetic_data import BUSINESS_TOOLS


def test_score_predictions_metrics(tmp_path: Path) -> None:
    tools = [BUSINESS_TOOLS["get_order_status"], BUSINESS_TOOLS["initiate_refund"]]
    records = [
        {
            "expected": {"type": "tool_calls", "calls": [{"name": "get_order_status", "arguments": {"order_id": "9821"}}]},
            "tools": tools,
            "raw_output": '{"type":"tool_calls","calls":[{"name":"get_order_status","arguments":{"order_id":"9821"}}]}',
            "latency_ms": 42.0,
        },
        {
            "expected": {"type": "missing_params", "tool": "initiate_refund", "missing": ["order_id"]},
            "tools": tools,
            "raw_output": '{"type":"missing_params","tool":"initiate_refund","missing":["order_id"]}',
            "latency_ms": 38.0,
        },
        {
            "expected": {"type": "escalate", "reason": "Policy override"},
            "tools": tools,
            "raw_output": '{"type":"escalate","reason":"Needs manual review"}',
            "latency_ms": 50.0,
        },
        {
            "expected": {"type": "no_tool", "reason": "No weather tool"},
            "tools": tools,
            "raw_output": "not json",
            "latency_ms": 30.0,
        },
    ]

    report = score_predictions(records)
    assert report["total_samples"] == 4
    assert report["valid_json_pct"] == 75.0
    assert report["schema_adherence_pct"] == 75.0
    assert report["action_type_accuracy_pct"] == 75.0
    assert report["tool_selection_accuracy_pct"] == 100.0
    assert report["argument_exact_match_pct"] == 100.0
    assert report["missing_params_f1"] == 100.0
    assert report["escalate_f1"] == 100.0
    assert report["no_tool_f1"] == 0.0

    pred_file = tmp_path / "preds.json"
    pred_file.write_text(json.dumps(records), encoding="utf-8")
    cli_report = evaluate(
        eval_file=tmp_path / "unused.jsonl",
        backend="transformers",
        model_name="qwen3-tool-router-1.7b",
        predictions_file=pred_file,
    )
    assert cli_report["backend"] == "predictions_file"
    assert cli_report["valid_json_pct"] == 75.0


def test_colab_notebook_structure() -> None:
    nb_path = PROJECT_ROOT / "notebooks" / "train_qwen3_router.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8

    joined_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    for required_token in (
        "Qwen/Qwen3-1.7B",
        "FastLanguageModel",
        "SFTTrainer",
        "train_on_responses_only",
        "drive.mount",
        "save_pretrained_gguf",
        "q4_k_m",
    ):
        assert required_token in joined_src, f"Missing {required_token} in notebook"
