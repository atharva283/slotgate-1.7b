"""Evaluate qwen3-tool-router on strictly unseen schemas and output benchmark metrics."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from router.contract import ACTION_TYPES, validate_router_output


def extract_json_object(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse strict JSON output; strip accidental think/code blocks if present for diagnostics."""
    text = raw_text.strip()
    if not text:
        return None, "Empty response"
    # Strict first attempt
    try:
        obj = json.loads(text)
        return (obj, None) if isinstance(obj, dict) else (None, "Top-level JSON is not an object")
    except json.JSONDecodeError as exc:
        return None, f"JSONDecodeError: {exc}"


def _f1_for_label(preds: list[str], golds: list[str], label: str) -> float:
    tp = sum(1 for p, g in zip(preds, golds) if p == label and g == label)
    fp = sum(1 for p, g in zip(preds, golds) if p == label and g != label)
    fn = sum(1 for p, g in zip(preds, golds) if p != label and g == label)
    if tp == 0:
        return 0.0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    return 2 * prec * rec / (prec + rec)


def score_predictions(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute strict JSON validity, schema adherence, tool accuracy, F1, and latency metrics."""
    total = len(records)
    if total == 0:
        raise ValueError("No evaluation records provided.")

    valid_json_count = 0
    schema_valid_count = 0
    action_match_count = 0

    tool_call_total = 0
    tool_name_match = 0
    arg_exact_match = 0

    pred_actions: list[str] = []
    gold_actions: list[str] = []
    latencies: list[float] = []
    failures: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        expected = rec["expected"]
        tools = rec["tools"]
        raw_output = rec["raw_output"]
        latencies.append(float(rec.get("latency_ms", 0.0)))

        gold_type = expected["type"]
        gold_actions.append(gold_type)

        parsed, parse_err = extract_json_object(raw_output)
        if parsed is not None:
            valid_json_count += 1
        else:
            pred_actions.append("__invalid_json__")
            if len(failures) < 25:
                failures.append({"index": idx, "reason": parse_err, "raw": raw_output[:300]})
            continue

        schema_ok, schema_err = validate_router_output(parsed, tools)
        if schema_ok:
            schema_valid_count += 1
        elif len(failures) < 25:
            failures.append({"index": idx, "reason": schema_err, "raw": raw_output[:300]})

        pred_type = parsed.get("type", "__unknown__")
        pred_actions.append(pred_type)

        if pred_type == gold_type:
            action_match_count += 1

        if gold_type == "tool_calls":
            tool_call_total += 1
            if schema_ok and pred_type == "tool_calls":
                gold_calls = expected["calls"]
                pred_calls = parsed["calls"]
                if [c["name"] for c in pred_calls] == [c["name"] for c in gold_calls]:
                    tool_name_match += 1
                    if pred_calls == gold_calls:
                        arg_exact_match += 1

    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))

    per_action_acc: dict[str, float] = {}
    gold_counts = Counter(gold_actions)
    for act in ACTION_TYPES:
        cnt = gold_counts.get(act, 0)
        if cnt > 0:
            matched = sum(1 for p, g in zip(pred_actions, gold_actions) if g == act and p == act)
            per_action_acc[act] = round(matched / cnt * 100, 2)

    return {
        "total_samples": total,
        "valid_json_pct": round(valid_json_count / total * 100, 2),
        "schema_adherence_pct": round(schema_valid_count / total * 100, 2),
        "action_type_accuracy_pct": round(action_match_count / total * 100, 2),
        "tool_selection_accuracy_pct": round(tool_name_match / tool_call_total * 100, 2) if tool_call_total else 0.0,
        "argument_exact_match_pct": round(arg_exact_match / tool_call_total * 100, 2) if tool_call_total else 0.0,
        "missing_params_f1": round(_f1_for_label(pred_actions, gold_actions, "missing_params") * 100, 2),
        "escalate_f1": round(_f1_for_label(pred_actions, gold_actions, "escalate") * 100, 2),
        "no_tool_f1": round(_f1_for_label(pred_actions, gold_actions, "no_tool") * 100, 2),
        "per_action_accuracy_pct": per_action_acc,
        "avg_latency_ms": round(statistics.mean(latencies), 2),
        "p95_latency_ms": round(sorted_lat[p95_idx], 2),
        "sample_failures": failures,
    }


def _run_ollama(model_name: str, messages: list[dict[str, str]], base_url: str) -> tuple[str, float]:
    payload = json.dumps({
        "model": model_name,
        "messages": [m for m in messages if m["role"] != "assistant"],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 256},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return body.get("message", {}).get("content", ""), dt_ms


def _load_transformers_model(model_path: str, load_in_4bit: bool = True) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        load_in_4bit=load_in_4bit if torch.cuda.is_available() else False,
    )
    model.eval()
    return model, tokenizer


def _format_chatml_no_think(messages: list[dict[str, str]]) -> str:
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages if m["role"] != "assistant"]
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _run_transformers(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    prompt_format: str = "chatml_nothink",
) -> tuple[str, float]:
    import torch

    prompt_msgs = [m for m in messages if m["role"] != "assistant"]
    if prompt_format == "chatml_nothink":
        prompt_text = _format_chatml_no_think(prompt_msgs)
    else:
        try:
            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs,
                tokenize=False,
                add_generation_prompt=True,
            )

    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    t0 = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    gen_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return raw_text, dt_ms


def evaluate(
    eval_file: Path,
    backend: str,
    model_name: str,
    ollama_url: str = "http://localhost:11434",
    limit: int = 0,
    max_new_tokens: int = 256,
    load_in_4bit: bool = True,
    prompt_format: str = "chatml_nothink",
    predictions_file: Path | None = None,
) -> dict[str, Any]:
    if predictions_file is not None:
        scored_inputs = json.loads(predictions_file.read_text(encoding="utf-8"))
        report = score_predictions(scored_inputs)
        report["model"] = model_name
        report["backend"] = "predictions_file"
        return report

    rows = [json.loads(line) for line in eval_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit > 0:
        rows = rows[:limit]

    tf_model = tf_tok = None
    if backend == "transformers":
        tf_model, tf_tok = _load_transformers_model(model_name, load_in_4bit=load_in_4bit)

    scored_inputs: list[dict[str, Any]] = []
    for row in rows:
        if backend == "ollama":
            raw_out, lat_ms = _run_ollama(model_name, row["messages"], ollama_url)
        else:
            raw_out, lat_ms = _run_transformers(tf_model, tf_tok, row["messages"], max_new_tokens, prompt_format=prompt_format)
        scored_inputs.append({
            "expected": row["expected"],
            "tools": row["tools"],
            "raw_output": raw_out,
            "latency_ms": lat_ms,
        })

    report = score_predictions(scored_inputs)
    report["model"] = model_name
    report["backend"] = backend
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate qwen3-tool-router on unseen schemas.")
    parser.add_argument("--eval-file", type=Path, default=PROJECT_ROOT / "data" / "processed" / "eval.jsonl")
    parser.add_argument("--backend", choices=["transformers", "ollama"], default="transformers")
    parser.add_argument("--model", required=True, help="HF/local path or Ollama model tag")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate first N samples (0 = all)")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--prompt-format", choices=["chatml_nothink", "hf_template"], default="chatml_nothink")
    parser.add_argument("--predictions-file", type=Path, default=None, help="Score pre-generated eval_predictions.json from Colab")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    report = evaluate(
        eval_file=args.eval_file,
        backend=args.backend,
        model_name=args.model,
        ollama_url=args.ollama_url,
        limit=args.limit,
        max_new_tokens=args.max_new_tokens,
        load_in_4bit=not args.no_4bit,
        prompt_format=args.prompt_format,
        predictions_file=args.predictions_file,
    )
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
