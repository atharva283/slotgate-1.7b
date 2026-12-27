"""Standalone re-parser for Hammer2.1-1.5b native outputs (Table 1 & Table 2)."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

ACTION_TYPES = ("tool_calls", "missing_params", "no_tool", "escalate")
DEFAULT_INPUT = Path("/content/drive/MyDrive/qwen3-tool-router/benchmark_results/hammer_native.json")


def _parse_value(val_str: str) -> Any:
    s = val_str.strip()
    if s in {"true", "false", "null"}:
        return json.loads(s)
    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(s)
        except Exception:
            pass
    return s.strip("\"'")


def _parse_func_call_expr(expr: str) -> dict[str, Any] | None:
    """Parse func_name(k=v, ...) into {'name': ..., 'arguments': {...}}."""
    m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_.\-]*)\s*\((.*)\)\s*$", expr, flags=re.DOTALL)
    if not m:
        return None
    fn_name, raw_args = m.group(1).strip(), m.group(2).strip()
    if not raw_args:
        return {"name": fn_name, "arguments": {}}

    # Use Python AST for rock-solid handling of nested dicts, lists, quotes, bools, numbers
    py_expr = re.sub(r"\btrue\b", "True", raw_args)
    py_expr = re.sub(r"\bfalse\b", "False", py_expr)
    py_expr = re.sub(r"\bnull\b", "None", py_expr)
    try:
        tree = ast.parse(f"_f({py_expr})", mode="eval")
        call_node = tree.body
        if isinstance(call_node, ast.Call):
            args: dict[str, Any] = {}
            for kw in call_node.keywords:
                if kw.arg is not None:
                    args[kw.arg] = ast.literal_eval(kw.value)
            return {"name": fn_name, "arguments": args}
    except Exception:
        pass

    # Fallback regex for simple k=v pairs
    args = {}
    for k, v in re.findall(
        r'([A-Za-z_][A-Za-z0-9_]*)\s*=\s*("(?:\\.|[^"])*"|\'(?:\\.|[^\'])*\'|\[[^\]]*\]|\{[^}]*\}|[^,]+)',
        raw_args,
    ):
        args[k] = _parse_value(v)
    return {"name": fn_name, "arguments": args}


def _strip_wrappers(text: str) -> str:
    txt = text.strip()
    # Strip markdown code fences (```json ... ``` or ``` ... ```)
    fence = re.search(r"```(?:json|python)?\s*([\s\S]*?)\s*```", txt, flags=re.IGNORECASE)
    if fence:
        txt = fence.group(1).strip()
    # Strip <tool_call>...</tool_call> or <functioncall>...</functioncall>
    tc_matches = re.findall(r"<(?:tool_call|functioncall)>\s*([\s\S]*?)\s*</(?:tool_call|functioncall)>", txt, flags=re.IGNORECASE)
    if tc_matches:
        return "\n".join(m.strip() for m in tc_matches)
    # Strip <|im_end|>, <|endoftext|>, etc.
    txt = re.sub(r"<\|[^|]+\|>", "", txt).strip()
    return txt


def _safe_parse_obj(val: Any) -> Any:
    """Parse JSON or Python-literal string (handles single-quoted dicts/lists)."""
    if not isinstance(val, str):
        return val
    s = val.strip()
    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(s)
        except Exception:
            pass
    return None


def _extract_call_item(item: Any) -> dict[str, Any] | None:
    """Extract {'name', 'arguments'} from flat or nested {'type': 'function', 'function': {...}}."""
    if not isinstance(item, dict):
        return None
    fn = item.get("function", item)
    if not isinstance(fn, dict) or "name" not in fn:
        return None
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    args = fn.get("arguments", {})
    if isinstance(args, str):
        parsed_args = _safe_parse_obj(args)
        args = parsed_args if isinstance(parsed_args, dict) else {}
    elif not isinstance(args, dict):
        args = {}
    return {"name": name.strip(), "arguments": args}


def parse_hammer_native(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse Hammer 2.1 native outputs across JSON, Python literals, XML <tool_call>, and [func(k=v)] formats."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, "Empty output"

    txt = _strip_wrappers(raw_text)
    if not txt:
        return None, "Empty after stripping wrappers"

    # 1) Direct JSON or Python literal (dict or list, incl. single-quoted & nested 'function')
    parsed = _safe_parse_obj(txt)
    if isinstance(parsed, list):
        if len(parsed) == 0:
            return {"type": "no_tool", "reason": "Empty tool list from Hammer native"}, None
        calls = [c for item in parsed if (c := _extract_call_item(item)) is not None]
        if calls:
            return {"type": "tool_calls", "calls": calls}, None
    elif isinstance(parsed, dict):
        call = _extract_call_item(parsed)
        if call is not None:
            return {"type": "tool_calls", "calls": [call]}, None
        if parsed.get("type") in ACTION_TYPES:
            return parsed, None

    # 2) Multiple JSON / Python literal objects separated by newlines (e.g., from multiple <tool_call> tags)
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if len(lines) > 1:
        multi_calls = []
        for ln in lines:
            obj = _safe_parse_obj(ln)
            call = _extract_call_item(obj)
            if call is not None:
                multi_calls.append(call)
            else:
                multi_calls = []
                break
        if multi_calls:
            return {"type": "tool_calls", "calls": multi_calls}, None

    # 3) Bracketed empty list inside prose, e.g. "[]"
    if txt in {"[]", "[ ]"}:
        return {"type": "no_tool", "reason": "Empty tool list from Hammer native"}, None

    # 4) Python-style tool calls: [func_name(arg="val", ...), func2(...)]
    bracket_match = re.search(r"\[([\s\S]*)\]", txt)
    if bracket_match:
        inner = bracket_match.group(1).strip()
        if not inner:
            return {"type": "no_tool", "reason": "Empty tool list from Hammer native"}, None
        # Try parsing bracket slice as JSON / Python list literal first
        arr = _safe_parse_obj(bracket_match.group(0))
        if isinstance(arr, list):
            if len(arr) == 0:
                return {"type": "no_tool", "reason": "Empty tool list from Hammer native"}, None
            calls = [c for item in arr if (c := _extract_call_item(item)) is not None]
            if calls:
                return {"type": "tool_calls", "calls": calls}, None
        # Fallback: function-call syntax [func(k=v)]
        parts = re.findall(r"[A-Za-z_][A-Za-z0-9_.\-]*\([^)]*\)", inner)
        calls = [c for p in parts if (c := _parse_func_call_expr(p)) is not None]
        if calls:
            return {"type": "tool_calls", "calls": calls}, None

    # 5) Bare single call: func_name(arg="val")
    bare = _parse_func_call_expr(txt)
    if bare is not None:
        return {"type": "tool_calls", "calls": [bare]}, None

    # 6) Embedded JSON / Python object inside prose
    obj_match = re.search(r"\{\s*['\"](?:type|name|function)['\"]\s*:[\s\S]*\}", txt)
    if obj_match:
        obj = _safe_parse_obj(obj_match.group(0))
        call = _extract_call_item(obj)
        if call is not None:
            return {"type": "tool_calls", "calls": [call]}, None

    return None, f"Unrecognized Hammer native format: {txt[:120]!r}"


def exact_match(pred: dict[str, Any] | None, gold: dict[str, Any]) -> bool:
    if not isinstance(pred, dict) or pred.get("type") != gold["type"]:
        return False
    act = gold["type"]
    if act == "tool_calls":
        return pred.get("calls") == gold["calls"]
    if act == "missing_params":
        return pred.get("tool") == gold["tool"] and sorted(pred.get("missing", [])) == sorted(gold["missing"])
    return True


def prf_for_action(recs: list[dict[str, Any]], act: str) -> tuple[float, float, float]:
    tp = sum(1 for r in recs if (r["parsed"] or {}).get("type") == act and r["expected"]["type"] == act)
    fp = sum(1 for r in recs if (r["parsed"] or {}).get("type") == act and r["expected"]["type"] != act)
    fn = sum(1 for r in recs if (r["parsed"] or {}).get("type") != act and r["expected"]["type"] == act)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r_val = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r_val / (p + r_val) if (p + r_val) else 0.0
    return p, r_val, f1


def bootstrap_ci(recs: list[dict[str, Any]], act: str, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(recs)
    vals = [prf_for_action([recs[i] for i in rng.integers(0, n, size=n)], act)[2] * 100 for _ in range(n_boot)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def reparse_records(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    out = []
    ok_count = 0
    for r in records:
        parsed, err = parse_hammer_native(r.get("raw_output", ""))
        if parsed is not None:
            ok_count += 1
        item = dict(r)
        item["parsed"] = parsed
        item["parse_error"] = err
        out.append(item)
    return out, ok_count


HAMMER_NATIVE_LABEL = "Hammer2.1-1.5b Native tools= (CC-BY-NC-4.0)"


def update_tables(tables_dir: Path, t1_row: dict[str, Any], t2_rows: list[dict[str, Any]]) -> None:
    """Replace Hammer2.1-1.5b Native tools= rows in table1.csv and table2.csv."""
    import pandas as pd

    t1_path = tables_dir / "table1.csv"
    t2_path = tables_dir / "table2.csv"

    if t1_path.exists():
        df1 = pd.read_csv(t1_path)
        df1 = df1[~df1["Model"].astype(str).str.contains("Hammer2.1-1.5b Native tools=", na=False)]
        df1 = pd.concat([df1, pd.DataFrame([t1_row])], ignore_index=True)
        df1.to_csv(t1_path, index=False)
        print(f"Updated -> {t1_path}")
    else:
        print(f"[WARN] Missing {t1_path}; skipped.")

    if t2_path.exists():
        df2 = pd.read_csv(t2_path)
        df2 = df2[~df2["Model"].astype(str).str.contains("Hammer2.1-1.5b Native tools=", na=False)]
        df2 = pd.concat([df2, pd.DataFrame(t2_rows)], ignore_index=True)
        df2.to_csv(t2_path, index=False)
        print(f"Updated -> {t2_path}")
    else:
        print(f"[WARN] Missing {t2_path}; skipped.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-parse Hammer2.1-1.5b native outputs and recompute Table 1 & 2.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to hammer_native.json")
    parser.add_argument("--save-reparsed", type=Path, default=None, help="Optional path to save reparsed JSON")
    parser.add_argument("--update-tables", action="store_true", help="Replace Hammer Native rows in table1.csv & table2.csv")
    parser.add_argument("--tables-dir", type=Path, default=None, help="Directory with table1.csv & table2.csv (defaults to input parent)")
    args = parser.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    e160_raw = data["eval_160"]
    vc_raw = data["voice_clean"]
    vs_raw = data["voice_stt"]

    print("=== First 5 raw_output samples (eval_160) ===")
    for i, r in enumerate(e160_raw[:5]):
        parsed, err = parse_hammer_native(r.get("raw_output", ""))
        print(f"[{i}] gold={r['expected']['type']} | raw={r.get('raw_output', '')!r}")
        print(f"    -> parsed={parsed} | err={err}")

    e160, ok_e = reparse_records(e160_raw)
    vc, ok_c = reparse_records(vc_raw)
    vs, ok_s = reparse_records(vs_raw)
    print(f"\nParse success: eval_160={ok_e}/{len(e160)}, voice_clean={ok_c}/{len(vc)}, voice_stt={ok_s}/{len(vs)}")

    macro_f1 = float(np.mean([prf_for_action(e160, a)[2] for a in ACTION_TYPES]) * 100)
    em_160 = float(np.mean([exact_match(r["parsed"], r["expected"]) for r in e160]) * 100)
    em_clean = float(np.mean([exact_match(r["parsed"], r["expected"]) for r in vc]) * 100)
    em_stt = float(np.mean([exact_match(r["parsed"], r["expected"]) for r in vs]) * 100)

    non_tool_gold = [r for r in e160 if r["expected"]["type"] != "tool_calls"]
    wrong_exec = sum(1 for r in non_tool_gold if (r["parsed"] or {}).get("type") == "tool_calls") / max(1, len(non_tool_gold)) * 100

    lats = [r["latency_ms"] for r in e160 if r.get("latency_ms") is not None]
    p50 = float(np.percentile(lats, 50)) if lats else float("nan")
    p95 = float(np.percentile(lats, 95)) if lats else float("nan")

    print(f"\n=== TABLE 1: {HAMMER_NATIVE_LABEL} ===")
    print(f"Action Macro-F1        : {macro_f1:.2f}%")
    print(f"Unseen-Schema EM %     : {em_160:.2f}%")
    print(f"Clean-Paired EM %      : {em_clean:.2f}%")
    print(f"Real Voice-STT EM %    : {em_stt:.2f}%")
    print(f"Wrong Executions % ↓   : {wrong_exec:.2f}%")
    print(f"p50 / p95 Latency (ms) : {p50:.1f} / {p95:.1f}")
    print("Est. Cost / 1M Calls   : $0.00 (local)")

    t1_row = {
        "Model": HAMMER_NATIVE_LABEL,
        "Action Macro-F1": round(macro_f1, 2),
        "Unseen-Schema EM %": round(em_160, 2),
        "Clean-Paired EM %": round(em_clean, 2),
        "Real Voice-STT EM %": round(em_stt, 2),
        "Wrong Executions % ↓": round(wrong_exec, 2),
        "p50 / p95 Latency (ms)": f"{p50:.1f} / {p95:.1f}",
        "Est. Cost / 1M Calls ($)": "$0.00 (local)",
    }

    t2_rows: list[dict[str, Any]] = []
    print("\n=== TABLE 2: Per-Action Metrics (eval_160 + 95% Bootstrap CI) ===")
    print(f"{'Action':<16} {'Prec %':>8} {'Rec %':>8} {'F1 %':>8} {'95% CI':>16}")
    for act in ACTION_TYPES:
        p, r_val, f1 = prf_for_action(e160, act)
        lo, hi = bootstrap_ci(e160, act)
        print(f"{act:<16} {p*100:>8.2f} {r_val*100:>8.2f} {f1*100:>8.2f}   [{lo:.1f}, {hi:.1f}]")
        t2_rows.append({
            "Model": HAMMER_NATIVE_LABEL,
            "Action": act,
            "Precision %": round(p * 100, 2),
            "Recall %": round(r_val * 100, 2),
            "F1 %": round(f1 * 100, 2),
            "F1 95% CI": f"[{lo:.1f}, {hi:.1f}]",
        })

    if args.save_reparsed:
        out_obj = {"eval_160": e160, "voice_clean": vc, "voice_stt": vs}
        args.save_reparsed.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
        print(f"\nSaved reparsed JSON -> {args.save_reparsed}")

    if args.update_tables:
        update_tables(args.tables_dir or args.input.parent, t1_row, t2_rows)


if __name__ == "__main__":
    main()
