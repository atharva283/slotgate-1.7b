"""Load and normalize open-source Hugging Face function-calling datasets."""

from __future__ import annotations

import ast
import json
import os
import re
from typing import Any

from .augment import is_clean_english
from .contract import normalize_tool_schema, validate_router_output


def _safe_json_loads(val: Any) -> Any:
    if not isinstance(val, str):
        return val
    try:
        return json.loads(val)
    except json.JSONDecodeError:
        return None


def _safe_parse_obj(val: Any) -> Any:
    """Parse JSON or Python-literal string representations safely."""
    if not isinstance(val, str):
        return val
    parsed = _safe_json_loads(val)
    if parsed is not None:
        return parsed
    try:
        return ast.literal_eval(val)
    except (ValueError, SyntaxError):
        return None


def _extract_json_objects(text: str) -> list[dict[str, Any]]:
    """Extract top-level JSON dicts from mixed text using JSONDecoder.raw_decode."""
    decoder = json.JSONDecoder()
    objs: list[dict[str, Any]] = []
    idx = 0
    n = len(text)
    while idx < n:
        pos = text.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, pos)
            if isinstance(obj, dict):
                objs.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = pos + 1
    return objs


def _extract_xlam(row: dict[str, Any]) -> dict[str, Any] | None:
    query = row.get("query", "")
    if not is_clean_english(query):
        return None
    raw_tools = _safe_parse_obj(row.get("tools"))
    raw_answers = _safe_parse_obj(row.get("answers"))
    if not isinstance(raw_tools, list) or not isinstance(raw_answers, list) or not raw_answers:
        return None

    tools = [t for t in (normalize_tool_schema(x) for x in raw_tools) if t is not None]
    if not tools:
        return None

    calls = []
    for ans in raw_answers:
        if not isinstance(ans, dict):
            continue
        name = ans.get("name")
        args = _safe_parse_obj(ans.get("arguments", {}))
        if isinstance(name, str) and isinstance(args, dict):
            calls.append({"name": re.sub(r"\s+", "_", name.strip()), "arguments": args})
    if not calls:
        return None

    output = {"type": "tool_calls", "calls": calls}
    ok, _ = validate_router_output(output, tools)
    if not ok:
        return None

    return {
        "user_query": query.strip(),
        "tools": tools,
        "output": output,
        "domain": "general_api",
        "split_hint": "auto",
        "source": "xlam_60k",
    }


def _extract_glaive_v2(row: dict[str, Any]) -> dict[str, Any] | None:
    system_txt = row.get("system", "")
    chat_txt = row.get("chat", "")
    if not isinstance(system_txt, str) or not isinstance(chat_txt, str):
        return None

    tools = []
    for parsed in _extract_json_objects(system_txt):
        if "name" in parsed:
            norm = normalize_tool_schema(parsed)
            if norm:
                tools.append(norm)
    if not tools:
        return None

    user_match = re.search(r"USER:\s*(.+?)\s*(?:ASSISTANT:|$)", chat_txt, flags=re.DOTALL)
    asst_match = re.search(
        r"ASSISTANT:\s*(.+?)(?:\s*<\|endoftext\|>|\s*FUNCTION RESPONSE:|\s*USER:|$)",
        chat_txt,
        flags=re.DOTALL,
    )
    if not user_match or not asst_match:
        return None

    user_query = user_match.group(1).strip()
    if not is_clean_english(user_query):
        return None

    asst_txt = asst_match.group(1).strip()
    fc_match = re.search(r"<functioncall>\s*(\{.*\})", asst_txt, flags=re.DOTALL)
    if fc_match:
        parsed_call = _safe_parse_obj(fc_match.group(1).strip())
        if not isinstance(parsed_call, dict):
            return None
        name = parsed_call.get("name")
        args = _safe_parse_obj(parsed_call.get("arguments", {}))
        if not isinstance(name, str) or not isinstance(args, dict):
            return None
        output = {
            "type": "tool_calls",
            "calls": [{"name": re.sub(r"\s+", "_", name.strip()), "arguments": args}],
        }
    else:
        output = {"type": "no_tool", "reason": "No provided tool matches the user request"}

    ok, _ = validate_router_output(output, tools)
    if not ok:
        return None

    return {
        "user_query": user_query,
        "tools": tools,
        "output": output,
        "domain": "general_api",
        "split_hint": "auto",
        "source": "glaive_v2",
    }


def _extract_toolace(row: dict[str, Any]) -> dict[str, Any] | None:
    system_txt = row.get("system", "")
    convs = _safe_parse_obj(row.get("conversations", []))
    if not isinstance(system_txt, str) or not isinstance(convs, list) or len(convs) < 2:
        return None

    arr_start = system_txt.find("[{")
    if arr_start == -1:
        arr_start = system_txt.find("[")
    if arr_start == -1:
        return None

    try:
        raw_tools, _ = json.JSONDecoder().raw_decode(system_txt, arr_start)
    except json.JSONDecodeError:
        return None

    if not isinstance(raw_tools, list):
        return None
    tools = [t for t in (normalize_tool_schema(x) for x in raw_tools) if t is not None]
    if not tools:
        return None

    user_msg = next((c.get("value", "") for c in convs if isinstance(c, dict) and c.get("from") in {"user", "human"}), "")
    asst_msg = next((c.get("value", "") for c in convs if isinstance(c, dict) and c.get("from") in {"assistant", "gpt"}), "")
    if not is_clean_english(user_msg) or not isinstance(asst_msg, str):
        return None

    # Handle both function-call syntax [Func Name(k="v")] and natural no-tool refusals
    call_matches = re.findall(r"([A-Za-z_][A-Za-z0-9_.\- ]*?)\(([^()]*)\)", asst_msg)
    if not call_matches:
        return None

    calls = []
    for fn_name, raw_args in call_matches:
        clean_name = re.sub(r"\s+", "_", fn_name.strip())
        args: dict[str, Any] = {}
        if raw_args.strip():
            for part in re.findall(
                r'([A-Za-z_][A-Za-z0-9_]*)\s*=\s*("(?:\\.|[^"])*"|\'(?:\\.|[^\'])*\'|\[[^\]]*\]|\{[^}]*\}|[^,]+)',
                raw_args,
            ):
                k, v = part[0], part[1].strip()
                parsed_v = _safe_parse_obj(v)
                args[k] = parsed_v if parsed_v is not None else v.strip("\"'")
        calls.append({"name": clean_name, "arguments": args})

    output = {"type": "tool_calls", "calls": calls}
    ok, _ = validate_router_output(output, tools)
    if not ok:
        return None

    return {
        "user_query": user_msg.strip(),
        "tools": tools,
        "output": output,
        "domain": "general_api",
        "split_hint": "auto",
        "source": "toolace",
    }


def _extract_hermes(row: dict[str, Any]) -> dict[str, Any] | None:
    raw_tools = _safe_parse_obj(row.get("tools"))
    convs = _safe_parse_obj(row.get("conversations"))
    if not isinstance(raw_tools, list) or not isinstance(convs, list):
        return None

    tools = [t for t in (normalize_tool_schema(x) for x in raw_tools) if t is not None]
    if not tools:
        return None

    user_msg = next((c.get("value", "") for c in convs if isinstance(c, dict) and c.get("from") in {"human", "user"}), "")
    asst_msg = next((c.get("value", "") for c in convs if isinstance(c, dict) and c.get("from") in {"gpt", "assistant"}), "")
    if not is_clean_english(user_msg) or not isinstance(asst_msg, str):
        return None

    tc_blocks = re.findall(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>", asst_msg)
    if not tc_blocks:
        return None

    calls = []
    for block in tc_blocks:
        parsed = _safe_parse_obj(block)
        if not isinstance(parsed, dict):
            continue
        name = parsed.get("name")
        args = _safe_parse_obj(parsed.get("arguments", {}))
        if isinstance(name, str) and isinstance(args, dict):
            calls.append({"name": re.sub(r"\s+", "_", name.strip()), "arguments": args})
    if not calls:
        return None

    output = {"type": "tool_calls", "calls": calls}
    ok, _ = validate_router_output(output, tools)
    if not ok:
        return None

    return {
        "user_query": user_msg.strip(),
        "tools": tools,
        "output": output,
        "domain": "general_api",
        "split_hint": "auto",
        "source": "hermes_fc",
    }


def load_hf_sources(
    max_xlam: int = 12000,
    max_glaive: int = 12000,
    max_toolace: int = 12000,
    max_hermes: int = 4000,
) -> list[dict[str, Any]]:
    """Stream/load HF datasets and return strictly schema-validated English samples."""
    from datasets import load_dataset

    collected: list[dict[str, Any]] = []
    specs = [
        ("glaiveai/glaive-function-calling-v2", "train", max_glaive, _extract_glaive_v2),
        ("Team-ACE/ToolACE", "train", max_toolace, _extract_toolace),
        ("NousResearch/hermes-function-calling-v1", "train", max_hermes, _extract_hermes),
    ]
    if os.environ.get("HF_TOKEN"):
        specs.insert(0, ("Salesforce/xlam-function-calling-60k", "train", max_xlam, _extract_xlam))

    for repo_id, split_name, limit, extractor in specs:
        if limit <= 0:
            continue
        try:
            ds = load_dataset(repo_id, split=split_name, streaming=True)
        except Exception as exc:
            print(f"[WARN] Skipping {repo_id}: {exc}")
            continue

        count = 0
        for row in ds:
            item = extractor(row)
            if item is not None:
                collected.append(item)
                count += 1
                if count >= limit:
                    break
        print(f"[INFO] Loaded {count} validated samples from {repo_id}")

    return collected
