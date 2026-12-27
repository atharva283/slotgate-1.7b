"""Strict JSON output contract, tool schema normalization, and prompt formatting."""

from __future__ import annotations

import json
import re
from typing import Any

from jsonschema import Draft7Validator, ValidationError

ACTION_TYPES = ("tool_calls", "missing_params", "no_tool", "escalate")

SYSTEM_PROMPT_TEMPLATE = (
    "You are a strict JSON Tool-Router engine. "
    "Analyze the user's request against the available tools below and output ONLY a single valid JSON object "
    "matching one of these 4 formats (no markdown, no explanation, no extra text):\n"
    '1) {"type":"tool_calls","calls":[{"name":"<tool_name>","arguments":{...}}]}\n'
    '2) {"type":"missing_params","tool":"<tool_name>","missing":["<param1>"]}\n'
    '3) {"type":"no_tool","reason":"<short_reason>"}\n'
    '4) {"type":"escalate","reason":"<short_reason>"}\n\n'
    "Rules:\n"
    "- Use tool_calls only when a matching tool exists and all required parameters are present.\n"
    "- Use missing_params when intent clearly matches a tool but required parameter(s) are missing.\n"
    "- Use no_tool when no available tool matches the request.\n"
    "- Use escalate when the request requires complex reasoning, policy judgment, or is too ambiguous.\n\n"
    "Available tools:\n{tools_json}"
)

_ALLOWED_SCHEMA_TYPES = {"string", "number", "integer", "boolean", "array", "object", "null"}
_TYPE_ALIASES = {
    "str": "string",
    "text": "string",
    "int": "integer",
    "float": "number",
    "double": "number",
    "bool": "boolean",
    "list": "array",
    "dict": "object",
    "map": "object",
}


def _normalize_param_schema(param: Any) -> dict[str, Any]:
    if not isinstance(param, dict):
        return {"type": "string"}
    out = dict(param)
    raw_type = out.get("type", "string")
    if isinstance(raw_type, str):
        lowered = raw_type.strip().lower()
        normalized = _TYPE_ALIASES.get(lowered, lowered)
        out["type"] = normalized if normalized in _ALLOWED_SCHEMA_TYPES else "string"
    elif isinstance(raw_type, list):
        cleaned = []
        for t in raw_type:
            if isinstance(t, str):
                mapped = _TYPE_ALIASES.get(t.strip().lower(), t.strip().lower())
                if mapped in _ALLOWED_SCHEMA_TYPES:
                    cleaned.append(mapped)
        out["type"] = cleaned or "string"
    else:
        out["type"] = "string"

    if out.get("type") == "array" and "items" in out and isinstance(out["items"], dict):
        out["items"] = _normalize_param_schema(out["items"])
    if out.get("type") == "object" and isinstance(out.get("properties"), dict):
        out["properties"] = {
            k: _normalize_param_schema(v) for k, v in out["properties"].items()
        }
    return out


def normalize_tool_schema(raw_tool: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize diverse tool definitions into a uniform OpenAI-like function schema."""
    if not isinstance(raw_tool, dict):
        return None
    if raw_tool.get("type") == "function" and isinstance(raw_tool.get("function"), dict):
        fn = raw_tool["function"]
    else:
        fn = raw_tool

    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    name = re.sub(r"\s+", "_", name.strip())

    description = fn.get("description", "")
    if not isinstance(description, str):
        description = str(description)
    description = " ".join(description.split())

    params = fn.get("parameters") or fn.get("arguments") or {}
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except json.JSONDecodeError:
            params = {}
    if not isinstance(params, dict):
        params = {}

    if "properties" in params and isinstance(params["properties"], dict):
        raw_props = params["properties"]
        raw_required = params.get("required", [])
    else:
        # Handle flat parameter map format like {"order_id": {"type": "str", ...}}
        raw_props = {
            k: v
            for k, v in params.items()
            if k not in {"type", "required", "additionalProperties"} and isinstance(v, dict)
        }
        raw_required = params.get("required", [])

    props: dict[str, dict[str, Any]] = {}
    inferred_required: list[str] = []
    for k, v in raw_props.items():
        if not isinstance(k, str) or not k.strip():
            continue
        clean_k = k.strip()
        props[clean_k] = _normalize_param_schema(v)
        if isinstance(v, dict) and v.get("required") is True:
            inferred_required.append(clean_k)
            props[clean_k].pop("required", None)

    required: list[str] = []
    if isinstance(raw_required, list):
        for r in raw_required:
            if isinstance(r, str) and r in props and r not in required:
                required.append(r)
    for r in inferred_required:
        if r in props and r not in required:
            required.append(r)

    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": props,
            "required": required,
            "additionalProperties": False,
        },
    }


def build_system_prompt(tools: list[dict[str, Any]]) -> str:
    """Render the compact system prompt with serialized tool schemas."""
    tools_json = json.dumps(tools, ensure_ascii=True, separators=(",", ":"))
    return SYSTEM_PROMPT_TEMPLATE.replace("{tools_json}", tools_json)


def build_messages(
    user_query: str,
    tools: list[dict[str, Any]],
    assistant_output: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Build ChatML-compatible messages list (non-thinking Qwen3 SFT ready)."""
    messages = [
        {"role": "system", "content": build_system_prompt(tools)},
        {"role": "user", "content": user_query.strip()},
    ]
    if assistant_output is not None:
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(assistant_output, ensure_ascii=True, separators=(",", ":")),
            }
        )
    return messages


def _validate_tool_call(call: Any, tool_map: dict[str, dict[str, Any]]) -> str | None:
    if not isinstance(call, dict):
        return "Each call must be a JSON object"
    if set(call.keys()) != {"name", "arguments"}:
        return f"Call keys must be exactly {{'name', 'arguments'}}, got {set(call.keys())}"
    name = call.get("name")
    args = call.get("arguments")
    if not isinstance(name, str) or name not in tool_map:
        return f"Unknown tool name: {name!r}"
    if not isinstance(args, dict):
        return f"Arguments for {name!r} must be an object"

    schema = tool_map[name]["parameters"]
    try:
        Draft7Validator(schema).validate(args)
    except ValidationError as exc:
        return f"Schema validation failed for {name!r}: {exc.message}"
    return None


def validate_router_output(
    output: Any,
    tools: list[dict[str, Any]],
) -> tuple[bool, str | None]:
    """Validate an output payload against the 4-action contract and tool schemas."""
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except json.JSONDecodeError as exc:
            return False, f"Invalid JSON: {exc}"

    if not isinstance(output, dict):
        return False, "Output must be a JSON object"

    action_type = output.get("type")
    if action_type not in ACTION_TYPES:
        return False, f"Invalid type {action_type!r}; expected one of {ACTION_TYPES}"

    tool_map = {t["name"]: t for t in tools if isinstance(t, dict) and "name" in t}

    if action_type == "tool_calls":
        if set(output.keys()) != {"type", "calls"}:
            return False, "tool_calls must have exact keys {'type', 'calls'}"
        calls = output.get("calls")
        if not isinstance(calls, list) or not calls:
            return False, "calls must be a non-empty list"
        for call in calls:
            err = _validate_tool_call(call, tool_map)
            if err:
                return False, err
        return True, None

    if action_type == "missing_params":
        if set(output.keys()) != {"type", "tool", "missing"}:
            return False, "missing_params must have exact keys {'type', 'tool', 'missing'}"
        tool_name = output.get("tool")
        missing = output.get("missing")
        if not isinstance(tool_name, str) or tool_name not in tool_map:
            return False, f"Unknown tool in missing_params: {tool_name!r}"
        if not isinstance(missing, list) or not missing or not all(isinstance(m, str) and m for m in missing):
            return False, "missing must be a non-empty list of strings"
        valid_params = set(tool_map[tool_name]["parameters"].get("properties", {}).keys())
        unknown_missing = [m for m in missing if m not in valid_params]
        if unknown_missing:
            return False, f"missing lists unknown params {unknown_missing} for {tool_name!r}"
        return True, None

    # no_tool or escalate
    if set(output.keys()) != {"type", "reason"}:
        return False, f"{action_type} must have exact keys {{'type', 'reason'}}"
    reason = output.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return False, f"{action_type} reason must be a non-empty string"
    return True, None
