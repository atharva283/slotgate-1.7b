"""qwen3-tool-router core package."""

from .contract import (
    ACTION_TYPES,
    SYSTEM_PROMPT_TEMPLATE,
    build_messages,
    build_system_prompt,
    normalize_tool_schema,
    validate_router_output,
)

__all__ = [
    "ACTION_TYPES",
    "SYSTEM_PROMPT_TEMPLATE",
    "build_messages",
    "build_system_prompt",
    "normalize_tool_schema",
    "validate_router_output",
]
