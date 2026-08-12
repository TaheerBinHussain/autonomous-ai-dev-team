"""
app/core/utils.py — Helper utilities for parsing LLM outputs safely.
"""

from __future__ import annotations

import json
import re
from typing import Any


def _fix_raw_newlines(text: str) -> str:
    """Replace literal newlines inside JSON string values with \\n so the JSON is valid.

    LLMs often emit:
        "content": "line1
    line2"
    instead of:
        "content": "line1\\nline2"

    We use a state-machine to find characters inside string literals and escape
    any bare newlines/carriage-returns we encounter.
    """
    out: list[str] = []
    in_string = False
    i = 0
    while i < len(text):
        ch = text[i]
        if in_string:
            if ch == "\\":
                # Keep escape sequences intact
                out.append(ch)
                i += 1
                if i < len(text):
                    out.append(text[i])
                    i += 1
                continue
            elif ch == '"':
                in_string = False
                out.append(ch)
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_string = True
                out.append(ch)
            else:
                out.append(ch)
        i += 1
    return "".join(out)


def clean_json_text(text: str) -> str:
    """Extract valid JSON from LLM responses, stripping <think> blocks and markdown fences."""
    if not text:
        return ""
    text = text.strip()

    # 0. Strip Qwen/DeepSeek <think>...</think> chain-of-thought blocks
    text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()

    # 1. Direct parse attempt
    try:
        json.loads(text)
        return text
    except Exception:
        pass

    # 2. Try fixing raw newlines in strings, then parse directly
    fixed = _fix_raw_newlines(text)
    try:
        json.loads(fixed)
        return fixed
    except Exception:
        pass

    # 3. Extract content inside ```json ... ``` or ``` ... ```
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if match:
        extracted = match.group(1).strip()
        # Try as-is
        try:
            json.loads(extracted)
            return extracted
        except Exception:
            pass
        # Try with newline fix
        fixed_extracted = _fix_raw_newlines(extracted)
        try:
            json.loads(fixed_extracted)
            return fixed_extracted
        except Exception:
            pass

    # 4. Find outermost { ... } with brace-counting (handles nested braces)
    brace_depth = 0
    start_idx = None
    for i, ch in enumerate(text):
        if ch == "{":
            if start_idx is None:
                start_idx = i
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
            if brace_depth == 0 and start_idx is not None:
                candidate = text[start_idx : i + 1]
                # Try as-is
                try:
                    json.loads(candidate)
                    return candidate
                except Exception:
                    pass
                # Try with newline fix
                try:
                    fixed_candidate = _fix_raw_newlines(candidate)
                    json.loads(fixed_candidate)
                    return fixed_candidate
                except Exception:
                    pass
                start_idx = None  # reset and keep searching

    return text


def parse_json_safely(text: str, default: Any = None) -> Any:
    """Clean and parse JSON from LLM output, returning default on failure."""
    cleaned = clean_json_text(text)
    try:
        return json.loads(cleaned)
    except Exception:
        return default if default is not None else {}
