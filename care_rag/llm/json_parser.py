from __future__ import annotations

import json
import re
from typing import Any


def parse_json_object(text: str) -> dict[str, Any]:
    if not text:
        raise ValueError("Empty LLM response.")

    text = text.strip()

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in LLM response: {text[:300]}")

    obj = json.loads(match.group(0))

    if not isinstance(obj, dict):
        raise ValueError("Parsed JSON is not an object.")

    return obj
