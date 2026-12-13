import json
import re


RULE_LINE = re.compile(r"^-+\s*(.+)")
CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
SMART_QUOTES = {
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u201f": '"',
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201b": "'",
}


def _strip_code_fences(text: str) -> str:
    matches = CODE_FENCE_RE.findall(text)
    if matches:
        return matches[-1].strip()
    return text


def _normalize_quotes(text: str) -> str:
    return "".join(SMART_QUOTES.get(ch, ch) for ch in text)


def _remove_trailing_commas(text: str) -> str:
    return TRAILING_COMMA_RE.sub(r"\1", text)


def _json_loads_lenient(s: str):
    s = s.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        pass

    cleaned = _remove_trailing_commas(_normalize_quotes(s))
    try:
        return json.loads(cleaned)
    except Exception:
        return None


def _balanced_json_arrays(text: str):
    arrays = []
    stack = []
    for i, ch in enumerate(text):
        if ch == "[":
            stack.append(i)
        elif ch == "]" and stack:
            start = stack.pop()
            arrays.append(text[start : i + 1])
    return arrays


def _looks_like_lesson_list(arr) -> bool:
    return isinstance(arr, list) and any(
        isinstance(item, dict) and (item.get("lesson") or item.get("rule")) for item in arr
    )


def _extract_any_json_list(text: str):
    t = _strip_code_fences(text).strip()

    obj = _json_loads_lenient(t)
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for key in ("lessons", "rules", "items", "data"):
            if isinstance(obj.get(key), list):
                return obj[key]

    # Prefer arrays whose items carry a lesson/rule key: a response can contain other arrays.
    # Scanning in reverse prefers the final array when several lesson-shaped arrays exist.
    fallback = None
    for candidate in reversed(_balanced_json_arrays(t)):
        arr = _json_loads_lenient(candidate)
        if not isinstance(arr, list):
            continue
        if _looks_like_lesson_list(arr):
            return arr
        if fallback is None:
            fallback = arr
    if fallback is not None:
        return fallback

    for match in reversed(re.findall(r"\[.*?\]", t, re.DOTALL)):
        arr = _json_loads_lenient(match)
        if isinstance(arr, list):
            return arr

    return None


def parse_reflection(raw: str, categorize: bool, max_lessons: int = 3, hygiene: bool = False):
    """
    Parse reflection output into (lesson_text, label) tuples.

    hygiene=False keeps the dash-line fallback. hygiene=True disables it: with
    JSON-instructed prompts, a response with no parseable lesson array is a failed
    reflection.
    """
    raw = (raw or "").strip()
    if not raw:
        return []

    data = _extract_any_json_list(raw)
    if isinstance(data, dict):
        data = [data]

    if isinstance(data, list):
        out = []
        for item in data:
            if not isinstance(item, dict):
                continue

            rule_raw = item.get("lesson") or item.get("rule") or ""
            rule = rule_raw.strip() if isinstance(rule_raw, str) else ""
            if not rule:
                continue

            if categorize:
                raw_label = item.get("label", "")
                label = str(raw_label).strip().lower()
                if label not in {"meta", "specific"}:
                    label = "specific"
            else:
                label = "specific"

            out.append((rule, label))
        if out:
            max_keep = max(1, int(max_lessons))
            return out[:max_keep]

    if hygiene:
        return []

    lessons = []
    for line in raw.splitlines():
        match = RULE_LINE.match(line.strip())
        if not match:
            continue
        lesson_text = match.group(1).strip()
        if not lesson_text:
            continue
        lessons.append((lesson_text, "specific"))

    max_keep = max(1, int(max_lessons))
    return lessons[:max_keep]
