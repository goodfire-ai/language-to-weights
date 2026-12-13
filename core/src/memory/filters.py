# src/memory/filters.py
import re

ALPHA_WORD = re.compile(r"[A-Za-z]{2,}")


def accept_lesson_ex(
    text: str, label: str, min_length: int = 1, max_length: int = 50, junk_filter: bool = False
):
    # junk_filter: set by the runner from --lesson-junk-filter.
    """
    Return (ok: bool, reason: str, detail: str)
    - reason is a short code; detail gives a little context.
    """
    if not text:
        return False, "empty", ""

    raw = text.strip()
    text_lc = raw.lower()

    toks = text_lc.split()
    if len(toks) < min_length:
        return False, "too_short", f"{len(toks)} < {min_length}"
    if len(toks) > max_length:
        return False, "too_long", f"{len(toks)} > {max_length}"

    # Reject text with fewer than three alphabetic words.
    if junk_filter:
        alpha_words = ALPHA_WORD.findall(raw)
        if len(alpha_words) < 3:
            return False, "formatting_junk", f"only {len(alpha_words)} alphabetic words"

    return True, "ok", ""
