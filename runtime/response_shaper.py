import re


# ==================================================
# DA VINCI RESPONSE SHAPER — STABLE VERSION
# ==================================================

# This layer enforces formatting rules.
# It must NEVER override valid model output.


# --------------------------------------------------
# FORBIDDEN / GENERIC PHRASES
# --------------------------------------------------

FORBIDDEN_PHRASES = [
    r"\bhow can i help you today\b",
    r"\bi am here to help\b",
    r"\bi am here to assist\b",
    r"\blet me know if you have any questions\b",
    r"\bas an ai language model\b",
    r"\bi do not have feelings\b",
    r"\bi don't have feelings\b",
    r"\bi am just an ai\b",
    r"\bi am an ai\b",
]


# --------------------------------------------------
# OPENING FLUFF PATTERNS
# --------------------------------------------------

GENERIC_OPENINGS = [
    r"^sure[, ]*",
    r"^of course[, ]*",
    r"^certainly[, ]*",
    r"^absolutely[, ]*",
    r"^yes[, ]*",
]


# --------------------------------------------------
# PUBLIC API
# --------------------------------------------------

def shape_response(
    raw_text: str,
    *,
    max_length: int = 800,
) -> str:
    """
    Shape raw LLM output into DaVinci-compliant response.

    Responsibilities:
    - Remove forbidden phrases
    - Strip generic openings
    - Normalize whitespace
    - Soft truncate if too long
    - NEVER replace valid responses with fallback
    """

    if not raw_text or not raw_text.strip():
        return _fallback_response()

    text = raw_text.strip()

    # ----------------------------------------------
    # Normalize whitespace
    # ----------------------------------------------
    text = re.sub(r"\s+", " ", text).strip()

    # ----------------------------------------------
    # Remove forbidden phrases
    # ----------------------------------------------
    for pattern in FORBIDDEN_PHRASES:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    # ----------------------------------------------
    # Strip generic openings
    # ----------------------------------------------
    for pattern in GENERIC_OPENINGS:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    text = text.strip()

    # ----------------------------------------------
    # Soft length limit (ONLY upper bound)
    # ----------------------------------------------
    if len(text) > max_length:
        text = _soft_truncate(text, max_length)

    # If after cleaning it's empty, THEN fallback
    if not text:
        return _fallback_response()

    return text


# --------------------------------------------------
# INTERNAL HELPERS
# --------------------------------------------------

def _soft_truncate(text: str, max_length: int) -> str:
    if len(text) <= max_length:
        return text

    truncated = text[:max_length]

    # Try to cut at sentence boundary
    for sep in [". ", "? ", "! "]:
        idx = truncated.rfind(sep)
        if idx != -1 and idx > max_length * 0.6:
            return truncated[: idx + 1].strip()

    return truncated.strip()


def _fallback_response() -> str:
    """
    Used ONLY when model returns empty output.
    """
    return "Could you clarify your question?"