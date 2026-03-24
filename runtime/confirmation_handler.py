# runtime/confirmation_handler.py

import re

POSITIVE_PATTERNS = [
    r"\byes\b",
    r"\byeah\b",
    r"\bsure\b",
    r"\bokay\b",
    r"\bremember (that|it)\b",
    r"\bsave (that|it)\b",
    r"\byou can remember\b",
    r"\bdo that\b"
]

NEGATIVE_PATTERNS = [
    r"\bno\b",
    r"\bdon't\b",
    r"\bdo not\b",
    r"\bdon't save\b",
    r"\bforget that\b",
    r"\bnever mind\b",
    r"\bcancel\b"
]


def check_confirmation(user_input: str, has_candidate: bool):
    """
    Checks if user confirms or rejects memory candidate.

    Returns:
        "CONFIRM"
        "REJECT"
        "NONE"
    """

    if not has_candidate:
        return "NONE"

    text = user_input.lower().strip()

    for pattern in POSITIVE_PATTERNS:
        if re.search(pattern, text):
            return "CONFIRM"

    for pattern in NEGATIVE_PATTERNS:
        if re.search(pattern, text):
            return "REJECT"

    return "NONE"