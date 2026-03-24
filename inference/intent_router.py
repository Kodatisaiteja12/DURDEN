import re
from difflib import get_close_matches

# -----------------------------
# Intent labels
# -----------------------------
ACTION_PLAY_MUSIC = "PLAY_MUSIC"
ACTION_SET_REMINDER = "SET_REMINDER"
ACTION_OPEN_CALENDAR = "OPEN_CALENDAR"
ACTION_TAKE_NOTE = "TAKE_NOTE"
ACTION_FOCUS_MODE = "FOCUS_MODE"
ACTION_GET_TIME = "GET_TIME"

SMALL_TALK = "SMALL_TALK"
IDENTITY = "IDENTITY"
EXPLANATION = "EXPLANATION"
UNKNOWN = "UNKNOWN"


# -----------------------------
# Keyword banks (forgiving)
# -----------------------------

ACTION_KEYWORDS = {
    ACTION_PLAY_MUSIC: ["play", "music", "song"],
    ACTION_SET_REMINDER: ["remind", "reminder"],
    ACTION_OPEN_CALENDAR: ["calendar", "calender", "schedule"],
    ACTION_TAKE_NOTE: ["note", "write", "remember this"],
    ACTION_FOCUS_MODE: ["focus"],
    ACTION_GET_TIME: ["time", "clock"],
}

SMALL_TALK_KEYWORDS = [
    "hello", "hi", "hey", "good morning", "good night",
    "thanks", "thank you", "bye", "okay", "ok"
]

IDENTITY_KEYWORDS = [
    "who are you", "your name", "are you",
    "what can you do", "are you working", "are you smart"
]

EXPLANATION_KEYWORDS = [
    "what is", "why", "how", "explain", "define"
]


# -----------------------------
# Utility helpers
# -----------------------------

def normalize(text: str) -> str:
    return text.lower().strip()


def fuzzy_contains(text: str, keywords: list, cutoff=0.75) -> bool:
    """
    Forgiving match:
    - direct substring OR
    - close match using difflib
    """
    for kw in keywords:
        if kw in text:
            return True
        matches = get_close_matches(kw, text.split(), cutoff=cutoff)
        if matches:
            return True
    return False


# -----------------------------
# Main router
# -----------------------------

def route_intent(user_input: str) -> str:
    text = normalize(user_input)

    # -------------------------
    # Layer 1 — ACTIONS
    # -------------------------
    for intent, keywords in ACTION_KEYWORDS.items():
        if fuzzy_contains(text, keywords):
            return intent

    # -------------------------
    # Layer 2 — EXPLANATION
    # -------------------------
    for kw in EXPLANATION_KEYWORDS:
        if kw in text:
            return EXPLANATION

    # -------------------------
    # Layer 3 — IDENTITY
    # -------------------------
    for kw in IDENTITY_KEYWORDS:
        if kw in text:
            return IDENTITY

    # -------------------------
    # Layer 4 — SMALL TALK
    # -------------------------
    for kw in SMALL_TALK_KEYWORDS:
        if kw in text:
            return SMALL_TALK

    # -------------------------
    # Layer 5 — UNKNOWN
    # -------------------------
    return UNKNOWN
