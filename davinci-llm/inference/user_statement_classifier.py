import re

USER_STATE = "USER_STATE"
USER_PREFERENCE = "USER_PREFERENCE"
USER_GOAL = "USER_GOAL"
NONE = "NONE"

GOAL_PATTERNS = [
    re.compile(r"\b(i want to|i plan to|i aim to|my goal is|i am trying to)\b", re.IGNORECASE)
]

PREFERENCE_PATTERNS = [
    re.compile(r"\b(i prefer|i like|i don't like|please always|don't use|always give)\b", re.IGNORECASE)
]

# --------------------------------------------------
# Words that follow "i am" but are NOT names.
# If "i am X" and X is in this set → not a name.
# --------------------------------------------------
NON_NAME_WORDS = {
    "fine", "good", "okay", "ok", "tired", "happy", "sad", "ready",
    "here", "sorry", "back", "done", "not", "just", "still", "also",
    "trying", "going", "sure", "new", "old", "young", "right", "wrong",
    "well", "bad", "great", "awesome", "confused", "lost", "stuck",
    "busy", "free", "home", "there", "away", "out", "in", "up", "down",
    "bored", "excited", "nervous", "sick", "hungry", "thirsty", "sleepy",
    "late", "early", "available", "unavailable", "serious", "joking",
    "kidding", "not", "back", "offline", "online", "alive", "dead",
    "wrong", "right", "correct", "incorrect"
}

STATE_PATTERNS = [
    re.compile(r"\bi am (working|building|studying|preparing|living|in|a|an)\b", re.IGNORECASE),
    re.compile(r"\bi'm (working|building|studying|preparing|living|in|a|an)\b", re.IGNORECASE),
    re.compile(r"\bi have\b", re.IGNORECASE),
    re.compile(r"\bi live\b", re.IGNORECASE),
    re.compile(r"\bi'm from\b", re.IGNORECASE),
    re.compile(r"\bi moved to\b", re.IGNORECASE),
    re.compile(r"\bi study\b", re.IGNORECASE),
    re.compile(r"\bi work\b", re.IGNORECASE),
    re.compile(r"\bmy name is\b", re.IGNORECASE),
    re.compile(r"\bmy (age|job|major|field) is\b", re.IGNORECASE),
    # Age patterns
    re.compile(r"\bi(?:'m| am) \d+ years? old\b", re.IGNORECASE),
    re.compile(r"\bmy age is \d+\b", re.IGNORECASE),
    # "call me X" / "you can call me X"
    re.compile(r"\b(call me|you can call me|people call me|they call me|just call me)\b", re.IGNORECASE),
    # Relational facts — extended
    re.compile(r"\bmy (parents?|mother|father|mom|dad|brother|sister|friend|wife|husband|girlfriend|boyfriend) (live[sd]?|is|are|work[sd]?|stay[sd]?) in\b", re.IGNORECASE),
    re.compile(r"\bmy (parents?|mother|father|mom|dad|brother|sister|friend|wife|husband|girlfriend|boyfriend) (is|are)\b", re.IGNORECASE),
    re.compile(r"\bmy friend'?s? name is\b", re.IGNORECASE),
    re.compile(r"\bi (want you to remember|want u to remember|want to remember|wanna remember)\b", re.IGNORECASE),
]

QUESTION_STARTERS = (
    "what", "where", "who", "why", "how", "when",
    "do ", "does ", "did ", "can ", "could ",
    "should ", "is ", "are ", "was ", "were ",
    "tell me", "explain", "define", "describe"
)

QUESTION_FRAGMENTS = [
    r"\bwhat do (you mean|mean)\b",
    r"\bwhat does\b",
    r"\bwhat is\b",
    r"\bwhat are\b",
    r"\bdo you\b",
    r"\bcan you\b",
    r"\bhow do\b",
    r"\bhow does\b",
    r"\bwhy is\b",
    r"\bwhy do\b",
    r"\btell me\b",
    r"\bexplain\b",
    r"\bdefine\b",
]


def _is_name_statement(lowered: str) -> bool:
    """
    Catches: "i am saiteja", "i am kodat", etc.
    Rejects: "i am fine", "i am tired", multi-word states, etc.
    """
    # Must be exactly: "i am <single word>"
    match = re.match(r"^i am ([a-zA-Z]+)$", lowered.strip())
    if not match:
        return False
    word = match.group(1).lower()
    # Reject if it's a known non-name word
    if word in NON_NAME_WORDS:
        return False
    return True


def classify_user_statement(user_input: str) -> dict:

    text = user_input.strip()
    text_clean = text.rstrip("?").strip()
    lowered = text_clean.lower()

    # Block pure questions
    if text.endswith("?") and re.match(
        r"^(what|where|who|why|how|when|do |does |did |can |is |are )", lowered
    ):
        return {"type": NONE, "match": None, "span": None}

    if lowered.startswith(QUESTION_STARTERS):
        return {"type": NONE, "match": None, "span": None}

    if re.match(r"^(what|which|how|why|where|who)\b", lowered):
        return {"type": NONE, "match": None, "span": None}

    for pattern in QUESTION_FRAGMENTS:
        if re.search(pattern, lowered):
            return {"type": NONE, "match": None, "span": None}

    # Must contain "i" or "my"
    if not re.search(r"\b(i|my)\b", lowered):
        return {"type": NONE, "match": None, "span": None}

    text_for_match = text_clean

    for pattern in GOAL_PATTERNS:
        match = pattern.search(text_for_match)
        if match:
            return {"type": USER_GOAL, "match": match.group(), "span": match.span()}

    for pattern in PREFERENCE_PATTERNS:
        match = pattern.search(text_for_match)
        if match:
            return {"type": USER_PREFERENCE, "match": match.group(), "span": match.span()}

    for pattern in STATE_PATTERNS:
        match = pattern.search(text_for_match)
        if match:
            return {"type": USER_STATE, "match": match.group(), "span": match.span()}

    # --------------------------------------------------
    # Catch-all: "i am <name>" (e.g. "i am saiteja")
    # Must come AFTER all other pattern checks so it
    # doesn't swallow legitimate state sentences.
    # --------------------------------------------------
    if _is_name_statement(lowered):
        return {"type": USER_STATE, "match": "i am <name>", "span": (0, len(lowered))}

    return {"type": NONE, "match": None, "span": None}