# inference/parameter_extractor.py

import re

USER_STATE = "USER_STATE"
USER_PREFERENCE = "USER_PREFERENCE"
USER_GOAL = "USER_GOAL"
NONE = "NONE"

# --------------------------------------------------
# Same blocklist as classifier — kept in sync.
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


def extract_parameters(user_input: str, classification: dict):

    if classification["type"] == NONE:
        return None

    statement_type = classification["type"]
    cleaned = user_input.strip().rstrip("?").strip()
    lowered = cleaned.lower()

    # -----------------------------------------
    # "i want you/u to remember X"
    # -----------------------------------------
    remember_match = re.search(
        r"i (?:want (?:you|u) to remember|want to remember|wanna remember)\s+(.+)",
        lowered
    )
    if remember_match:
        fact = remember_match.group(1).strip()
        result = _extract_from_fact(fact, fact, statement_type)
        if result:
            return result
        return {"category": "identity", "key": fact[:50], "value": fact}

    # -----------------------------------------
    # Multi-person split:
    # "my brother and my friend both live in mumbai"
    # Splits on " and ", injects shared location into each part.
    # Returns first result with second packed as _extra.
    # -----------------------------------------
    if " and " in lowered:
        multi_result = _try_multi_person(lowered, cleaned, statement_type)
        if multi_result:
            return multi_result

    return _extract_from_fact(lowered, cleaned, statement_type)


def _try_multi_person(lowered: str, original: str, statement_type: str):
    """
    Handles sentences like:
      "my brother and my friend both live in mumbai"
      "my brother and ravi both live in mumbai"
    Splits on ' and ', injects shared location into each part.
    """
    # Extract shared location from full sentence
    shared_location = None
    loc_match = re.search(
        r"(?:both |all )?(?:live[sd]?|stay[sd]?|are|is) in\s+([^.,?]+)", lowered
    )
    if loc_match:
        shared_location = loc_match.group(1).strip().rstrip("?.").title()

    if not shared_location:
        return None

    parts = re.split(r"\s+and\s+", lowered, maxsplit=1)
    if len(parts) < 2:
        return None

    results = []
    for part in parts:
        part = part.strip()
        # Remove filler words
        part = re.sub(r"\b(both|also|all|they|he|she)\b", "", part).strip()
        # Inject location if not already present
        if "live in" not in part and "lives in" not in part:
            part = f"{part} lives in {shared_location}"
        result = _extract_from_fact(part, part, statement_type)
        if result:
            results.append(result)

    if not results:
        return None
    if len(results) == 1:
        return results[0]

    # Pack second result as _extra on the first
    primary = results[0]
    secondary = results[1]
    primary["_extra"] = {
        "category": secondary["category"],
        "key": secondary["key"],
        "value": secondary["value"]
    }
    return primary


def _extract_from_fact(lowered: str, original: str, statement_type: str):

    # -----------------------------------------
    # "call me X" / "you can call me X"
    # -----------------------------------------
    call_match = re.search(
        r"(?:call me|you can call me|people call me|they call me|just call me)\s+([a-zA-Z]+)",
        lowered
    )
    if call_match:
        name = call_match.group(1).strip().title()
        return {"category": "identity", "key": "name", "value": name}

    # -----------------------------------------
    # "i am <n>" — single word, not in blocklist
    # -----------------------------------------
    iam_name_match = re.match(r"^i am ([a-zA-Z]+)$", lowered.strip())
    if iam_name_match:
        word = iam_name_match.group(1).lower()
        if word not in NON_NAME_WORDS:
            name = iam_name_match.group(1).title()
            return {"category": "identity", "key": "name", "value": name}

    # -----------------------------------------
    # AGE
    # -----------------------------------------
    age_match = re.search(r"(?:i(?:'m| am)|my age is) (\d+) years? old", lowered)
    if not age_match:
        age_match = re.search(r"my age is (\d+)", lowered)
    if age_match:
        age = age_match.group(1)
        return {"category": "identity", "key": "age", "value": f"{age} years old"}

    # -----------------------------------------
    # LOCATION
    # -----------------------------------------
    location_patterns = [
        r"i live in\s+([^.,?]+)",
        r"i'm living in\s+([^.,?]+)",
        r"i am living in\s+([^.,?]+)",
        r"i'm in\s+([^.,?]+)",
        r"i am in\s+([^.,?]+)",
        r"i'm from\s+([^.,?]+)",
        r"i am from\s+([^.,?]+)",
        r"i moved to\s+([^.,?]+)",
        r"i currently live in\s+([^.,?]+)",
        r"i'm currently in\s+([^.,?]+)",
    ]
    for pattern in location_patterns:
        match = re.search(pattern, lowered)
        if match:
            city = match.group(1).strip().rstrip("?.").title()
            return {"category": "location", "key": "current_location", "value": city}

    # -----------------------------------------
    # PARENT NAME
    # "my mom's name is lakshmi" / "my dad's name is ravi"
    # -----------------------------------------
    parent_name_match = re.search(
        r"my (mom|mother|dad|father|mummy|papa|amma|nanna|appa)'?s? name is\s+([^.,?]+)",
        lowered
    )
    if parent_name_match:
        relation = parent_name_match.group(1).strip()
        name = parent_name_match.group(2).strip().rstrip("?.").title()
        label = "mother" if relation in {"mom", "mother", "mummy", "amma"} else "father"
        return {
            "category": "relations",
            "key": f"{label}_name",
            "value": f"{label}'s name is {name}"
        }

    # -----------------------------------------
    # FRIEND'S NAME
    # -----------------------------------------
    friend_name_match = re.search(r"my friend'?s? name is\s+([^.,?]+)", lowered)
    if friend_name_match:
        name = friend_name_match.group(1).strip().rstrip("?.").title()
        loc_match = re.search(r"(?:and )?(?:he|she) lives? in\s+([^.,?]+)", lowered)
        value = f"friend's name is {name}"
        if loc_match:
            city = loc_match.group(1).strip().rstrip("?.").title()
            return {
                "category": "relations",
                "key": "friend_name",
                "value": value,
                "_extra": {
                    "category": "relations",
                    "key": "friend_location",
                    "value": f"friend lives in {city}"
                }
            }
        return {"category": "relations", "key": "friend_name", "value": value}

    # -----------------------------------------
    # RELATIONAL LOCATION FACTS
    # -----------------------------------------
    relation_patterns = [
        (r"my (parents?|mother|father|mom|dad) (?:live[sd]?|is|are|stay[sd]?) in\s+([^.,?]+)",
         lambda m: (f"{m.group(1).lower().replace(' ', '_')}_location",
                    f"my {m.group(1)} live in {m.group(2).strip().rstrip('?.').title()}")),

        (r"my (brother|sister|wife|husband|girlfriend|boyfriend|friend) (?:lives?|is|stay[sd]?|works?) in\s+([^.,?]+)",
         lambda m: (f"{m.group(1).lower()}_location",
                    f"my {m.group(1)} lives in {m.group(2).strip().rstrip('?.').title()}")),

        (r"my (parents?|mother|father|mom|dad|brother|sister|girlfriend|boyfriend) (?:is|are) in\s+([^.,?]+)",
         lambda m: (f"{m.group(1).lower().replace(' ', '_')}_location",
                    f"my {m.group(1)} are in {m.group(2).strip().rstrip('?.').title()}")),

        # Generic "Name lives in City" from multi-person split
        (r"^([a-z]+) lives in\s+([^.,?]+)$",
         lambda m: (f"{m.group(1).lower()}_location",
                    f"{m.group(1).title()} lives in {m.group(2).strip().rstrip('?.').title()}")),
    ]

    for pattern, formatter in relation_patterns:
        match = re.search(pattern, lowered)
        if match:
            key, value = formatter(match)
            return {"category": "relations", "key": key, "value": value}

    # -----------------------------------------
    # NAME — "my name is X"
    # -----------------------------------------
    name_match = re.search(r"my name is\s+([^.,?]+)", lowered)
    if name_match:
        name = name_match.group(1).strip().rstrip("?.").title()
        return {"category": "identity", "key": "name", "value": name}

    # -----------------------------------------
    # WORK / JOB
    # -----------------------------------------
    work_patterns = [
        r"i work (?:at|for|in)\s+([^.,?]+)",
        r"i'm working (?:at|for|in)\s+([^.,?]+)",
        r"i am working (?:at|for|in)\s+([^.,?]+)",
        r"i work as\s+([^.,?]+)",
        r"i'm employed (?:at|by)\s+([^.,?]+)",
    ]
    for pattern in work_patterns:
        match = re.search(pattern, lowered)
        if match:
            workplace = match.group(1).strip().rstrip("?.").title()
            return {"category": "identity", "key": "workplace", "value": f"works at {workplace}"}

    # -----------------------------------------
    # EDUCATION
    # -----------------------------------------
    if any(w in lowered for w in ["study", "studying", "student", "college",
                                   "university", "degree", "ece", "cse", "eee",
                                   "mech", "civil", "btech", "mtech"]):
        return {"category": "education", "key": "education_status", "value": original.strip()}

    # -----------------------------------------
    # PROJECTS
    # -----------------------------------------
    if "working on" in lowered or "building" in lowered:
        return {"category": "projects", "key": original[:50], "value": original.strip()}

    # -----------------------------------------
    # COMMITMENTS
    # -----------------------------------------
    if "exam" in lowered or "deadline" in lowered:
        return {"category": "commitments", "key": original[:50], "value": original.strip()}

    # -----------------------------------------
    # GOALS
    # -----------------------------------------
    if statement_type == USER_GOAL:
        return {"category": "goals", "key": original[:50], "value": original.strip()}

    # -----------------------------------------
    # PREFERENCES
    # -----------------------------------------
    if statement_type == USER_PREFERENCE:
        return {"category": "preferences", "key": original[:50], "value": original.strip()}

    # -----------------------------------------
    # DEFAULT → IDENTITY
    # -----------------------------------------
    if statement_type == USER_STATE:
        return {"category": "identity", "key": original[:50], "value": original.strip()}

    return None