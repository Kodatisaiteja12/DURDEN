from runtime.llm_engine import generate_response
from runtime.response_shaper import shape_response
from runtime.context_manager import ContextManager
from runtime.confirmation_handler import check_confirmation
from inference.user_statement_classifier import classify_user_statement
from inference.parameter_extractor import extract_parameters
import re


def clean_stored_value(value: str) -> str:
    """Strip common prefixes from stored raw input before displaying."""
    patterns = [
        r"^i (?:am )?studying? (?:in |at )?(.+)$",
        r"^i study (?:in |at )?(.+)$",
        r"^i'm studying? (?:in |at )?(.+)$",
        r"^i work (?:at |for |in )?(.+)$",
        r"^i'm working (?:at |for |in )?(.+)$",
        r"^i am working (?:at |for |in )?(.+)$",
        r"^i live in (.+)$",
        r"^i'm from (.+)$",
        r"^i moved to (.+)$",
        r"^i am from (.+)$",
    ]
    lowered = value.lower().strip().rstrip(".")
    for pattern in patterns:
        match = re.match(pattern, lowered)
        if match:
            extracted = match.group(1).strip().rstrip(".")
            return extracted.upper() if len(extracted) <= 6 else extracted.title()
    return value.rstrip(".")


# ==================================================
# GUIDED PROMPT BUILDER
# Injects the known fact so Jack styles it, not guesses it.
# ==================================================

def _guided_response(fact_sentence: str, user_input: str) -> str:
    """
    Sends a guided prompt to the LLM.
    Jack styles the answer but the fact is locked in.
    """
    guided_context = (
        f"The factual answer to the user's question is: \"{fact_sentence}\"\n"
        f"Rephrase this as Jack Sparrow would say it. "
        f"Keep the fact completely accurate. Be brief and in character."
    )
    raw = generate_response(user_input, memory_context=guided_context)
    return shape_response(raw)


# ==================================================
# MEMORY QUESTION RULES
# Each rule: (phrase list, resolver function)
# Resolver returns a fact sentence string or None.
# ==================================================

def _lookup_fact(cm, category, key, template):
    value = cm.lookup(category, key)
    if value:
        return template.format(clean_stored_value(value))
    return None


def _lookup_gender(cm):
    identity = cm.state.persistent_memory.get("identity", {})
    for key, entry in identity.items():
        val = entry.get("value", "").lower()
        if "boy" in val or "male" in val:
            return "You are a boy (male)."
        if "girl" in val or "female" in val:
            return "You are a girl (female)."
    return None


def _lookup_relation_by_type(cm, *relation_types):
    """Look up relations matching any of the given type keywords."""
    relations = cm.state.persistent_memory.get("relations", {})
    parts = []
    for key, entry in relations.items():
        val = entry.get("value", "")
        if any(rt in key.lower() or rt in val.lower() for rt in relation_types):
            parts.append(val)
    if parts:
        label = relation_types[0]
        return f"Here is what I know about your {label}: " + "; ".join(parts) + "."
    return None


def _lookup_friend(cm):
    return _lookup_relation_by_type(cm, "friend")


def _lookup_girlfriend(cm):
    return _lookup_relation_by_type(cm, "girlfriend")


def _lookup_boyfriend(cm):
    return _lookup_relation_by_type(cm, "boyfriend")


def _lookup_parent(cm, *labels):
    return _lookup_relation_by_type(cm, *labels)


def _lookup_all_facts(cm):
    lines = []
    for category, items in cm.state.persistent_memory.items():
        for key, entry in items.items():
            val = entry.get("value", "")
            if val:
                lines.append(f"{category}: {clean_stored_value(val)}")
    if lines:
        return "Here is everything I know about you: " + "; ".join(lines) + "."
    return None


MEMORY_QUESTION_RULES = [
    # NAME
    (
        ["what is my name", "what's my name", "who am i", "do you know my name",
         "what do you call me", "tell me my name"],
        lambda cm: _lookup_fact(cm, "identity", "name", "Your name is {}."),
    ),
    # AGE
    (
        ["how old am i", "what is my age", "what's my age",
         "do you know my age", "tell me my age"],
        lambda cm: _lookup_fact(cm, "identity", "age", "You are {}."),
    ),
    # LOCATION
    (
        ["where do i live", "where am i from", "where do i stay",
         "what city do i live in", "what is my location",
         "what city am i in", "where are you from", "my location"],
        lambda cm: _lookup_fact(cm, "location", None, "You live in {}."),
    ),
    # GENDER
    (
        ["am i a boy", "am i a girl", "what is my gender",
         "am i male", "am i female", "what gender am i"],
        lambda cm: _lookup_gender(cm),
    ),
    # FRIEND
    (
        ["what is my friend's name", "what is my friends name",
         "who is my friend", "tell me about my friend",
         "what do you know about my friend"],
        lambda cm: _lookup_friend(cm),
    ),
    # GIRLFRIEND
    (
        ["what do you know about my girlfriend", "who is my girlfriend",
         "tell me about my girlfriend", "what is my girlfriend's name",
         "what is my girlfriends name"],
        lambda cm: _lookup_girlfriend(cm),
    ),
    # BOYFRIEND
    (
        ["what do you know about my boyfriend", "who is my boyfriend",
         "tell me about my boyfriend", "what is my boyfriend's name",
         "what is my boyfriends name"],
        lambda cm: _lookup_boyfriend(cm),
    ),
    # MOM
    (
        ["what is my mom's name", "what is my mothers name",
         "who is my mom", "tell me about my mom",
         "what is my moms name", "what do you know about my mom"],
        lambda cm: _lookup_parent(cm, "mother"),
    ),
    # DAD
    (
        ["what is my dad's name", "what is my fathers name",
         "who is my dad", "tell me about my dad",
         "what is my dads name", "what do you know about my dad"],
        lambda cm: _lookup_parent(cm, "father"),
    ),
    # ALL FACTS
    (
        ["what do you know about me", "what do you remember about me",
         "tell me what you know about me", "what have you saved about me",
         "tell me everything about me", "what do you remember"],
        lambda cm: _lookup_all_facts(cm),
    ),
]


def check_memory_question(lowered: str, cm: ContextManager):
    """
    Check if the user is asking a memory question.
    Returns a fact sentence string if matched, or None.
    """
    for phrases, resolver in MEMORY_QUESTION_RULES:
        for phrase in phrases:
            if phrase in lowered:
                return resolver(cm)
    return None


# ==================================================
# TIGHTENED memory question detector
# Only blocks fallthrough to general LLM when the
# question is clearly and specifically about stored memory.
# Prevents false positives like "my friend is cool".
# ==================================================

MEMORY_QUESTION_TRIGGERS = [
    "what is my name",
    "what's my name",
    "who am i",
    "where do i live",
    "where am i from",
    "how old am i",
    "what is my age",
    "what's my age",
    "what is my gender",
    "am i a boy",
    "am i a girl",
    "what do you know about me",
    "what do you remember about me",
    "tell me what you know about me",
    "tell me everything about me",
    "what do you know about my girlfriend",
    "what do you know about my boyfriend",
    "what do you know about my friend",
    "what do you know about my mom",
    "what do you know about my dad",
    "who is my girlfriend",
    "who is my boyfriend",
    "who is my friend",
    "what is my location",
    "what city am i in",
    "what city do i live in",
]


def _is_memory_question(lowered: str) -> bool:
    return any(t in lowered for t in MEMORY_QUESTION_TRIGGERS)


# ==================================================
# MAIN LOOP
# ==================================================

def run_assistant():

    context_manager = ContextManager()

    print("DaVinci is ready. Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in {"exit", "quit"}:
            context_manager.save_session_summary()
            print("DaVinci: Goodbye.")
            break

        if not user_input:
            continue

        # ---------------------------------
        # 1. Confirmation Handling
        # ---------------------------------

        decision = check_confirmation(
            user_input,
            has_candidate=context_manager.state.memory_candidate is not None
        )

        if decision == "CONFIRM":
            context_manager.confirm_and_store()

            candidate = context_manager.state.memory_candidate
            if candidate and "_extra" in candidate:
                extra = candidate["_extra"]
                context_manager.state.persistent_memory\
                    .setdefault(extra["category"], {})[extra["key"]] = {
                        "value": extra["value"],
                        "priority": 75,
                        "timestamp": __import__("time").time(),
                        "confidence": 0.80
                    }
                context_manager._write_persistent_memory()

            reply = "Noted. I'll remember that."
            print("DaVinci:", reply)
            context_manager.update_session(user_input, reply)
            continue

        if decision == "REJECT":
            context_manager.discard_candidate()
            reply = "Understood. I won't store it."
            print("DaVinci:", reply)
            context_manager.update_session(user_input, reply)
            continue

        # ---------------------------------
        # 2. Memory Question — Guided LLM
        # Fact looked up first, Jack styles it.
        # ---------------------------------

        lowered = user_input.lower().rstrip("?").strip()

        fact_sentence = check_memory_question(lowered, context_manager)

        if fact_sentence:
            final_response = _guided_response(fact_sentence, user_input)
            print("DaVinci:", final_response)
            context_manager.update_session(user_input, final_response)
            continue

        if _is_memory_question(lowered):
            # Asked about memory but nothing stored yet
            reply = "I don't have that information saved yet."
            print("DaVinci:", reply)
            context_manager.update_session(user_input, reply)
            continue

        # ---------------------------------
        # 3. Detect Declarative Memory Statement
        # ---------------------------------

        classification = classify_user_statement(user_input)

        if classification["type"] != "NONE":
            memory_data = extract_parameters(user_input, classification)

            if memory_data:
                context_manager.set_memory_candidate(
                    memory_data["category"],
                    memory_data["key"],
                    memory_data["value"]
                )
                if "_extra" in memory_data:
                    context_manager.state.memory_candidate["_extra"] = memory_data["_extra"]

                reply = "I can remember this for future sessions. Should I save it?"
                print("DaVinci:", reply)
                context_manager.update_session(user_input, reply)
                continue

        # ---------------------------------
        # 4. General LLM — with memory context
        # ---------------------------------

        memory_context = context_manager.build_context_block()
        raw_response = generate_response(user_input, memory_context)
        final_response = shape_response(raw_response)

        print("DaVinci:", final_response)
        context_manager.update_session(user_input, final_response)


if __name__ == "__main__":
    run_assistant()