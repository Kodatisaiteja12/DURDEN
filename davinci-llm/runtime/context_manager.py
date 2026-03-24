import time
import json
import os
from runtime.state import AssistantState

MEMORY_PATH = "memory/persistent_memory.json"
SESSION_LOG_PATH = "memory/session_log.json"


class ContextManager:

    def __init__(self):
        self.state = AssistantState()
        self._load_persistent_memory()

    # ---------------------------------
    # Persistent Memory
    # ---------------------------------

    def _load_persistent_memory(self):
        if os.path.exists(MEMORY_PATH):
            try:
                with open(MEMORY_PATH, "r") as f:
                    data = json.load(f)
                    if "relations" not in data:
                        data["relations"] = {}
                    self.state.persistent_memory = data
            except Exception:
                self._initialize_memory()
        else:
            self._initialize_memory()

    def _initialize_memory(self):
        self.state.persistent_memory = {
            "identity": {},
            "location": {},
            "education": {},
            "projects": {},
            "goals": {},
            "preferences": {},
            "commitments": {},
            "relations": {}
        }

    def _write_persistent_memory(self):
        os.makedirs("memory", exist_ok=True)
        with open(MEMORY_PATH, "w") as f:
            json.dump(self.state.persistent_memory, f, indent=4)

    # ---------------------------------
    # Session History
    # ---------------------------------

    def update_session(self, user_input: str, assistant_output: str):
        self.state.session_history.append({
            "user": user_input,
            "assistant": assistant_output[:120].strip()
        })
        if len(self.state.session_history) > 20:
            self.state.session_history.pop(0)

    def save_session_summary(self):
        if not self.state.session_history:
            return

        os.makedirs("memory", exist_ok=True)

        logs = []
        if os.path.exists(SESSION_LOG_PATH):
            try:
                with open(SESSION_LOG_PATH, "r") as f:
                    logs = json.load(f)
            except Exception:
                logs = []

        topics = [
            ex["user"][:80]
            for ex in self.state.session_history
            if ex["user"].lower() not in {"yes", "no", "okay", "sure", "exit", "quit"}
        ]

        logs.append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "exchanges": len(self.state.session_history),
            "topics_discussed": topics[:10],
            "full_history": self.state.session_history
        })

        if len(logs) > 5:
            logs = logs[-5:]

        with open(SESSION_LOG_PATH, "w") as f:
            json.dump(logs, f, indent=4)

    # ---------------------------------
    # Priority Decay
    # ---------------------------------

    def apply_priority_decay(self):
        DECAY_PER_DAY = 3
        CONFIDENCE_DECAY_PER_DAY = 0.01
        SECONDS_IN_DAY = 86400

        FLOOR_PRIORITY = {
            "identity": 70, "goals": 65, "projects": 50,
            "education": 50, "location": 40, "preferences": 35,
            "commitments": 20, "relations": 60
        }

        current_time = time.time()
        changed = False

        for category, items in self.state.persistent_memory.items():
            for key, entry in items.items():
                last_update = entry.get("timestamp", current_time)
                days_passed = int((current_time - last_update) / SECONDS_IN_DAY)
                if days_passed <= 0:
                    continue
                floor = FLOOR_PRIORITY.get(category, 30)
                orig_p = entry.get("priority", 50)
                new_p = max(floor, orig_p - days_passed * DECAY_PER_DAY)
                if new_p != orig_p:
                    entry["priority"] = new_p
                    changed = True
                orig_c = entry.get("confidence", 0.8)
                new_c = max(0.5, orig_c - CONFIDENCE_DECAY_PER_DAY * days_passed)
                if new_c != orig_c:
                    entry["confidence"] = new_c
                    changed = True

        if changed:
            self._write_persistent_memory()

    # ---------------------------------
    # Memory Candidate
    # ---------------------------------

    def set_memory_candidate(self, category: str, key: str, value):
        self.state.memory_candidate = {"category": category, "key": key, "value": value}

    def confirm_and_store(self):
        candidate = self.state.memory_candidate
        if not candidate:
            return

        category = candidate["category"]
        key = candidate["key"]
        value = candidate["value"]

        BASE_PRIORITY = {
            "identity": 90, "goals": 85, "projects": 80,
            "education": 75, "location": 70, "preferences": 65,
            "commitments": 60, "relations": 75
        }

        SINGLE_ACTIVE = {"location", "education"}

        if category not in self.state.persistent_memory:
            self.state.persistent_memory[category] = {}

        base_score = BASE_PRIORITY.get(category, 50)

        if category in SINGLE_ACTIVE:
            self.state.persistent_memory[category] = {
                key: {
                    "value": value,
                    "priority": base_score,
                    "timestamp": time.time(),
                    "confidence": 0.90
                }
            }
            self._write_persistent_memory()
            self.state.reset_candidate()
            return

        def normalize(text):
            return "".join(c.lower() for c in text if c.isalnum() or c.isspace())

        new_words = set(normalize(value).split())
        for existing_key, entry in self.state.persistent_memory[category].items():
            existing_words = set(normalize(entry["value"]).split())
            if not existing_words:
                continue
            overlap = len(new_words & existing_words) / len(existing_words)
            if overlap >= 0.7:
                entry["priority"] = min(entry.get("priority", base_score) + 10, 100)
                entry["confidence"] = min(entry.get("confidence", 0.8) + 0.10, 1.0)
                entry["timestamp"] = time.time()
                self._write_persistent_memory()
                self.state.reset_candidate()
                return

        self.state.persistent_memory[category][key] = {
            "value": value,
            "priority": base_score,
            "timestamp": time.time(),
            "confidence": 0.80
        }

        self._write_persistent_memory()
        self.state.reset_candidate()

    def discard_candidate(self):
        self.state.reset_candidate()

    # ---------------------------------
    # Context Block for LLM
    # ---------------------------------

    def build_context_block(self) -> str:
        """
        Builds the memory context injected into the LLM prompt.
        ONLY includes confirmed persistent facts.
        NO session history. NO session summary. 
        Both caused the model to echo them back as responses.
        """
        self.apply_priority_decay()

        memory_items = []
        for category, items in self.state.persistent_memory.items():
            for key, entry in items.items():
                memory_items.append({
                    "category": category,
                    "value": entry.get("value", ""),
                    "priority": entry.get("priority", 50),
                    "confidence": entry.get("confidence", 1.0)
                })

        memory_items.sort(key=lambda x: x["priority"], reverse=True)

        lines = []
        for item in memory_items:
            if item["confidence"] >= 0.6 and item["value"]:
                lines.append(f"- {item['category'].capitalize()}: {item['value']}")

        if not lines:
            return ""

        return "Known user facts:\n" + "\n".join(lines)

    # ---------------------------------
    # Direct Lookup
    # ---------------------------------

    def lookup(self, category: str, key: str = None) -> str:
        cat = self.state.persistent_memory.get(category, {})
        if not cat:
            return None
        if key:
            entry = cat.get(key)
            return entry["value"] if entry else None
        best = max(cat.values(), key=lambda e: e.get("priority", 0), default=None)
        return best["value"] if best else None

    def lookup_relation(self, relation_key: str) -> str:
        relations = self.state.persistent_memory.get("relations", {})
        entry = relations.get(relation_key)
        return entry["value"] if entry else None

    # ---------------------------------
    # Memory Report / Delete / Clear
    # ---------------------------------

    def get_memory_report(self, raw=False):
        if raw:
            return json.dumps(self.state.persistent_memory, indent=4)
        lines = []
        for category, items in self.state.persistent_memory.items():
            if not items:
                continue
            lines.append(f"\nCategory: {category}")
            for key, entry in items.items():
                ts = entry.get("timestamp")
                readable = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)) if ts else "Unknown"
                lines.append(f"  - {entry.get('value', '')}")
                lines.append(f"      priority: {entry.get('priority', 0)}")
                lines.append(f"      confidence: {round(entry.get('confidence', 0.0), 2)}")
                lines.append(f"      last_updated: {readable}")
        return "\n".join(lines) if lines else "Memory is currently empty."

    def delete_memory(self, query: str):
        query = query.strip().lower()
        if query.startswith("category:"):
            category = query.replace("category:", "").strip()
            if category in self.state.persistent_memory:
                self.state.persistent_memory[category] = {}
                self._write_persistent_memory()
                return f"All memory under '{category}' deleted."
            return f"Category '{category}' not found."
        deleted = False
        for category, items in self.state.persistent_memory.items():
            for key in [k for k, e in items.items() if query in e.get("value", "").lower()]:
                del self.state.persistent_memory[category][key]
                deleted = True
        if deleted:
            self._write_persistent_memory()
            return "Matching memory entries deleted."
        return "No matching memory found."

    def clear_memory(self):
        for category in self.state.persistent_memory:
            self.state.persistent_memory[category] = {}
        self._write_persistent_memory()
        return "All persistent memory cleared."