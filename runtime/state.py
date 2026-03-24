class AssistantState:
    def __init__(self):
        # -------- Session Memory --------
        self.session_history = []      # Sliding window messages
        self.summary = ""              # Optional future compression
        self.active_task = None
        self.parameters = {}

        # -------- Memory Candidate --------
        self.memory_candidate = None   # Pending approval

        # -------- Persistent Memory Cache --------
        self.persistent_memory = {
            "identity": {},
            "location": {},
            "education": {},
            "projects": {},
            "goals": {},
            "preferences": {},
            "commitments": {}
        }

    def reset_candidate(self):
        self.memory_candidate = None