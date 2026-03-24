import sys
import os
import torch
import sentencepiece as spm
import torch.nn.functional as F
from collections import Counter

# --------------------------------------------------
# Fix path (project root)
# --------------------------------------------------
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model.transformer import DavinciLLM
from utils.checkpoint import load_checkpoint
from inference.intent_router import (
    route_intent,
    ACTION_PLAY_MUSIC,
    ACTION_SET_REMINDER,
    ACTION_OPEN_CALENDAR,
    ACTION_TAKE_NOTE,
    ACTION_FOCUS_MODE,
    ACTION_GET_TIME,
    SMALL_TALK,
    IDENTITY,
    EXPLANATION,
    UNKNOWN,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --------------------------------------------------
# Load tokenizer
# --------------------------------------------------
sp = spm.SentencePieceProcessor()
sp.load("tokenizer/davinci_tokenizer.model")

# --------------------------------------------------
# Load DaVinci Core model
# --------------------------------------------------
model = DavinciLLM()
ckpt_path = "model/weights/model_best.pt"

if os.path.exists(ckpt_path):
    load_checkpoint(ckpt_path, model, device="cpu")
    print("Loaded trained model weights.")
else:
    print("No checkpoint found. Using untrained model.")

model = model.to(DEVICE)
model.eval()

# --------------------------------------------------
# Core text generation (short replies only)
# --------------------------------------------------
def generate_core_response(prompt, max_tokens=40):
    tokens = sp.encode(prompt)
    input_ids = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(DEVICE)

    generated = []

    for _ in range(max_tokens):
        with torch.no_grad():
            logits = model(input_ids)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(probs, 1)

        token_id = next_token.item()
        generated.append(token_id)
        input_ids = torch.cat([input_ids, next_token], dim=1)

    # Clean output
    generated = [t for t in generated if t != sp.unk_id()]

    if not generated:
        return "Hello! How can I help you today?"

    text = sp.decode(generated).strip()

    # Remove role prefixes
    for prefix in ["Assistant:", "assistant:", "User:", "user:"]:
        if text.startswith(prefix):
            text = text[len(prefix):].strip()

    # Safety fallback
    if len(text) < 5 or "ssis" in text:
        return "Hello! How can I help you today?"

    return text

# --------------------------------------------------
# Placeholder for Foundation LLM (Phase 2.2)
# --------------------------------------------------
def handle_explanation(prompt):
    # TEMPORARY — will be replaced by Mistral
    return "That’s a good question. I’ll be able to explain things like this very soon."

# --------------------------------------------------
# Interactive assistant loop
# --------------------------------------------------
if __name__ == "__main__":
    print("DaVinci LLM (type 'exit' to quit)")

    while True:
        user_input = input("\nYou: ").strip()

        if user_input.lower() in ["exit", "quit"]:
            print("DaVinci: Goodbye 👋")
            break

        if not user_input:
            continue

        intent = route_intent(user_input)

        # -----------------------------
        # ACTION intents
        # -----------------------------
        if intent == ACTION_PLAY_MUSIC:
            print("DaVinci: Playing music 🎵")

        elif intent == ACTION_SET_REMINDER:
            print("DaVinci: What would you like me to remind you about?")

        elif intent == ACTION_OPEN_CALENDAR:
            print("DaVinci: Opening your calendar 📅")

        elif intent == ACTION_TAKE_NOTE:
            print("DaVinci: What should I note down?")

        elif intent == ACTION_FOCUS_MODE:
            print("DaVinci: Focus mode enabled 🎯")

        elif intent == ACTION_GET_TIME:
            print("DaVinci: Checking the current time for you.")

        # -----------------------------
        # IDENTITY & SMALL TALK
        # -----------------------------
        elif intent in [IDENTITY, SMALL_TALK]:
            response = generate_core_response(user_input)
            print("DaVinci:", response)

        # -----------------------------
        # EXPLANATION (Phase 2 hook)
        # -----------------------------
        elif intent == EXPLANATION:
            response = handle_explanation(user_input)
            print("DaVinci:", response)

        # -----------------------------
        # UNKNOWN
        # -----------------------------
        else:
            print("DaVinci: I'm not sure I understood that. Could you rephrase?")
