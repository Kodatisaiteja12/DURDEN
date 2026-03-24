import re
import os
import sys
import time
import subprocess
import tempfile
from pathlib import Path

# ==================================================
# PLATFORM DETECTION
# Auto-detects Windows vs Jetson (Linux ARM)
# ==================================================

IS_WINDOWS = sys.platform == "win32"
IS_JETSON = sys.platform == "linux" and os.path.exists("/etc/nv_tegra_release")

if IS_WINDOWS:
    LLAMA_BIN = r"C:\llama.cpp\llama-completion.exe"
    MODEL_PATH = r"C:\Users\kodat\DURDEN\davinci-llm\foundation\models\durden_jacksparrow_q4km_final.gguf"
    TEMP_DIR = r"C:\Users\kodat\DURDEN\davinci-llm"
    N_GPU_LAYERS = 16      # max 16 as specified
    CUDA_ENV = True

else:
    # Jetson Orin — Linux paths
    LLAMA_BIN = "/usr/local/bin/llama-completion"
    MODEL_PATH = "/home/jetson/davinci-llm/foundation/models/durden_jacksparrow_q4km_final.gguf"
    TEMP_DIR = "/home/jetson/davinci-llm"
    N_GPU_LAYERS = 16      # max 16 for Jetson 8GB unified RAM
    CUDA_ENV = False        # Jetson uses CUDA natively, no env var needed

# ==================================================
# CONFIGURATION
# ==================================================

CTX_SIZE = 2048
MAX_TOKENS = 256
TEMPERATURE = 0.7
TOP_P = 0.9
REPEAT_PENALTY = 1.1
OUTPUT_IDLE_TIMEOUT = 3.0
HARD_TIMEOUT = 120


# ==================================================
# PROMPT BUILDER
# ==================================================

def _build_prompt(user_input: str, memory_context: str = "") -> str:
    """
    No system prompt — personality comes from the Jack Sparrow LoRA.
    Just pass the question and memory context directly.
    """
    parts = []
    if memory_context:
        parts.append(memory_context.strip())
    parts.append(f"User: {user_input.strip()}")
    parts.append("Assistant:")
    return "\n\n".join(parts)


# ==================================================
# OUTPUT CLEANER
# ==================================================

def _clean_output(text: str) -> str:
    if not text:
        return ""

    # Strip ANSI escape codes
    text = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', text)

    # Strip unicode banner art
    text = re.sub(r'[\u2580-\u259F\u2500-\u257F\u2584-\u2588]+', '', text)

    # Split on [/INST] first — response is after last [/INST]
    if "[/INST]" in text:
        text = text.split("[/INST]")[-1]
    elif "Assistant:" in text:
        text = text.split("Assistant:")[-1]

    # Strip leftover special tokens at start
    text = re.sub(r'^\s*(\[/?INST\]|<\|[^|]+\|>)+\s*', '', text).strip()

    # Cut off hallucinated next turn
    for stop in ["\nUser:", "\nAssistant:", "\n[INST]", "\n<|user|>", "\n>"]:
        if stop in text:
            text = text.split(stop, 1)[0]

    # Strip timing/perf lines
    text = re.sub(r'llama_perf.*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[.*?t/s.*?\]', '', text)
    text = re.sub(r'Exiting\.\.\.', '', text, flags=re.IGNORECASE)

    NOISE_PREFIXES = (
        "load_backend", "build :", "build:", "model :", "model:",
        "Loading model", "modalities", "available commands",
        "[ Prompt:", "llama_", "/exit", "/regen", "/clear",
        "Known user facts:", "- Identity:", "- Education:",
        "- Location:", "- Relations:", "- Goals:",
        "- Preferences:", "- Commitments:",
    )

    lines = text.splitlines()
    cleaned = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("> "):
            continue
        if re.match(r'^(\[/?INST\]|<\|[^|]+\|>)+$', stripped):
            continue
        if any(stripped.startswith(p) for p in NOISE_PREFIXES):
            continue
        cleaned.append(line)

    return "\n".join(cleaned).strip()


# ==================================================
# IDLE READER
# ==================================================

def _read_until_idle(proc, idle_timeout: float, hard_timeout: float) -> str:
    import threading

    collected = []
    last_char_time = [time.time()]
    done = [False]

    def reader():
        try:
            while True:
                ch = proc.stdout.read(1)
                if not ch:
                    break
                collected.append(ch)
                last_char_time[0] = time.time()
        except Exception:
            pass
        finally:
            done[0] = True

    t = threading.Thread(target=reader, daemon=True)
    t.start()

    start = time.time()
    while True:
        if done[0]:
            break
        if time.time() - last_char_time[0] >= idle_timeout and len(collected) > 0:
            break
        if time.time() - start >= hard_timeout:
            break
        time.sleep(0.1)

    try:
        proc.kill()
        proc.wait(timeout=5)
    except Exception:
        pass

    return "".join(collected)


# ==================================================
# PUBLIC API
# ==================================================

def generate_response(user_input: str, memory_context: str = "") -> str:

    if not user_input.strip():
        return ""

    if not Path(LLAMA_BIN).exists():
        return f"Runtime error: Binary not found at {LLAMA_BIN}"
    if not Path(MODEL_PATH).exists():
        return f"Runtime error: Model not found at {MODEL_PATH}"

    prompt = _build_prompt(user_input.strip(), memory_context)

    # Set up environment
    env = os.environ.copy()
    if CUDA_ENV:
        env["CUDA_VISIBLE_DEVICES"] = "0"

    # Write prompt to temp file
    prompt_file = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False,
            encoding="utf-8", dir=TEMP_DIR
        ) as f:
            f.write(prompt)
            prompt_file = f.name

        cmd = [
            LLAMA_BIN,
            "-m", MODEL_PATH,
            "--log-disable",
            "--no-warmup",
            "-n", str(MAX_TOKENS),
            "--ctx-size", str(CTX_SIZE),
            "--n-gpu-layers", str(N_GPU_LAYERS),
            "--temp", str(TEMPERATURE),
            "--top-p", str(TOP_P),
            "--repeat-penalty", str(REPEAT_PENALTY),
            "-f", prompt_file,
        ]

        # Windows needs CREATE_NO_WINDOW flag handled separately
        kwargs = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "text": True,
            "encoding": "utf-8",
            "errors": "ignore",
            "env": env,
        }

        proc = subprocess.Popen(cmd, **kwargs)
        raw = _read_until_idle(proc, OUTPUT_IDLE_TIMEOUT, HARD_TIMEOUT)
        return _clean_output(raw)

    except Exception as e:
        return f"Runtime error: {str(e)}"

    finally:
        if prompt_file and os.path.exists(prompt_file):
            try:
                os.unlink(prompt_file)
            except Exception:
                pass