import subprocess

LLAMA_BIN = r"C:\llama.cpp\llama-cli.exe"

result = subprocess.run(
    [LLAMA_BIN, "--help"],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    encoding="utf-8",
    errors="ignore",
    timeout=10
)

output = result.stdout + result.stderr

keywords = [
    "single", "interactive", "display", "prompt", "no-", "stdin",
    "exit", "conversation", "chat", "instruct", "sys", "log"
]

print("=== Relevant flags ===\n")
for line in output.splitlines():
    lowered = line.lower()
    if any(k in lowered for k in keywords):
        print(line)