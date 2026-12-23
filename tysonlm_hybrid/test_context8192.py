import json
import time
import psutil
import threading
import urllib.request
from pathlib import Path

base = "http://127.0.0.1:8765/v1"
root = Path(__file__).resolve().parent

with urllib.request.urlopen(base + "/models", timeout=10) as r:
    model = json.load(r)["data"][0]["id"]

samples = []
finished = threading.Event()

def monitor():
    while not finished.is_set():
        samples.append(psutil.virtual_memory().available)
        finished.wait(1)

prompt = (
    "Ecris une scene de retrouvailles entre Tyson et Gwen, "
    "maries depuis trois ans. Tyson rentre apres une longue "
    "absence. Utilise des dialogues naturels, des emotions "
    "subtiles et une narration immersive. "
    "Developpe la scene sur environ 450 mots."
)

payload = {
    "model": model,
    "messages": [
        {
            "role": "system",
            "content": "Tu es un ecrivain francophone."
        },
        {"role": "user", "content": prompt}
    ],
    "temperature": 0.7,
    "top_p": 0.9,
    "max_tokens": 1024,
    "stream": False
}

request = urllib.request.Request(
    base + "/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"}
)

before = psutil.virtual_memory().available
worker = threading.Thread(target=monitor, daemon=True)
worker.start()

print("TITAN CONTEXT 8192", flush=True)
print("Generation en cours...", flush=True)

start = time.perf_counter()

try:
    with urllib.request.urlopen(request, timeout=600) as r:
        result = json.load(r)
finally:
    finished.set()
    worker.join()

elapsed = time.perf_counter() - start
choice = result["choices"][0]
usage = result.get("usage", {})
generated = usage.get("completion_tokens", 0)

report = {
    "answer": choice["message"]["content"],
    "usage": usage,
    "finish_reason": choice.get("finish_reason"),
    "seconds": round(elapsed, 2),
    "tokens_per_second": round(generated / elapsed, 2),
    "ram_before_mib": round(before / 1048576),
    "ram_min_available_mib": round(
        min(samples or [before]) / 1048576
    )
}

print("\n" + report["answer"])
print("\n=== DIAGNOSTIC ===")

for key, value in report.items():
    if key != "answer":
        print(key, ":", value)

(root / "context8192_report.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("TEST TERMINE")
