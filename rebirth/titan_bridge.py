
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def generate(messages):
    python = ROOT / "tysonlm_hybrid/.venv/Scripts/python.exe"
    worker = ROOT / "rebirth/titan_worker.py"

    process = subprocess.Popen(
        [str(python), "-X", "utf8", "-B", str(worker)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=str(ROOT),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
    )

    try:
        out, err = process.communicate(
            json.dumps({"messages": messages}),
            timeout=300
        )
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        raise RuntimeError("Delai TITAN depasse.")

    result = json.loads(out)

    if process.returncode != 0 or "error" in result:
        raise RuntimeError(result.get("error", err[-1000:]))

    return result
