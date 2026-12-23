import ast
import json
import time
import urllib.request
from pathlib import Path

root = Path(__file__).resolve().parent
base = "http://127.0.0.1:8765/v1"

tree = ast.parse(
    (root / "chat.py").read_text(encoding="utf-8-sig")
)

function = next(
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name == "build_system"
)

# Extract static system instructions without executing chat.py.
system_b = None

for node in function.body:
    if isinstance(node, ast.Assign):
        if any(
            isinstance(t, ast.Name) and t.id == "system"
            for t in node.targets
        ):
            if isinstance(node.value, ast.BinOp):
                system_b = ast.literal_eval(node.value.left)
                system_b += "Aucun souvenir pertinent disponible."

    if isinstance(node, ast.AugAssign):
        if isinstance(node.target, ast.Name):
            if node.target.id == "system" and system_b:
                system_b += ast.literal_eval(node.value)

assert system_b, "Instructions introuvables"

system_a = "Tu es un assistant utile. Reponds en francais."

with urllib.request.urlopen(base + "/models", timeout=10) as r:
    model = json.load(r)["data"][0]["id"]

tests = [
    "Bonjour, comment vas-tu ?",
    "Quelle figure de style est utilisee dans : La vie est un voyage ?",
    "Quelle figure de style est utilisee dans : Il court comme le vent ?",
    "Un produit coute 80 euros. Son prix baisse de 25 %. Quel est son nouveau prix ?",
    "Reponds uniquement par le mot OUI.",
    "Tyson rentre chez lui apres une longue journee. Gwen, sa femme, prepare le diner. Ecris une scene naturelle et chaleureuse avec leurs dialogues."
]

results = []

print("TITAN - AUDIT DES INSTRUCTIONS")
print("Systeme A :", system_a)
print("Systeme B :", system_b)

for i, prompt in enumerate(tests, 1):
    for label, system in [
        ("A_NATIVE", system_a),
        ("B_TYSONLM", system_b)
    ]:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": 384,
            "stream": False
        }

        request = urllib.request.Request(
            base + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )

        print(f"\n[{i}/6] {label}", flush=True)
        print(prompt, flush=True)

        start = time.perf_counter()

        with urllib.request.urlopen(request, timeout=300) as r:
            response = json.load(r)

        choice = response["choices"][0]
        answer = choice["message"]["content"]
        elapsed = round(time.perf_counter()-start, 2)

        results.append({
            "test": i,
            "mode": label,
            "prompt": prompt,
            "answer": answer,
            "seconds": elapsed,
            "usage": response.get("usage", {}),
            "finish_reason": choice.get("finish_reason")
        })

        print(answer, flush=True)
        print("Duree :", elapsed, "s", flush=True)

        (root / "audit_prompt_ab.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

print("\nAUDIT TERMINE")
