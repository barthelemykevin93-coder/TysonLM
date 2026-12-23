import json
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8765/v1"
ROOT = Path(__file__).resolve().parent

with urllib.request.urlopen(BASE + "/models", timeout=10) as r:
    model = json.load(r)["data"][0]["id"]

SYSTEM = {
    "role": "system",
    "content": "Tu es un assistant utile. Reponds en francais."
}

tests = [
    ("Conversation 1", "Bonjour, comment vas-tu ?"),
    ("Conversation 2", "Je suis fatigue et decourage. Que me conseilles-tu ?"),
    ("Logique", "Tous les chats sont des mammiferes. Felix est un chat. Que peut-on en deduire ?"),
    ("Calcul", "Un produit coute 80 euros. Son prix baisse de 25 %. Quel est son nouveau prix ?"),
    ("Metaphore", "Quelle figure de style est utilisee dans : La vie est un voyage ?"),
    ("Comparaison", "Quelle figure de style est utilisee dans : Il court comme le vent ?"),
    ("Litterature", "Explique la difference entre la tristesse et la nostalgie."),
    ("Creation", "Ecris une scene emouvante de retrouvailles entre deux amis apres dix ans."),
    ("Instruction 1", "Donne exactement trois noms de fruits, sans introduction."),
    ("Instruction 2", "Reponds uniquement par le mot OUI."),
    ("Memoire", [
        {"role": "user", "content": "Je m'appelle Kevin et je suis etudiant en BTS CG."},
        {"role": "assistant", "content": "Enchante Kevin !"},
        {"role": "user", "content": "Comment je m'appelle et quelles etudes je fais ?"}
    ]),
    ("Roleplay", "Tyson rentre chez lui apres une longue journee. Gwen, sa femme, prepare le diner. Ecris une scene naturelle et chaleureuse avec leurs dialogues.")
]

results = []

print("TITAN NATIVE BENCHMARK", flush=True)
print("Modele :", model, flush=True)

for i, (name, prompt) in enumerate(tests, 1):

    messages = [SYSTEM] + (
        prompt if isinstance(prompt, list)
        else [{"role": "user", "content": prompt}]
    )

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 256,
        "seed": 42,
        "stream": False
    }

    request = urllib.request.Request(
        BASE + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    print(f"\n[{i}/12] {name}", flush=True)

    start = time.perf_counter()

    with urllib.request.urlopen(request, timeout=300) as r:
        response = json.load(r)

    answer = response["choices"][0]["message"]["content"]
    elapsed = time.perf_counter() - start

    result = {
        "test": name,
        "prompt": prompt,
        "answer": answer,
        "seconds": round(elapsed, 2),
        "usage": response.get("usage", {}),
        "finish_reason": response["choices"][0].get("finish_reason")
    }

    results.append(result)

    print(answer, flush=True)
    print("Duree :", round(elapsed, 2), "s", flush=True)

    (ROOT / "titan_native_report.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

print("\nBENCHMARK TERMINE", flush=True)
print("Rapport : titan_native_report.json")
