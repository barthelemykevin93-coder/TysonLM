import json
import time
import psutil
import urllib.request

base = "http://127.0.0.1:8765/v1"

with urllib.request.urlopen(base + "/models") as r:
    model = json.load(r)["data"][0]["id"]

paragraphs = [
    f"Archive {i}. Le village possede une bibliotheque, "
    "un jardin public et plusieurs commerces. "
    "Les habitants discutent de leurs activites quotidiennes."
    for i in range(160)
]

paragraphs.insert(0, "Le code secret de Tyson est ORION-7392.")
paragraphs.insert(80, "Le carnet de Gwen est de couleur turquoise.")
paragraphs.append("Le rendez-vous est fixe au 17 octobre.")

prompt = "\n".join(paragraphs)
prompt += (
    "\n\nRetrouve les trois informations suivantes : "
    "le code secret de Tyson, la couleur du carnet de Gwen "
    "et la date du rendez-vous. Reponds brievement."
)

payload = {
    "model": model,
    "messages": [
        {"role": "system", "content": "Lis attentivement le document."},
        {"role": "user", "content": prompt}
    ],
    "temperature": 0,
    "max_tokens": 128,
    "stream": False
}

request = urllib.request.Request(
    base + "/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"}
)

print("TEST DE MEMOIRE LONGUE", flush=True)
print("RAM disponible :", psutil.virtual_memory().available // 1048576, "Mio")
start = time.perf_counter()

try:
    with urllib.request.urlopen(request, timeout=900) as r:
        result = json.load(r)
except urllib.error.HTTPError as e:
    print("HTTP :", e.code)
    print("DETAIL :", e.read().decode("utf-8", errors="replace"))
    raise SystemExit(1)

answer = result["choices"][0]["message"]["content"]
expected = ["orion-7392", "turquoise", "17 octobre"]
score = sum(x in answer.lower() for x in expected)

print("\nReponse :", answer)
print("Tokens :", result.get("usage"))
print("Score :", score, "/ 3")
print("Duree :", round(time.perf_counter()-start, 2), "s")
print("RAM disponible :", psutil.virtual_memory().available // 1048576, "Mio")
