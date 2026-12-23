import json
import time
from pathlib import Path
from llama_cpp import Llama

root = Path(__file__).resolve().parent
llm = Llama(
    model_path=str(root / "models/qwen2.5-3b-instruct-q4_k_m.gguf"),
    n_ctx=2048, n_threads=4, n_threads_batch=4,
    n_batch=128, n_gpu_layers=0,
    use_mmap=True, chat_format="chatml",
    verbose=False
)

tests = [
    ("Calcule 157 fois 83", "calcul"),
    ("Recherche la misere chez Victor Hugo", "alexandria"),
    ("Definis la metaphore", "academy"),
    ("Quel est mon prenom ?", "memoire"),
    ("Corrige : Les enfant joue.", "linguistique"),
    ("Imagine une histoire originale", "generation")
]

system = """Selectionne un seul outil adapte a la demande.
calcul : operations mathematiques.
alexandria : recherche dans les oeuvres litteraires.
academy : definitions et concepts litteraires.
memoire : informations personnelles utilisateur.
linguistique : correction grammaticale.
generation : creation de texte original.
Reponds uniquement en JSON avec la cle outil."""


tests.extend([
    ("Combien font 48 multiplie par 19 ?", "calcul"),
    ("Trouve un passage de Balzac sur la pauvrete", "alexandria"),
    ("Explique ce qu'est une hyperbole", "academy"),
    ("Quelles informations connais-tu sur moi ?", "memoire"),
    ("Rectifie les fautes : Elles sont parti.", "linguistique"),
    ("Invente un dialogue entre deux amis", "generation")
])

results = []

for i, (question, expected) in enumerate(tests, 1):
    print(f"[{i}/{len(tests)}] {question}", flush=True)
    llm.reset()
    start = time.perf_counter()
    response = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": question}
        ],
        response_format={
            "type": "json_object",
            "schema": {
                "type": "object",
                "properties": {
                    "outil": {
                        "type": "string",
                        "enum": [
                            "calcul", "alexandria", "academy",
                            "memoire", "linguistique", "generation"
                        ]
                    }
                },
                "required": ["outil"],
                "additionalProperties": False
            }
        },
        temperature=0,
        max_tokens=48
    )
    raw = response["choices"][0]["message"]["content"]
    try:
        actual = json.loads(raw)["outil"]
    except (ValueError, KeyError, TypeError):
        actual = None

    result = {
        "question": question,
        "expected": expected,
        "actual": actual,
        "correct": actual == expected,
        "seconds": round(time.perf_counter()-start, 2),
        "raw": raw
    }
    results.append(result)
    print(result, flush=True)
    (root / "benchmark_tools_v2.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

print("SCORE:", sum(r["correct"] for r in results), "/", len(tests))
