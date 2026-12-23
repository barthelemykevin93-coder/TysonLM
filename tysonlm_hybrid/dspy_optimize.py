import os
import json
import time
from pathlib import Path

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
os.environ["LITELLM_TELEMETRY"] = "False"

import dspy
from dspy.teleprompt import BootstrapFewShot

root = Path(__file__).resolve().parent

lm = dspy.LM(
    "openai/titan",
    api_base="http://127.0.0.1:8765/v1",
    api_key="local",
    model_type="chat",
    engine="litellm",
    temperature=0.0,
    max_tokens=128,
    cache=False
)
assert lm.engine == "litellm"
print("Moteur DSPy :", lm.engine, flush=True)

dspy.configure(lm=lm)

class AnalyseLitteraire(dspy.Signature):
    """Identifie la figure de style dominante.
    Choisis uniquement parmi : metaphore,
    comparaison, hyperbole, personnification."""

    phrase: str = dspy.InputField()
    figure: str = dspy.OutputField()

def example(phrase, figure):
    return dspy.Example(
        phrase=phrase, figure=figure
    ).with_inputs("phrase")

trainset = [
    example("Cet homme est un lion.", "metaphore"),
    example("Ses yeux sont des etoiles.", "metaphore"),
    example("Il court comme le vent.", "comparaison"),
    example("Elle est blanche comme neige.", "comparaison"),
    example("Je meurs de faim.", "hyperbole"),
    example("Je te l'ai dit mille fois.", "hyperbole"),
    example("Le vent murmure.", "personnification"),
    example("La lune sourit aux voyageurs.", "personnification")
]

testset = [
    example("La vie est un voyage.", "metaphore"),
    example("Son coeur est une prison.", "metaphore"),
    example("Il est fort comme un boeuf.", "comparaison"),
    example("Elle tremble comme une feuille.", "comparaison"),
    example("J'ai une montagne de devoirs.", "hyperbole"),
    example("Je t'ai attendu une eternite.", "hyperbole"),
    example("La foret nous observe.", "personnification"),
    example("Le soleil caresse la terre.", "personnification")
]

def normalize(value):
    import unicodedata
    value = unicodedata.normalize("NFKD", str(value))
    return "".join(
        c for c in value
        if not unicodedata.combining(c)
    ).strip().lower().strip(".")

def metric(ex, pred, trace=None):
    return normalize(pred.figure) == normalize(ex.figure)

def evaluate(program, label):
    results = []
    print("\n---", label, "---", flush=True)

    for i, ex in enumerate(testset, 1):
        start = time.perf_counter()
        pred = program(phrase=ex.phrase)
        result = {
            "phrase": ex.phrase,
            "expected": ex.figure,
            "actual": pred.figure,
            "correct": metric(ex, pred),
            "seconds": round(time.perf_counter()-start, 2)
        }
        results.append(result)
        print(f"[{i}/{len(testset)}]", result, flush=True)

    return results

print("DSPy : evaluation initiale", flush=True)
baseline = evaluate(
    dspy.Predict(AnalyseLitteraire), "AVANT"
)

print("DSPy : optimisation BootstrapFewShot", flush=True)

optimizer = BootstrapFewShot(
    metric=metric,
    max_bootstrapped_demos=4,
    max_labeled_demos=4,
    max_rounds=1
)

optimized = optimizer.compile(
    dspy.Predict(AnalyseLitteraire),
    trainset=trainset
)

optimized.save(str(root / "dspy_litterature.json"))

after = evaluate(optimized, "APRES")

before_score = sum(r["correct"] for r in baseline)
after_score = sum(r["correct"] for r in after)

report = {
    "before": baseline,
    "after": after,
    "before_score": before_score,
    "after_score": after_score,
    "total": len(testset)
}

(root / "dspy_benchmark.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\nAVANT :", before_score, "/", len(testset))
print("APRES :", after_score, "/", len(testset))
print("Optimisation DSPy terminee.")
