import os
import json
import time
import unicodedata
from pathlib import Path

os.environ["LITELLM_TELEMETRY"] = "False"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

import dspy
from dspy.teleprompt import BootstrapFewShot

root = Path(__file__).resolve().parent
data = json.loads(
    (root / "trainer_dspy_dataset.json").read_text(
        encoding="utf-8-sig"
    )
)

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

dspy.configure(lm=lm)
assert lm.engine == "litellm"

class Academy(dspy.Signature):
    """Resous cet exercice de langue francaise.
    Respecte la categorie et donne uniquement
    la reponse attendue, sans commentaire."""

    category: str = dspy.InputField()
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()

def normalize(text):
    text = unicodedata.normalize("NFC", str(text))
    return " ".join(text.casefold().strip().split())

def metric(ex, pred, trace=None):
    return normalize(ex.answer) == normalize(pred.answer)

def examples(split, category):
    return [
        dspy.Example(**row).with_inputs(
            "category", "question"
        )
        for row in data[split]
        if row["category"] == category
    ]

def evaluate(program, testset, label):
    results = []

    for i, ex in enumerate(testset, 1):
        start = time.perf_counter()
        pred = program(
            category=ex.category,
            question=ex.question
        )

        row = {
            "question": ex.question,
            "expected": ex.answer,
            "actual": pred.answer,
            "correct": metric(ex, pred),
            "seconds": round(time.perf_counter()-start, 2)
        }

        results.append(row)
        print(label, i, "/", len(testset), row, flush=True)

    return results

categories = sorted({
    row["category"] for row in data["train"]
})

report = {}
output = root / "trainer_dspy"
output.mkdir(exist_ok=True)

assert not (
    {normalize(x["question"]) for x in data["train"]}
    & {normalize(x["question"]) for x in data["test"]}
)

for category in categories:
    print("\n=== ACADEMY :", category, "===", flush=True)

    train = examples("train", category)
    test = examples("test", category)

    before = evaluate(
        dspy.Predict(Academy), test, "AVANT"
    )

    optimizer = BootstrapFewShot(
        metric=metric,
        max_bootstrapped_demos=2,
        max_labeled_demos=3,
        max_rounds=1
    )

    program = optimizer.compile(
        dspy.Predict(Academy),
        trainset=train
    )

    after = evaluate(program, test, "APRES")

    a = sum(x["correct"] for x in before)
    b = sum(x["correct"] for x in after)

    report[category] = {
        "before_score": a,
        "after_score": b,
        "total": len(test),
        "before": before,
        "after": after
    }

    program.save(str(output / (category + ".json")))

    (output / "benchmark.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("BILAN :", category, a, "->", b, "/", len(test))

print("\n=== RESULTATS FINAUX ===")

for category, result in report.items():
    print(
        category,
        result["before_score"], "->",
        result["after_score"], "/",
        result["total"]
    )

print("AVANT :", sum(r["before_score"] for r in report.values()), "/ 40")
print("APRES :", sum(r["after_score"] for r in report.values()), "/ 40")
print("TYSONTRAINER DSPy TERMINE")
