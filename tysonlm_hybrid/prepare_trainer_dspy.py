import json
import random
from pathlib import Path
from collections import defaultdict

root = Path(__file__).resolve().parent.parent
source = root / "tysontrainer" / "academy.json"
rows = json.loads(source.read_text(encoding="utf-8-sig"))

groups = defaultdict(dict)

for row in rows:
    if len(row) != 5:
        continue
    question, answer, uid, seq, category = row
    if uid or not isinstance(question, str) or not isinstance(answer, str):
        continue
    if not question.strip() or not answer.strip():
        continue
    key = question.strip().casefold()
    groups[category].setdefault(key, set()).add(answer.strip())

rng = random.Random(42)
train, test = [], []

print("TYSONTRAINER - DSPy")
print("Exercices historiques :", len(rows))

for category, items in sorted(groups.items()):
    examples = [
        {"question": q, "answer": next(iter(a)), "category": category}
        for q, a in items.items() if len(a) == 1
    ]
    rng.shuffle(examples)

    print(category, ":", len(examples))

    if len(examples) >= 16:
        train.extend(examples[:8])
        test.extend(examples[8:16])

assert not (
    {x["question"] for x in train}
    & {x["question"] for x in test}
)

output = {
    "train": train,
    "test": test
}

target = root / "tysonlm_hybrid" / "trainer_dspy_dataset.json"
target.write_text(
    json.dumps(output, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("Optimisation :", len(train))
print("Evaluation :", len(test))
print("Dataset :", target)
