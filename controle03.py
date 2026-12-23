"""Contrôle reproductible sans apprentissage de l'essai rapide et de l'archive."""
from zipfile import ZipFile
import json

import torch

from apprentissage03 import ROOT, OUT, Run, load03, evaluate
from corpus03 import build, digest
from benchmark03 import generate


def verify():
    archive = ROOT/"TysonLM_v0.2.zip"
    if digest(archive.read_bytes()) != "37a240487880c34f1298560c7e8327a1f7a92c198453e9c426a30a138afa7b3b":
        raise ValueError("Archive v0.2 altérée.")
    with ZipFile(archive) as z:
        for name in z.namelist():
            if name.startswith(("runs/","rapports/","donnees/")) and (ROOT/name).read_bytes() != z.read(name):
                raise ValueError(f"Référence v0.2 modifiée : {name}")
    docs,stats = build()
    reference = (ROOT/"donnees/apprentissage.txt").read_text(encoding="utf-8")
    if any(doc[i:i+64] in reference for doc in docs["test"] for i in range(len(doc)-63)):
        raise ValueError("Passage du test déjà dans l'apprentissage v0.2.")
    base = OUT/"rapide"
    benchmark = json.loads((base/"benchmark.json").read_text(encoding="utf-8"))
    results = {}
    for branch in ("A","B"):
        r = Run(branch,"rapide",docs,stats)
        original = [p.detach().clone() for p in r.model.parameters()]
        r.restore()
        if r.track["step"] != 50 or len(r.opt.state) != len(original):
            raise ValueError("État final incomplet.")
        if not all(not torch.equal(p,q) and torch.isfinite(q).all()
                   for p,q in zip(original,r.model.parameters(),strict=True)):
            raise ValueError("Poids incorrects.")
        rng = torch.Generator().manual_seed(r.cfg["seed"])
        for _ in range(50):
            torch.randint(len(r.train_rows),(4,),generator=rng)
        if not torch.equal(rng.get_state(),r.rng.get_state()):
            raise ValueError("Tirage différent de la séquence attendue.")
        for row in r.track["history"]:
            step = row["step"]
            path = r.directory/f"step-{step:05}.pt"
            model,codec,state = load03(path)
            if state["meta"] != r.meta or state["track"]["step"] != step:
                raise ValueError("Métadonnées incompatibles.")
            if evaluate(model,r.val) != row["validation"]:
                raise ValueError("Évaluation non reproduite.")
            moments = state["optimizer"]["state"]
            if step and (len(moments)!=len(original) or not all(
                    v["step"].item()==step and all(torch.isfinite(k).all() for k in v.values())
                    for v in moments.values())):
                raise ValueError("État AdamW invalide.")
            results[f"{branch}-{step}"] = digest(path.read_bytes())
        stored = benchmark["models"][branch]
        if stored["meta"]["sha256"] != results[f"{branch}-50"]:
            raise ValueError("Modèle de comparaison différent du dernier checkpoint.")
        for item in stored["samples"]:
            replay = generate(r.model,r.codec,item["prompt"],seed=item["seed"])
            if replay["continuation"] != item["continuation"]:
                raise ValueError("Sortie non reproduite.")
    print(json.dumps(results,indent=2))


if __name__ == "__main__":
    verify()
