"""Contrôle du diagnostic terminé, sans pas d’optimisation."""
import json
from zipfile import ZipFile

import torch

from reseau031 import (ROOT, OUT, Trial, BRANCHES, read_checkpoint, sha, measure, monitor)


def verify():
    archive = ROOT/"TysonLM_v0.3.zip"
    if sha(archive.read_bytes()) != "1a493f3f6b82103e5ccf3f1eabd72b8563090938a3a029b36f405732bc54e145":
        raise ValueError("Empreinte de la sauvegarde v0.3 modifiée.")
    with ZipFile(archive) as z:
        for path in z.namelist():
            if path not in {"tysonlm.py","README.md","FEUILLE_DE_ROUTE.md"}:
                if z.read(path)!=(ROOT/path).read_bytes():
                    raise ValueError(f"Référence modifiée : {path}")
    traces = set()
    for b in BRANCHES:
        monitor()
        exp = Trial(b,"diagnostic")
        exp.restore()
        traces.add(exp.track["trace"])
        if exp.track["step"]!=50 or exp.track["tokens"]!=12740:
            raise ValueError("Budget non reproduit.")
        for kind in ("last","best"):
            path = exp.directory/(kind+".pt")
            model,state = read_checkpoint(path)
            row = state["track"]["history"][-1]
            if kind=="best" and row["step"]!=exp.track["best_step"]:
                raise ValueError("Meilleure étape invalide.")
            if measure(model,exp.val) != row["validation"]:
                raise ValueError("Validation non reproduite.")
            moments = state["optimizer"]["state"]
            if len(moments)!=len(list(model.parameters())) or not all(
                    v["step"].item()==row["step"] and all(torch.isfinite(k).all() for k in v.values())
                    for v in moments.values()):
                raise ValueError("Moments AdamW incorrects.")
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError("Paramètres non finis.")
            print(b,kind,row["step"],sha(path.read_bytes()))
        del exp,model,state,moments
    if len(traces)!=1:
        raise ValueError("Ordre des blocs différent.")
    print("Ordre des lots",traces.pop())
    folder = OUT/"diagnostic"
    files = list(folder.glob("*.eval.json"))
    if len(files)!=8:
        raise ValueError("Comparaison incomplète.")
    for path in files:
        result = json.loads(path.read_bytes())
        if len(result["samples"])!=20 or result["score"]["characters"]!=621289:
            raise ValueError("Nombre de textes ou de caractères incorrect.")
        if result["model"] in BRANCHES:
            point = ROOT/result["checkpoint"]
            if result["sha256"]!=sha(point.read_bytes()):
                raise ValueError("Checkpoint évalué différent.")
    print("8 prédicteurs, 160 sorties")


if __name__=="__main__":
    verify()
