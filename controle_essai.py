"""Vérification en lecture seule des poids et des mesures de l’essai 001."""
from hashlib import sha256
import json
import math
from pathlib import Path

import torch

from configuration import ROOT, Config, resources
from donnees import Corpus, read_text
from experience import Experiment, load_model
from mesures import evaluate, sample
from studio import GenerationLocale


def references(train, data, n):
    """Références avec lissage de Laplace et bigramme interpolé (10 pseudo-comptes)."""
    uni = torch.bincount(train, minlength=n).double() + 1
    uni /= uni.sum()
    bi = torch.bincount(train[:-1]*n + train[1:], minlength=n*n).double().view(n, n)
    bi += 10 * uni
    bi /= bi.sum(1, keepdim=True)
    target = data[1:]
    return {"unigramme": -uni[target].log().mean().item(),
            "bigramme": -bi[data[:-1], target].log().mean().item()}


def verifier(path: Path) -> dict:
    cfg = Config.read()
    torch.set_num_threads(cfg.threads)
    resources(cfg.min_free_mib)
    corpus = Corpus.open(ROOT/"donnees/apprentissage.txt", ROOT/"donnees/validation.txt", cfg.context)
    test_path = ROOT/"donnees/test.txt"
    test = corpus.tokenizer.encode(read_text(test_path))
    model, tok, state = load_model(path)
    if state["hashes"] != corpus.hashes or tok.chars != corpus.tokenizer.chars:
        raise ValueError("Données différentes de l’essai.")
    if state["step"] != 100:
        raise ValueError("Essai 001 incomplet.")
    scores = {}
    train_text = corpus.tokenizer.decode(corpus.train)
    sequences = {train_text[i:i+cfg.context] for i in range(len(train_text)-cfg.context+1)}
    for key, data in (("validation", corpus.validation), ("test", test)):
        texte = tok.decode(data)
        communes = sum(texte[i:i+cfg.context] in sequences for i in range(len(texte)-cfg.context+1))
        scores[key] = dict(caracteres=len(data), fenetres_communes=communes,
                           **references(corpus.train, data, len(tok.chars)))
    # Même premier caractère et mêmes cibles, dans un autre ordre.
    # Le test n'affecte ni le modèle, ni le tirage des lots.
    rng = torch.Generator().manual_seed(cfg.seed)
    scores["test"]["melanges"] = []
    for _ in range(5):
        shuffle = torch.cat((test[:1], test[1:][torch.randperm(len(test)-1, generator=rng)]))
        scores["test"]["melanges"].append(evaluate(model, shuffle, cfg.batch))
    reference = json.loads((ROOT/"rapports/avant.json").read_text(encoding="utf-8"))
    if reference["history"][0]["samples"] != state["history"][0]["samples"]:
        raise ValueError("Génération initiale non reproduite.")
    verification = []
    for row in state["history"]:
        step = row["step"]
        archive = path.with_suffix(f".step-{step:03d}.pt")
        exp = Experiment(cfg, corpus)
        opt = exp.optimizer()
        exp.restore(archive, opt)
        if exp.step != step or exp.history[-1] != row:
            raise ValueError("Étapes ou historique incohérents.")
        if not all(torch.isfinite(p).all() for p in exp.model.parameters()):
            raise ValueError("Poids non finis.")
        if step:
            if len(opt.state) != len(list(model.parameters())):
                raise ValueError("État AdamW incomplet.")
            for values in opt.state.values():
                if values["step"].item() != step or not all(torch.isfinite(v).all() for v in values.values()):
                    raise ValueError("État AdamW incorrect.")
        for name, tokens in (("train", corpus.train), ("validation", corpus.validation)):
            measured = evaluate(exp.model, tokens, cfg.batch)
            if not math.isclose(measured, row[name+"_nll"], abs_tol=1e-6):
                raise ValueError(f"{name}, perte non reproduite à {step}.")
        if step in (0, 100):
            scores["test"][f"etape_{step}"] = evaluate(exp.model, test, cfg.batch)
        if step == 100:
            for a, b in zip(exp.model.parameters(), model.parameters(), strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
        verification.append(dict(etape=step, sha256=sha256(archive.read_bytes()).hexdigest(),
                                 etats_adam=len(opt.state)))
    exemples = []
    for i, prompt in enumerate(("Le soir ", "— Pourquoi ", "Sous la pluie, ")):
        adapter = GenerationLocale(model, tok, longueur=100, temperature=.8, graine=80+i)
        suite = adapter.continuer(prompt)
        if prompt + suite != sample(model, tok, prompt, 100, 80+i, .8):
            raise ValueError("Désaccord entre le studio et la génération.")
        exemples.append(prompt + suite)
    return dict(archives=verification, scores=scores, exemples=exemples,
                poids_sha256=sha256(path.read_bytes()).hexdigest(),
                test_sha256=sha256(read_text(test_path).encode()).hexdigest())


if __name__ == "__main__":
    print(json.dumps(verifier(ROOT/"runs/essai-001/tysonlm.pt"), indent=2, ensure_ascii=False))
