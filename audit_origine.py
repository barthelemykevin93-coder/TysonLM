"""Vérification optionnelle en lecture seule de la copie v0.1 connue."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import torch

from configuration import ROOT
from experience import load_model

HASHES = {
    "corpus.txt": "DEA44F4A58CE37683F6C5BEF51A26DBB65BB693AC22E03947BF301146BFE76E7",
    "README.md": "5860C51225BA7E320456E30076BCF8F769940A52DBC19AFDBF91E92847474DC9",
    "requirements.txt": "CB76C07768761E43E96E51BB01DA1D872645E50ADCD447DC43173A6B500C445B",
    "tysonlm.py": "A970772CD992AA93EB162D4ACB7B544778289D47B4F0F3CFA82BAF1C375A6888",
}


def verifier(dossier: Path) -> dict:
    for nom, attendu in HASHES.items():
        if sha256((dossier / nom).read_bytes()).hexdigest().upper() != attendu:
            raise ValueError(f"Sauvegarde différente de l’original : {nom}")
    source = (dossier / "corpus.txt").read_text(encoding="utf-8")
    chars = sorted(set(source))
    spec = importlib.util.spec_from_file_location("original_tysonlm", dossier / "tysonlm.py")
    original = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(original)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    ancien = original.TysonLM(len(chars))
    ids = torch.tensor([chars.index(c) for c in source])
    x = torch.stack((ids[:128], ids[128:256]))
    y = torch.stack((ids[1:129], ids[129:257]))
    prediction = ancien(x)
    perte = original.F.cross_entropy(prediction.flatten(0, 1), y.flatten())
    perte.backward()
    if not all(torch.isfinite(p.grad).all() for p in ancien.parameters()):
        raise ArithmeticError("Gradient non fini")
    ancien.eval()
    with TemporaryDirectory() as dossier_test:
        fichier = Path(dossier_test) / "original.pt"
        torch.save(dict(weights=ancien.state_dict(), chars=chars, context=128), fichier)
        actuel, _, _ = load_model(fichier)
        with torch.inference_mode():
            a = ancien(x)
            b = actuel(x)
            modifie = x.clone()
            modifie[:, 64:] = (modifie[:, 64:] + 1) % len(chars)
            ecart = (a - b).abs().max().item()
            futur = (a[:, :64] - ancien(modifie)[:, :64]).abs().max().item()
            torch.testing.assert_close(a, b, atol=0, rtol=0)
            torch.testing.assert_close(a[:, :64], ancien(modifie)[:, :64], atol=0, rtol=0)
    return dict(sha256=HASHES, caracteres=len(source), vocabulaire=len(chars),
                parametres=sum(p.numel() for p in ancien.parameters()),
                dimensions=list(prediction.shape), perte_sur_deux_fenetres=perte.item(),
                gradients_finis=True, ecart_causal=futur, ecart_apres_migration=ecart)


if __name__ == "__main__":
    print(json.dumps(verifier(ROOT.parents[1] / "TysonLM_original_20261218"), indent=2))
