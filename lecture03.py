"""Transformer les mesures locales en fiche HTML autonome, sans requête réseau."""
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "runs/v03/rapide"
LABELS = {"v02":"v0.2 · caractères","A":"A · caractères","B":"B · BPE","bigram":"Bigramme"}
STYLE = """
*{box-sizing:border-box}body{margin:0 auto;max-width:980px;background:#f8f6f0;color:#153a38;
font:16px/1.53 system-ui,sans-serif;padding:4vw}h1,h2{font-family:Georgia,serif;line-height:1.12}
h1{font-size:clamp(35px,6vw,60px);margin:18px 0}h2{font-size:30px;margin:36px 0 12px}
header{border-top:5px solid #154541;padding-top:22px}small{letter-spacing:.11em;font-weight:700}
.intro{font:21px/1.55 Georgia,serif;max-width:780px}.bar{display:grid;align-items:center;
grid-template-columns:145px 1fr 54px;gap:14px;margin:14px 0;font-weight:600}
.bar div{background:#e2e6df}.bar span{display:block;height:18px;background:#557477}
.A span{background:#b24a22}.bigram span{background:#14614f}
details{border-top:1px solid #bcc9c3;padding:14px 0}summary{cursor:pointer;font-weight:600}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px;margin:16px 0}
article{background:white;border:1px solid #d5dad3;padding:16px;border-radius:6px;min-width:0}
article p{white-space:pre-wrap;overflow-wrap:anywhere;font:18px/1.5 Georgia,serif;color:#172728}
footer{font-size:14px;margin-top:30px;border-top:2px solid #154541;padding-top:12px}
@media print{details>*{display:block}article{break-inside:avoid}}
"""


def render():
    models = json.loads((DATA/"benchmark.json").read_text(encoding="utf-8"))["models"]
    rows, panels = [], []
    for key,label in LABELS.items():
        value = models[key]["metric"]["bits_character"]
        number = f"{value:.3f}".replace(".",",")
        rows.append(f'<div class="bar {key}">{label}<div><span style="width:{value/5:.2%}"></span></div>{number}</div>')
    for i, sample in enumerate(models["A"]["samples"]):
        cards = []
        for key,label in LABELS.items():
            obj = models[key]["samples"][i]
            if (obj["seed"],obj["prompt"]) != (sample["seed"],sample["prompt"]):
                raise ValueError("Échantillons non appariés.")
            body = escape(obj["continuation"]) or "<em>Fin immédiate, sortie vide</em>"
            cards.append(f'<article><b>{label}</b><p>{body}</p></article>')
        opened = " open" if i == 0 else ""
        panels.append(f'<details{opened}><summary>{escape(sample["prompt"])} · graine {sample["seed"]}</summary>'
                      f'<div class="grid">{"".join(cards)}</div></details>')
    page = f"""<!doctype html><html lang="fr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TysonLM v0.3 · Carnet de lecture</title><style>{STYLE}</style>
<header><small>TYSONLM  /  V0.3  /  ESSAI RAPIDE</small><h1>Quatre prédicteurs,<br>les mêmes scènes</h1>
<p class="intro">Après 50 étapes, A réduit de 4,4 % le coût de prédiction par rapport à v0.2.
Le bigramme reste en tête. Aucun des quatre prédicteurs ne soutient un dialogue lisible.</p></header>
<h2>Prédire 1 398 caractères inédits</h2>
<p>Bits par caractère, échelle de 0 à 5. Une barre courte indique une meilleure prédiction.</p>
{''.join(rows)}
<p>A poursuit v0.2. B commence avec des poids aléatoires. Cette différence empêche d’attribuer
l’écart au seul tokenizer. Deux scènes constituent un test limité.</p>
<h2>Les 32 continuations brutes</h2>
<p>Déplie une amorce pour comparer les quatre réponses. Les retours à la ligne et les espaces sont conservés.
Les cartes affichent uniquement la suite générée.</p>
{''.join(panels)}
<footer>80 caractères au maximum · température 0,85 · top-k 32 · top-p 0,95.
Les quatre amorces ont été répétées avec deux graines. La feuille est entièrement locale.</footer></html>"""
    (ROOT/"rapports/LECTURE-v03.html").write_text(page,encoding="utf-8")


if __name__ == "__main__":
    render()
