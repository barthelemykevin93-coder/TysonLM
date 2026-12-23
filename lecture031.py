"""Carnet autonome. Les données affichées sont les sorties brutes du benchmark."""
from pathlib import Path
from html import escape
import json

ROOT = Path(__file__).resolve().parent
STYLE = """
*{box-sizing:border-box}body{margin:auto;max-width:1260px;background:#f8f6f0;color:#153a38;
font:16px/1.53 system-ui,sans-serif;padding:3vw}h1,h2{font-family:Georgia,serif;line-height:1.15}
h1{font-size:clamp(36px,5vw,58px);margin:18px 0}h2{font-size:29px;margin:36px 0 14px}
header{border-top:5px solid #154541;padding-top:22px}small{letter-spacing:.08em;font-weight:650}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,270px),1fr));gap:12px}
article{background:white;border:1px solid #d5dad3;padding:16px;border-radius:6px;min-width:0}
article p{white-space:pre-wrap;overflow-wrap:anywhere;font:18px/1.5 Georgia,serif;color:#172728}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;background:white}
td,th{text-align:left;padding:9px;border-bottom:1px solid #d5dad3;font-size:14px}
th{background:#154541;color:white}progress{accent-color:#b24a22;width:100px}
nav{display:flex;flex-wrap:wrap;gap:12px;background:#e2ebe6;padding:14px;align-items:center}
select,button{padding:7px;color:inherit;background:white;border:1px solid #82a89c;border-radius:6px}
[hidden]{display:none!important}.scroll{overflow:auto}svg{width:100%;height:auto}
section{padding:1em 0;border-bottom:1px solid #c0ccc7}code{overflow-wrap:anywhere}
"""
def chart(row):
    points = row["history"]
    if not points:
        return ""
    def line(key,color):
        values = [r[key]["bits_character"] for r in points]
        coords = " ".join(f"{22+i*246/max(1,len(points)-1):.2f},{142-v*15:.2f}"
                          for i,v in enumerate(values))
        return f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3"/>'
    labels = " · ".join(f'{r["step"]} → {r["validation"]["bits_character"]:.3f}' for r in points)
    return f"""<article data-model="{row['model']}"><b>{row['model']}</b>
    <svg viewBox="0 0 285 160" aria-label="Pertes en bits par caractère">
    <path d="M22 7V142H270 M22 82H270 M22 22H270" stroke="#cfdbd6" fill="none"/>
    <g font-size="12"><text x="5" y="146">0</text><text x="5" y="86">4</text>
    <text x="5" y="26">8</text></g>{line("train","#b24a22")}{line("validation","#126758")}</svg>
    <small>Étape → validation</small><br>{labels}</article>"""


def render(name="diagnostic"):
    folder = ROOT/"runs/v031"/name
    data = [json.loads(p.read_bytes()) for p in folder.glob("*.eval.json")]
    if len(data)!=8 or not all(o["protocol"]==data[0]["protocol"] for o in data):
        raise ValueError("Comparatif incomplet.")
    data.sort(key=lambda x:x["score"]["bits_character"])
    models, types, rows, graphs, sections = [],set(),[],[],[]
    for item in data:
        label = escape(item["model"])
        models.append(f'<label><input type="checkbox" checked value="{label}"> {label}</label>')
        s,t = item["summary"],item["score"]
        value = t["bits_character"]
        graphs.append(chart(item))
        rows.append(f"""<tr data-model="{label}"><td><b>{label}</b></td><td>{item['params'] or 'stat.'}</td>
        <td>{item['train_s']:.2f}</td><td>{value:.3f} <progress max="6" value="{value}"></progress></td>
        <td>{s['known']:.1%}</td><td>{s['repeat']:.1%}</td><td>{s['characters_s']:.0f}</td>
        <td><code>{escape(item['checkpoint'])}</code></td></tr>""")
    for index,sample in enumerate(data[0]["samples"]):
        kind = escape(sample["type"])
        types.add(kind)
        cards = []
        for obj in data:
            other = obj["samples"][index]
            if any(other[k]!=sample[k] for k in ("prompt","type","seed")):
                raise ValueError("Échantillons non appariés.")
            label = escape(obj["model"])
            output = escape(other["text"]) or "<em>Sortie vide</em>"
            cards.append(f'<article data-model="{label}"><b>{label}</b><p>{output}</p></article>')
        sections.append(f"""<section data-kind="{kind}" data-seed="{sample['seed']}">
        <small>{kind} · graine {sample['seed']}</small><h3>{escape(sample['prompt'])}</h3>
        <div class="grid">{''.join(cards)}</div></section>""")
    options = "".join(f"<option>{t}</option>" for t in sorted(types))
    page = f"""<!doctype html><html lang="fr"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>TysonLM · Carnet 0.3.1</title><style>{STYLE}</style>
    <header><small>TYSONLM / 0.3.1 / {name.upper()}</small>
    <h1>Huit lectures d’une même scène</h1>
    <p>10 amorces × 2 graines × 8 prédicteurs. Toutes les continuations sont présentées sans correction.</p></header>
    <nav>{''.join(models)}<button id="reset">Tout afficher</button></nav>
    <h2>Prédiction sur le test inédit</h2>
    <p>Une barre plus courte correspond à un coût moindre en bits par caractère (BPC).
    Durée interne de la dernière expérience, hors entraînements hérités.
    Pour les modèles statistiques, durée des comptages locaux communs aux deux ordres.</p>
    <div class="scroll"><table><thead><tr><th>Modèle</th><th>Poids</th><th>Durée (s)</th><th>BPC ↓</th>
    <th>Mots du corpus</th><th>Répétition</th><th>Car./s</th><th>Checkpoint</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div>
    <h2>Évolution pendant l’entraînement</h2>
    <p><b style="color:#b24a22">Apprentissage</b> et <b style="color:#126758">validation</b>
    sur échantillons fixes, en bits par caractère.</p><div class="grid">{''.join(graphs)}</div>
    <h2>Comparer les suites brutes</h2>
    <p>Température 0,85 · top-k 32 · top-p 0,95 · maximum 80 caractères.
    Les amorces sont affichées au-dessus des suites. Les sorties vides sont signalées.</p>
    <nav><label>Scène <select id="kind"><option value="">Toutes</option>{options}</select></label>
    <label>Graine <select id="seed"><option value="">Les deux</option><option>42</option><option>87</option></select></label></nav>
    {''.join(sections)}"""
    page += """<script>
    const boxes=[...document.querySelectorAll('input')], kind=document.querySelector('#kind'), seed=document.querySelector('#seed');
    function filterRows(){
      const selected=new Set(boxes.filter(b=>b.checked).map(b=>b.value));
      document.querySelectorAll('[data-model]').forEach(x=>x.hidden=!selected.has(x.dataset.model));
      document.querySelectorAll('section').forEach(x=>x.hidden=selected.size===0 ||
        !!(kind.value && x.dataset.kind!==kind.value || seed.value && x.dataset.seed!==seed.value));
    }
    document.addEventListener('change',filterRows);
    document.querySelector('#reset').onclick=()=>{boxes.forEach(b=>b.checked=true);kind.value=seed.value='';filterRows()};
    </script></html>"""
    (ROOT/"rapports"/f"LECTURE-v031-{name}.html").write_text(page,encoding="utf-8")


if __name__=="__main__":
    render()
