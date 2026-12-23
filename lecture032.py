"""Carnet comparatif hors ligne des deux continuations."""
from pathlib import Path
from html import escape
import json
from lecture031 import STYLE

root=Path(__file__).resolve().parent
folder=root/"runs/v032"
read=lambda path:json.loads(path.read_bytes())
branches=["A+","C"]


def chart(title,curves):
    low=min(min(ys) for ys in curves.values())
    high=max(max(ys) for ys in curves.values())
    svg=f'<article><b>{title}</b><svg viewBox="0 0 360 210" role="img" aria-label="{title}">'
    for ratio in (0,.5,1):
        y=170-135*ratio
        svg+=f'<path d="M58 {y}H340" stroke="#cad5cc"/><text x="0" y="{y+4}" font-size="12">{low+(high-low)*ratio:.3f}</text>'
    for branch,color in zip(branches,("#146955","#bd4820")):
        points=[]
        for i,v in enumerate(curves[branch]):
            x=58+i*28
            y=170-135*(v-low)/max(.000001,high-low)
            points.append(f"{x},{y}")
            svg+=f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"><title>{branch} +{50*i} · {v:.4f}</title></circle>'
        svg+=f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2.5"/>'
    return svg+'<text x="53" y="195" font-size="12">0</text><text x="142" y="195" font-size="12">Étapes ajoutées</text><text x="315" y="195" font-size="12">500</text></svg></article>'

def render():
    tracks={b:read(folder/b/"metrics.json")["track"] for b in branches}
    tests={b:read(folder/b/"test.json") for b in branches}
    stats={b:read(root/f"runs/v031/diagnostic/{b}.eval.json") for b in ("bigramme","trigramme")}
    rows=[]
    for b in branches:
        t=tracks[b]
        v=tests[b]
        duration=t["seconds"]
        rows.append(f"""<tr><td>{b}</td><td>{v['before']['bits_character']:.4f}</td>
        <td>{v['after']['bits_character']:.4f}</td><td>+{v['selected']}</td><td>{t['chars']:,}</td>
        <td>{duration:.1f} s</td><td>{max(r['peak_mib'] for r in t['history']):.1f} Mio</td></tr>""")
    graphs=[]
    for title,key,sub in (("Perte d’apprentissage","train","nll_token"),("Perte de validation","validation","nll_token"),
                           ("Bits par caractère en validation","validation","bits_character"),("Mémoire résidente en Mio","rss_mib",None)):
        graphs.append(chart(title,{b:[r[key][sub] if sub else r[key] for r in tracks[b]["history"]] for b in branches}))
    bar=""
    values={b:d["score"]["bits_character"] for b,d in stats.items()}
    for b in branches:
        for stage,label in (("before","avant"),("after","après")):
            values[b+" "+label]=tests[b][stage]["bits_character"]
    for label,v in sorted(values.items(), key=lambda a:a[1]):
        bar+=f'<div class="bar"><span>{label}</span><progress max="5" value="{v}"></progress><b>{v:.4f}</b></div>'
    stages={b:{r["step"]:r["generations"] for r in tracks[b]["history"] if "generations" in r} for b in branches}
    steps=sorted(set(stages["A+"])|set(stages["C"]))
    cards=[]
    for step in steps:
        for i,sample in enumerate(next(x[step] for x in stages.values() if step in x)):
            s=sample["seed"]
            pair=""
            for b in branches:
                if step not in stages[b]:
                    continue
                obj=stages[b][step][i]
                assert obj["prompt"]==sample["prompt"] and obj["seed"]==s
                label=" · meilleure validation" if step==tests[b]["selected"] else ""
                body=escape(obj["continuation"]) or "<em>Sortie vide</em>"
                pair+=f'<article data-model="{b}"><b>{b}{label}</b><p>{body}</p></article>'
            cards.append(f"""<section data-seed="{s}" data-prompt="{i//2}" data-step="{step}">
            <small>+{step} · graine {s}</small><h3>{escape(sample['prompt'])}</h3>
            <div class="grid">{pair}</div></section>""")
    options="".join(f'<option value="{i}">{escape(x["prompt"])}</option>' for i,x in enumerate(stages["C"][0][::2]))
    ticks="".join(f'<option value="{i}">+{i}</option>' for i in steps)
    html=f"""<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>TysonLM 0.3.2 · Avant et après</title><style>{STYLE}
    .bar{{display:grid;grid-template-columns:104px 1fr 60px;gap:12px;margin:9px 0}}
    .bar progress{{width:100%;height:22px}} select{{max-width:100%}} nav{{position:sticky;top:0}}
    .grid{{grid-template-columns:repeat(auto-fit,minmax(min(100%,410px),1fr))}}
    </style><header><small>TYSONLM / 0.3.2 / CPU</small><h1>Deux modèles au fil des étapes</h1>
    <p>Les résultats après entraînement utilisent les poids sélectionnés sur la validation. Le test porte sur Bel-Ami.</p></header>
    <div class="scroll"><table><tr><th>Modèle</th><th>BPC avant</th><th>BPC après</th><th>Meilleur pas</th>
    <th>Caractères tirés</th><th>Durée</th><th>Pic RAM</th></tr>{''.join(rows)}</table></div>
    <h2>Test commun</h2><p>Bits par caractère, échelle de 0 à 5. Plus bas est meilleur.</p>{bar}
    <h2>Courbes de suivi</h2><p><b style="color:#146955">A+ en vert</b> · <b style="color:#bd4820">C en orange</b>.
    Survoler les points pour lire les mesures. Les pertes sont en nats par token.</p><div class="grid">{''.join(graphs)}</div>
    <h2>Carnet de lecture</h2><p>Texte brut · 80 caractères maximum · température 0,85 · top-k 32 · top-p 0,95.
    Un modèle n’est affiché que si sa génération a été enregistrée à cette étape. Durée interne cumulée du parcours conservé, hors démarrage et calculs perdus. A+ s’arrête à +450 par prudence après une pause mémoire.</p>
    <nav><select aria-label="Modèle" id="model"><option value="">A+ et C</option><option>A+</option><option>C</option></select>
    <select aria-label="Étape" id="step"><option value="">Toutes les étapes</option>{ticks}</select>
    <select aria-label="Graine" id="seed"><option value="">Deux graines</option><option>42</option><option>87</option></select>
    <select aria-label="Amorce" id="prompt"><option value="">Toutes les amorces</option>{options}</select>
    <button id="reset">Réinitialiser</button></nav><p id="count"></p>{''.join(cards)}"""
    html+="""<script>
    const selectors=[...document.querySelectorAll('select')];
    function refresh(){
      let visible=0;
      for(const row of document.querySelectorAll('section')){
        let hide=selectors.some(s=>s.id!='model'&&s.value&&s.value!=row.dataset[s.id]);
        let n=0;
        for(const card of row.querySelectorAll('article')){
          card.hidden=!!(selectors[0].value&&card.dataset.model!==selectors[0].value);
          if(!card.hidden)n++;
        }
        row.hidden=hide||!n;if(!row.hidden)visible+=n;
      }
      document.querySelector('#count').textContent=visible+' sorties affichées';
    }
    document.addEventListener('change',refresh);
    document.querySelector('#reset').onclick=()=>{selectors.forEach(x=>x.value='');refresh()};
    refresh();
    </script></html>"""
    (root/"rapports/LECTURE-v032.html").write_text(html,encoding="utf-8")


if __name__=="__main__":
    render()
