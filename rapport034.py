"""Tableau local reconstruit uniquement depuis les artefacts de l'expérience."""
import json,re,html
from pathlib import Path
from collections import Counter
from statistics import mean
from hashlib import sha256
root=Path(__file__).resolve().parent
base=root/'runs/v034'
def get(name):
    return json.loads((base/(name+'.json')).read_bytes())
rows=get('log')
stats=get('stats')
a,b=get('before'),get('after')
best=min(rows,key=lambda r:r['val'])
assert a['options']==b['options']
assert stats['sha']==sha256((root/'dialogues034.txt').read_bytes()).hexdigest()
words=lambda s:re.findall('[^\\W\\d_]+',s.casefold())
train=[line.split('|')[1:] for line in (root/'dialogues034.txt').read_text(encoding='utf8').splitlines() if line.startswith('train ')]
answers=[t for line in train for t in line[1::2]]
vocab=set(words(' '.join(t for line in train for t in line)))
def metrics(data):
    texts=[r['output'] for r in data['results']]
    tokens=words(' '.join(texts))
    grams=[s[i:i+4] for s in texts for i in range(len(s)-3)]
    return (len(tokens),sum(t in vocab for t in tokens),len(grams)-len(set(grams)),len(grams),
            sum(s in answers for s in texts),sum(r['end']=='fin' for r in data['results']))
def curve(key,label):
    values=[r[key] for r in rows]
    low,high=min(values),max(values)
    pts=' '.join(f'{12+576*i/(len(values)-1):.2f},{164-146*(v-low)/(high-low):.2f}' for i,v in enumerate(values))
    return f'<section><h2>{label}</h2>Max {high:.3f}<svg viewBox="0 0 600 180"><polyline points="{pts}" stroke="#ffac59" fill="none" stroke-width="2"/></svg>Min {low:.3f} · mises à jour 1 à {len(rows)}</section>'
esc=html.escape
page=f"""<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>TysonLM · Expérience 034</title><style>body{{margin:4vw auto;padding:0 4vw;max-width:1080px;background:#111114;color:#eee;font:16px/1.6 Segoe UI,sans-serif}}h1{{font-size:clamp(28px,5vw,57px);line-height:1.04}}h2{{font-size:20px}}b,a,summary{{color:#ffac59}}section,article{{background:#202024;padding:18px;border-radius:16px;margin:12px 0}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,330px),1fr));gap:12px}}svg{{width:100%;display:block}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}table{{width:100%;text-align:left}}td,th{{border-bottom:1px solid #444;padding:6px}}summary{{cursor:pointer}}</style>
<b>TYSONLM / 0.3.4 · CPU</b><h1>Apprendre à répondre</h1>
<p>{len(rows)} mises à jour au total · {sum(r['tokens'] for r in rows):,} tokens en entrée hors remplissage · {sum(r['targets'] for r in rows):,} cibles actives · {sum(r['seconds'] for r in rows):.1f} s de calcul et validation cumulés hors écriture de last.pt et démarrages · pic Python {max(r['peak_mib'] for r in rows)} Mio · minimum disponible échantillonné {min(r['available_mb'] for r in rows)} Mo</p>
<section><h2>Perte par token de réponse · validation</h2><table><tr><th>Modèle</th><th>Étape de branche</th><th>Perte</th></tr>
<tr><td>C historique</td><td>0</td><td>{stats['validation']:.4f}</td></tr>"""
for label,r in [('A complet',rows[9]),('B masqué',rows[19]),('Meilleur '+best['method'],best),('Dernier',rows[-1])]:
    page+=f"<tr><td>{label}</td><td>{r['step']}</td><td>{r['val']:.4f}</td></tr>"
page+='</table></section><div class="grid">'+curve('train','Entraînement · lot courant')+curve('val','Validation · réponses et fin')+'</div>'
page+=f"""Les dix premières mises à jour utilisent A. B repart des mêmes poids au point 11. Les pertes d’entraînement portent sur des cibles différentes. La validation commune porte sur seulement 176 tokens et sert à choisir le minimum, au point {best['index']}.
<h2>Transfert littéraire · Bel-Ami</h2><b>{a['literature']['bits_character']:.4f} → {b['literature']['bits_character']:.4f} bits par caractère</b> · plus bas est préférable. Même protocole historique, 621 289 positions encodées.
<h2>Générations sur les familles réservées</h2>
Température 0,85 · top-k 32 · top-p 0,95 · graine 42 à chaque tour · 32 nouveaux tokens maximum. Le second tour réutilise la sortie réelle de chaque modèle.
<p>Grille de lecture manuelle par l’ingénieur IA. 0 = aucune réponse interprétable à la demande, 1 = fragment pertinent mais incomplet, 2 = réponse intelligible et adaptée. Aucun juge humain indépendant.</p>"""
for name,data in [('Avant',a),('Après',b)]:
    total,known,repeat,count,exact,eos=metrics(data)
    print(name,metrics(data))
    page+=f'<p><b>{name}</b> · {known}/{total} mots présents dans le train · {repeat}/{count} fragments de quatre caractères déjà vus dans ces sorties · {exact} réponses identiques au train · {eos} fins spontanées.</p>'
page+='<p>Le lexique du train est très restreint. Les répétitions entre réponses dépendent de la graine et de leur longueur. Ces indicateurs ne mesurent ni la grammaire ni la compréhension.</p>'
grades=get('lecture')
control=get('controle')
page+='<section><h2>Les questions influencent-elles la réponse ?</h2><table><tr><th>Perte</th><th>Train</th><th>Test</th><th>Test décalé</th></tr>'
for model,v in control.items():
    page+=f"<tr><td>{model}</td><td>{v['train']:.3f}</td><td>{v['test']:.3f}</td><td>{v['permutation']:.3f}</td></tr>"
page+='</table><p>Réponses de référence imposées, fin comprise. Décaler circulairement les questions d’un rang ne pénalise pas le modèle sur ce petit test. La baisse de perte ne prouve donc pas la compréhension. Le second tour utilise ici la première réponse de référence.</p></section>'
page+='<p>Les dix sorties restent hors sujet. Le meilleur modèle a reçu 48 mises à jour B. Au-delà, la validation se dégrade. Les 280 dernières mises à jour ont pris 80,65 s, lancement et sauvegardes compris. Le temps mural des deux essais initiaux n’a pas été chronométré séparément.</p>'
for i,(old,new) in enumerate(zip(a['results'],b['results'],strict=True)):
    assert old['question']==new['question']
    page+=f"<article><h2>{i+1} · {esc(old['question'])}</h2><div class=grid>"
    for j,(label,r) in enumerate([('C 0.3.2',old),('C 0.3.4',new)]):
        page+=f"""<div><b>{label} · {grades[i][j]}/2</b><pre>{esc(r['output'])}</pre><details><summary>Entrée exacte · {r['end']}</summary><pre>{esc(r['prompt'])}</pre></details></div>"""
    page+='</div></article>'
page+='<a href="../README.md">Guide</a> · <a href="../runs/v034/log.json">Journal</a> · <a href="../dialogues034.txt">Corpus</a></html>'
(root/'rapports/V034.html').write_text(page,encoding='utf8')
print(best)
