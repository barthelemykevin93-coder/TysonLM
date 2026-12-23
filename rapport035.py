"""Générer le rapport hors ligne à partir des journaux, sans dépendance de rendu."""
import json,html
from pathlib import Path
from statistics import mean,median
from collections import Counter
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/v035'
def get(k):
    return json.loads((OUT/(k+'.json')).read_bytes())

def chart(series,maximum):
    colors=['#ffaf62','#6ee1ca','#a9aeff','#fd8698']
    svg='<svg viewBox="0 0 760 278" role="img">'
    xx=lambda i:48+686*i/maximum
    yy=lambda n:245-42*n
    for v in range(1,6):
        svg+=f'<path stroke="#363941" d="M48 {yy(v)}h686"/><text x="15" y="{yy(v)+5}">{v}</text>'
    for i in [0,600,1200,1800,2400,maximum]:
        if i<=maximum:
            svg+=f'<text x="{xx(i)}" y="270" text-anchor="middle">{i}</text>'
    svg+=f'<path stroke="#fff9" stroke-dasharray="4 5" d="M{xx(1800)} 20V245"/>'
    for (name,values),color in zip(series.items(),colors):
        points=' '.join(f'{xx(i):.1f},{yy(v):.1f}' for i,v in values)
        svg+=f'<polyline stroke="{color}" stroke-width="2.6" fill="none" points="{points}"/>'
    return svg+'</svg>'+''.join(f'<b style="color:{c}">● {s}　</b>' for s,c in zip(series,colors))

def table(columns,rows):
    return '<div class="scroll"><table><tr>'+''.join(f'<th>{x}</th>' for x in columns)+'</tr>'+''.join(
        '<tr>'+''.join('<td>'+str(c)+'</td>' for c in r)+'</tr>' for r in rows)+'</table></div>'

def generate():
    data,h,prof=map(get,['data','history','profile'])
    models=[get(n) for n in ['C','C34','D']]
    names=['C 0.3.2','C 0.3.4','D 0.3.5']
    rows=h['log']
    checks=h['checks']
    best=min(checks,key=lambda r:r['score'])
    total=rows[-1]['step']
    num=sum(r['tokens'] for r in rows)
    d=models[-1]
    page="""<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>TysonLM · Étude D</title>
<style>
*{box-sizing:border-box}body{background:#101113;color:#f1f0eb;font:16px/1.6 "Segoe UI",sans-serif;max-width:1190px;margin:auto;padding:3vw}
h1{font-size:clamp(38px,6vw,72px);line-height:1.04;letter-spacing:-.05em;margin:28px 0}
h2{font-size:28px;margin:40px 0 10px;letter-spacing:-.03em}
p,small,td{color:#c3c6cb}a,b,summary{color:#ffaf62}summary{cursor:pointer}
nav{display:flex;flex-wrap:wrap;gap:18px;border-bottom:1px solid #444;padding:12px 0}nav a{text-decoration:none}
section,article{background:#1b1d21;border:1px solid #32343a;border-radius:16px;padding:20px;margin-top:12px;min-width:0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr));gap:12px}
strong{font-size:29px;display:block}svg{width:100%;display:block}text{fill:#ccc;font-size:15px}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{padding:10px 12px;border-bottom:1px solid #373a41;text-align:right}td:first-child,th:first-child{text-align:left}tr:last-child td{color:#ffbd82}
select{max-width:100%;background:#27292e;color:white;border:1px solid #666;padding:10px;border-radius:9px;font:inherit}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:16px/1.6 Consolas,monospace}
</style><nav><b>▼ TYSONLM　/　0.3.5</b><a href="#train">Apprentissage</a><a href="#scores">Tests</a><a href="#read">Lectures</a><a href="#sources">Corpus</a></nav>
<h1>Le français de TysonLM D</h1>
<p>Transformer initialisé aléatoirement · 2 969 423 paramètres · 512 tokens · PyTorch CPU</p>"""
    page+='<div class="grid">'+''.join(f'<section><small>{k}</small><strong>{v}</strong></section>' for k,v in [
        ('Mises à jour',len(rows)),('Entrées hors remplissage',f'{num:,}'.replace(',',' ')),('Temps de boucle',f"{h['wall']:.1f} s"),('Pic Python',f"{max(r['peak'] for r in rows)} Mio")])+'</div>'
    page+=f"""<h2 id="train">Trajectoire d’apprentissage</h2><p>Le point retenu est l’étape <b>{best['step']}</b>, minimum de la moyenne des quatre pertes de validation ({best['score']:.4f} nats). Les deux séries littéraires proviennent de quatre extraits fixes de Madame Bovary. Les séries de dialogue comprennent neuf tours courts et six paires du roman. Ce petit échantillon limite la précision de la sélection.</p>"""
    train={}
    for kind,label in [('texte','Littérature'),('roman','Répliques'),('court','Tours courts')]:
        train[label]=[]
        for start in range(0,len(rows),50):
            block=rows[start:start+50]
            costs=[r['loss'] for r in block if r['kind']==kind]
            if costs:
                train[label].append((block[-1]['step'],mean(costs)))
    page+='<section>Entraînement · moyennes sur fenêtres de 50 étapes'+chart(train,total)+'</section>'
    page+='<section>Validation · pertes par token actif'+chart({title:[(r['step'],r[k]) for r in checks] for title,k in zip(['Texte 128','Texte 512','Répliques','Tours courts'],['lit128','lit512','novel','short'])},total)+'</section>'
    page+='<p>Le trait vertical marque le début de la phase mixte. Les lots littéraires prédisent tous les caractères. Les autres prédisent la réponse et sa fin. Les pertes d’entraînement ne portent donc pas sur les mêmes cibles.</p>'
    page+='<details><summary>Tous les contrôles de validation</summary>'+table(['Étape','Texte 128','Texte 512','Répliques','Courts','Moyenne'],[[r['step']]+[round(r[k],4) for k in ('lit128','lit512','novel','short','score')] for r in checks])+'</details>'
    page+='<h2 id="scores">Comparaison indépendante de la sélection</h2>'
    page+=table(['Modèle','Train¹','Validation¹','Test¹','Bel-Ami · nats','BPC ↓','Tokens/s²','Pic Mio²'],
        [[name]+[round(m['loss'][s],4) for s in ('train','val','test')]+[round(m['literature'][k],4) for k in ('nll','bpc')]+[round(m['chat']['tps'],1),m['resources']['peak']] for name,m in zip(names,models)])
    page+='<p>¹ Pertes recalculées sur les mêmes dialogues courts, réponses de référence et fin imposées. Les intitulés désignent les partitions de cette version. Les modèles C ne les ont pas tous vus. Bel-Ami reprend les 621 289 positions encodées du test historique en blocs de 64. ² Débit des générations de chat sur deux fils, pic du processus complet d’évaluation par modèle. Un seul passage, sensible à la charge Windows.</p>'
    page+='<h2>La bonne question aide-t-elle ?</h2>'
    measures=[]
    for name,m in zip(names,models):
        r=m['contrast']
        measure=lambda k: [sum(z[k]>0 for z in r),round(mean(z[k] for z in r),3)]
        measures.append([name,*measure('delta_similar'),*measure('delta_far'),
          sum(x['delta_similar']>0 for x in r if x['category']=='contexte'),
          sum(r[i]['delta_similar']>0 and r[i+2]['delta_similar']>0 for i in range(len(r)) if not r[i]['variant'])])
    page+=table(['Modèle','Proche /48','Δ proche','Éloignée /48','Δ loin','Contexte /16','Deux formulations /24'],measures)
    page+='<p>12 paires × deux sens × deux formulations. Pour une même réponse, Δ = log P(réponse | question correcte) − log P(réponse | autre question), en nats, fin incluse. On compte les Δ strictement positifs. Les questions éloignées sont décalées de cinq groupes. Les variantes sont corrélées. Les scores ne dépendent pas de la graine et ne suffisent pas à démontrer une compréhension. Les fichiers JSON donnent aussi les écarts entre réponses concurrentes.</p>'
    page+=table(['Générations chat','Fins spontanées /30','Fragments répétés','Données'],[[name,m['chat']['eos'],f"{m['chat']['repeat']:.1%}",f'<a href="../runs/v035/{m["model"]}.json">JSON complet</a>'] for name,m in zip(names,models)])
    page+='<p>Répétition = part des groupes de quatre caractères déjà observés dans les sorties de chat du modèle, sans chevauchement entre textes. Sensible à la longueur des sorties.</p>'
    page+='<h2 id="read">Carnet des sorties brutes</h2><p>Température 0,85 · top-k 32 · top-p 0,95 · maximum 32 tokens de réponse ou 64 de continuation libre. Le tour de suivi reprend la réponse réellement produite.</p><select id="choice">'
    cards=[]
    for i,r in enumerate(d['samples']):
        page+=f'<option value="{i}">{r["options"]["seed"]} · {html.escape(r["question"])}</option>'
        content=''
        for name,m in zip(names,models):
            s=m['samples'][i]
            assert s['question']==r['question']
            content+=f"""<article><b>{name}</b><pre>{html.escape(s['text'])}</pre><small>{s['stop']} · {s['seconds']:.3f} s</small><details><summary>Entrée exacte</summary><pre>{html.escape(s['prompt'])}</pre></details></article>"""
        cards.append('<div class="grid sample">'+content+'</div>')
    page+='</select>'+''.join(cards)+"""<script>const choice=document.querySelector('#choice');choice.onchange=()=>document.querySelectorAll('.sample').forEach((el,i)=>el.style.display=i===choice.selectedIndex?'grid':'none');choice.onchange()</script>"""
    page+='<h2 id="sources">Corpus et calcul</h2>'
    page+=table(['Partition','Paires extraites','Dialogues courts'],[[s,data['counts'][s],data['manual'][s]] for s in ('train','val','test')])
    page+=f"""<p>Textes locaux uniquement. Deux répliques adjacentes par paire, sans annotation garantie du locuteur. {data['removed']} candidats filtrés par déduplication et exclusion. Les Trois Mousquetaires fournit {data['sources']['13951']} paires d’entraînement. Les œuvres historiques dominent. Les paires réservées du roman de test restent séparées du test de dialogues courts.</p>
    <a href="../edition031/manifeste.json">Provenance des œuvres</a> · <a href="../runs/v035/pairs.json">Paires et lignes</a> · <a href="../ajouts035.txt">Complément original</a>
    <h2>Tokenizer et architecture</h2><p>4 blocs pré-normalisés, dimension 240, 5 têtes de 48, attention causale, FFN GELU de 960, positions apprises, projection indépendante. Le vocabulaire de caractères et l’échappement historique sont conservés. Une extension à 5 blocs de 288 et 6 têtes donnerait {prof['future']} paramètres.</p>"""
    times=get('token_time')
    page+=table(['Codec','Vocabulaire','Tokens pour 10 000 caractères','Encodage ms','Paramètres','Calcul ms'],[[k,r['vocab'],r['tokens'],round(1000*r['seconds'],2),r['params'],round(times[k]['seconds']*1000,1)] for k,r in data['tokens'].items()])
    page+='<p>Calcul = médiane de cinq passages avant et arrière sur les mêmes quatre extraits de 256 caractères, quatre fils, dimensions de D, poids aléatoires et aucune mise à jour. V0.3 avait obtenu 3,6429 BPC avec A contre 4,0482 en BPE sur un autre test, avec pré-entraînement inégal.</p>'
    page+='<p>BPE et Unigram appris uniquement sur les débuts des textes d’entraînement avec repli caractère. Aller-retour exact sur l’extrait de validation. Ces essais de compression ne mesurent pas la qualité ni le débit d’un autre modèle entraîné. Le choix du caractère permet de comparer D aux deux C en isolant davantage l’effet de la nouvelle trajectoire.</p>'
    page+=table(['Profil synthétique','Contexte','Avant ms','Avant + arrière ms','Tokens/s'],[[r['batch'],r['length'],round(r['forward']*1000),round(r['seconds']*1000),round(r['tps'])] for r in prof['shapes']])
    page+=f"""<p>Profil à {prof['threads']} fils sans mise à jour des poids. Sur la trajectoire, {sum(x['targets'] for x in rows)} cibles actives, minimum de RAM disponible observé {min(r['free_mb'] for r in rows)} Mo, médiane {median(r['seconds'] for r in rows)*1000:.0f} ms par mise à jour hors contrôles. Temps de boucle cumulé incluant les validations et la plupart des sauvegardes, hors démarrages, profilage, tests et dernière écriture de chaque processus.</p>
    <h2>Lecture et suite</h2>"""
    page+=html.escape((ROOT/'rapports/lecture035.txt').read_text(encoding='utf8')).replace('\n','<br>')
    page+='<p><a href="../runs/v035/history.json">Journal détaillé</a> · <a href="../README.md">Guide Windows</a></p></html>'
    (ROOT/'rapports/V035.html').write_text(page,encoding='utf8')
    print(measures)

if __name__=='__main__':
    generate()
