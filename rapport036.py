"""Tableau local, aucun fichier distant, aucun recalcul de poids."""
from collections import Counter
import html,json
from statistics import median,mean
from pathlib import Path
from rapport035 import table

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'runs/v036'
esc=html.escape
def read(k):
    return json.loads((BASE/(k+'.json')).read_bytes())

def curve(data,end):
    values=[v for samples in data.values() for _,v in samples]
    low=min(values)-.01
    high=max(values)+.01
    xx=lambda s:56+644*s/end
    yy=lambda v:226-205*(v-low)/(high-low)
    out='<svg role="img" viewBox="0 0 730 262">'
    for n in range(5):
        val=low+(high-low)*n/4
        x=xx(end*n/4)
        out+=f'<path stroke="#353942" d="M56 {yy(val)}h644"/><text x="0" y="{yy(val)+5}">{val:.3f}</text><text x="{x}" text-anchor="middle" y="252">{int(end*n/4)}</text>'
    legend=''
    for (name,series),color in zip(data.items(),['#ffb451','#57ddbb','#9ea7ff','#f48799']):
        pts=' '.join(f'{xx(i):.1f},{yy(v):.1f}' for i,v in series)
        out+=f'<polyline stroke="{color}" stroke-width="2.5" points="{pts}" fill="none"/>'
        legend+=f'<span style="color:{color}">● {name}　</span>'
    return out+'</svg>'+legend

def gallery(label,source,versions):
    rows=[]
    options=[]
    for i,(a,b,c) in enumerate(zip(*[m[source] for m in versions],strict=True)):
        query=a.get('question',a['prompt'])
        settings=a['options']
        assert settings['seed']==b['options']['seed']
        desc=f"{settings['seed']} · T {settings['temperature']} · {query}"
        options.append(f'<option value="{i}">{esc(desc)}</option>')
        block=f'<p>Température {settings["temperature"]} · top-k {settings["k"]} · top-p {settings["p"]} · plafond {settings["length"]} · graine {settings["seed"]}</p><div class="grid">'
        for name,obj in zip(['D 0.3.5','D 0.3.6 · Équilibre','D 0.3.6 · Littérature'],(a,b,c)):
            block+=f"""<article><b>{name}</b><pre>{esc(obj['text'])}</pre><small>{obj['stop']} · {obj['seconds']:.3f} s</small>
            <details><summary>Contexte exact</summary><pre>{esc(obj['prompt'])}</pre></details></article>"""
        block+='</div>'
        if 'reference' in a:
            block+='<small>Référence du corpus réservé · '+esc(a['reference'])+'</small>'
        rows.append('<div class="sample">'+block+'</div>')
    return f'<section class="gallery"><h3>{label}</h3><select aria-label="{label}">'+''.join(options)+'</select>'+''.join(rows)+'</section>'

def association(rows):
    return [f"{sum(r[k]>0 for r in rows)}/{len(rows)} · {mean(r[k] for r in rows):+.3f}" for k in ('delta_similar','delta_far','delta_answer')]

def main():
    h=read('history')
    data=read('corpus')
    rows=h['rows']
    checks=h['checks']
    total=rows[-1]['step']
    n=sum(r['tokens'] for r in rows)
    nt=sum(r['targets'] for r in rows)
    models=[read('D'),read('D36'),read('D36L')]
    labels=['D 0.3.5','D 0.3.6 · Équilibre','D 0.3.6 · Littérature']
    assert read('selection')['D36']['step']==h['best']['global_score']['step']
    page="""<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>TysonLM · Expérience 036</title><style>
*{box-sizing:border-box}body{max-width:1180px;margin:auto;padding:28px 4vw 80px;background:#101113;color:#faf8f3;font:16px/1.6 'Segoe UI',sans-serif}
nav{display:flex;gap:22px;flex-wrap:wrap;border-bottom:1px solid #444;padding:14px 0}
nav a{text-decoration:none}b,summary,a{color:#ffb451}h1{font-size:clamp(34px,5vw,62px);letter-spacing:-.05em;line-height:1.04}
h2{font-size:27px;margin:40px 0 8px}h3{margin:0 0 12px}p,small,td{color:#c9cbd2}section,article{background:#1b1d21;border:1px solid #35363c;padding:18px;border-radius:16px;margin:10px 0;min-width:0}
article{background:#141519}strong{font-size:27px;display:block}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(224px,100%),1fr));gap:12px}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:10px;border-bottom:1px solid #444}th:first-child,td:first-child{text-align:left}tr:last-child td{color:#ffd096}
svg{width:100%;display:block}text{fill:#ccc;font-size:14px}summary,select{cursor:pointer}select{font:inherit;background:#26282d;color:#fff;max-width:100%;width:100%;padding:10px;border-radius:8px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:16px/1.6 Consolas,monospace}
</style><nav><b>▼ TYSONLM　/　0.3.6</b><a href="#eval">Évaluation</a><a href="#langue">Dialogue</a><a href="#raw">Sorties</a><a href="#cpu">Ressources</a></nav>
<h1>Que change la question ?</h1><p>Transformer D · 2 969 423 paramètres · 512 caractères encodés · AdamW repris à l’étape 3 000</p>"""
    page+='<div class="grid">'+''.join(f'<section><small>{k}</small><strong>{v}</strong></section>' for k,v in [
        ('Mises à jour supplémentaires',len(rows)),('Entrées hors remplissage',f'{n:,}'.replace(',',' ')),('Temps de boucle',f"{h['wall']/60:.2f} min"),('Pic processus',f"{max(r['peak'] for r in rows)} Mio")])+'</div>'
    page+=f"""<p>Fin de session · {h['stop'] or 'plafond atteint'}. L’étape globale finale est {rows[-1]['global_step']}. Le checkpoint comparé au parent est celui de l’étape supplémentaire {h['best']['global_score']['step']}.</p>"""
    page+='<section>'+esc((ROOT/'rapports/lecture036.txt').read_text(encoding='utf8')).replace('\n','<br>')+'</section>'
    page+='<h2 id="eval">Mesures sur le test réservé</h2>'
    page+=table(['Modèle','Bel-Ami · BPC ↓','Nats texte','Nats réponse','Répétition chat','Répétition récit','Chat tok/s'],[
        [label,round(m['literature']['bpc'],4),round(m['literature']['nll'],4),round(m['loss']['test'],4),
         f"{m['chat']['repeat']:.1%}",f"{m['story']['repeat']:.1%}",round(m['chat']['tps'],1)] for label,m in zip(labels,models)])
    page+='<p>621 289 positions sur Bel-Ami. La perte de réponse porte sur les dix tours courts historiques avec références imposées. La répétition compte les fenêtres de quatre caractères déjà observées parmi les générations, entre textes inclus, sans chevaucher leurs frontières. Les profils de vitesse dépendent de la charge Windows.</p>'
    page+='<h2 id="langue">La réponse dépend-elle de la question ?</h2>'
    qa=[]
    for section,title in [('contrast','Historique'),('new','Inédit')]:
        for label,m in zip(labels,models):
            qa.append([title+' · '+label,*association(m[section])])
    page+=table(['Protocole','Question proche','Question permutée','Autre réponse'],qa)
    page+='<p>Chaque case donne le nombre de préférences correctes et l’écart moyen en nats. Valeur positive si la bonne association est plus probable. Les deux premières colonnes comparent la même réponse sous deux contextes. La dernière compare deux réponses sous la même question et reste sensible à leur longueur. 12 paires, 2 directions, 2 formulations, donc des observations corrélées.</p>'
    for label,m in zip(labels,models):
        new=m['new']
        both=sum(r['delta_similar']>0 and new[i+2]['delta_similar']>0 for i,r in enumerate(new) if r['variant']==0)
        page+=f'<p><b>{label}</b> · Deux formulations réussies {both}/24. '
        for field,title in [('context','Avec contexte'),('unknown','Information inconnue')]:
            sub=[r for r in new if r[field]]
            page+=f"{title} {sum(r['delta_similar']>0 for r in sub)}/{len(sub)}. "
        page+='</p>'
    page+='<details><summary>Voir les 48 nouveaux cas</summary>'+table(['Question et contexte','Cible','Δ 035','Δ Équilibre','Δ Littérature'],[
        [esc(a['q']),esc(a['answer']),round(a['delta_similar'],3),round(b['delta_similar'],3),round(c['delta_similar'],3)]
        for a,b,c in zip(*(m['new'] for m in models))])+'</details>'
    page+='<h2>Validation et sélection</h2>'
    page+=table(['Critère','Étape ajoutée','Étape globale','Minimum ↓'],[
        [label,h['best'][k]['step'],3000+h['best'][k]['step'],round(h['best'][k]['value'],5)]
        for k,label in [('lit','Littérature'),('conversation','Dialogue'),('global_score','Équilibre')]])
    page+='<section><h3>Validation · plus bas est préférable</h3>'+curve({label:[(r['step'],r[k]) for r in checks] for label,k in [('Équilibre','global_score'),('Dialogue','conversation'),('Littérature','lit')]},total)+'</section>'
    series={}
    for k in ('texte','court','roman','contraste'):
        series[k]=[]
        for i in range(0,len(rows),100):
            block=rows[i:i+100]
            costs=[r['ce'] for r in block if r['kind']==k]
            if costs:
                series[k].append((block[-1]['step'],mean(costs)))
    page+='<section><h3>Entraînement · entropie croisée par type de lot</h3>'+curve(series,total)+'</section>'
    page+='<p>Moyennes par tranche de 100 étapes, sans la pénalité contrastive. Le score de validation global pondère le texte à 55 % et le dialogue à 45 %. Les pertes de validation ne sont pas directement comparables à celles de la v0.3.5 car le protocole de sélection a changé.</p>'
    page+='<details><summary>Points de contrôle</summary>'+table(['Étape','Texte 128','Texte 512','Court','Roman','Conditionnel','Association','Global'],[[r['step']]+[round(r[k],4) for k in ('lit128','lit512','short','novel','conditional','association','global_score')] for r in checks])+'</details>'
    page+='<h2 id="raw">Sorties brutes</h2><p>Le texte libre est conservé sans correction. Une sortie vide suivie de « fin » indique que la première prédiction était la fin de séquence.</p>'
    page+=gallery('Historique · chat et littérature','samples',models)
    page+=gallery('Questions nouvelles · deux profils et trois graines','profiles',models)
    runs=[]
    for label,m in zip(labels,models):
        for temp in [.85,.6]:
            sub=[r for r in m['profiles'] if r['options']['temperature']==temp]
            rates=[sum(r['exact'] for r in sub if r['options']['seed']==s) for s in (42,103,709)]
            paired={(r['group'],r['side'],r['options']['seed']):r['text'] for r in sub}
            same=sum(paired[g,0,s]==paired[g,1,s] for g in range(12) for s in (42,103,709))
            runs.append([label,temp,*rates,sum(r['stop']=='fin' for r in sub),len(set(paired.values())),same,round(mean(map(len,paired.values())),1)])
    page+=table(['Accord avec référence','T','42 /24','103 /24','709 /24','Fins /72','Textes distincts /72','Identiques /36','Caractères moyens'],runs)
    page+='<p>Identiques compte les paires de questions opposées pour lesquelles les deux textes sont strictement identiques à graine et profil fixes. Une variation de texte ne garantit pas la pertinence. Les profils diffèrent aussi par top-k, top-p et longueur.</p>'
    page+='<p>Correspondances exactes après suppression de la ponctuation, des espaces et de la casse. Cette mesure exclut aussi des paraphrases acceptables. Les trois graines décrivent la stabilité de génération, sans modifier les probabilités conditionnelles calculées directement.</p>'
    page+=f"""<h2 id="cpu">Ressources et corpus</h2>
<p>{h['wall']:.1f} s de boucle cumulées, {h['cpu']:.1f} s CPU processus, soit {h['cpu']/h['wall']:.2f} cœurs logiques occupés en moyenne. Médiane {median(r['seconds'] for r in rows)*1000:.0f} ms par mise à jour. Minimum disponible observé {min(r['free_mb'] for r in rows)} Mo. Les mesures de boucle excluent les démarrages, les évaluations finales et la dernière écriture de chaque invocation.</p>
<p>{nt} cibles positives sur {n} entrées hors remplissage ({nt/n:.1%}). Les autres positions apportent le contexte ou servent au classement contrastif. {data['added']} dialogues supplémentaires dont {data['multiturn']} à plusieurs tours. {data['contrasts']['train']} paires conditionnelles d’entraînement. {data['literary_pairs']} paires narratives historiques.</p>"""
    page+=table(['Type de lot','Lots','Entrées','Cibles positives'],[[k,sum(r['kind']==k for r in rows),sum(r['tokens'] for r in rows if r['kind']==k),sum(r['targets'] for r in rows if r['kind']==k)] for k in series])
    page+='''<p><a href="V036.md">Méthode et reprise</a> · <a href="../runs/v036/history.json">Journal</a> · <a href="../runs/v036/D.json">Parent</a> · <a href="../runs/v036/D36.json">Équilibre</a> · <a href="../runs/v036/D36L.json">Littérature</a></p>
<script>for(const g of document.querySelectorAll('.gallery')){const select=g.querySelector('select');select.onchange=()=>g.querySelectorAll('.sample').forEach((el,i)=>el.hidden=i!==select.selectedIndex);select.onchange()}</script></html>'''
    (ROOT/'rapports/V036.html').write_text(page,encoding='utf8')
    print(qa,runs)

if __name__=='__main__':
    main()
