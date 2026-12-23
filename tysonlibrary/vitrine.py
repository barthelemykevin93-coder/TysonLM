"""Petit catalogue HTML portable et autonome. Aucune dépendance web."""
import json
from html import escape
from .acquerir import ROOT
from .catalogue import read
from .rapport import output

HTML="""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'">
<title>Alexandria · Bibliothèque TysonLM</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:32px 5%;max-width:1380px;background:#161616;color:#eee9df;font:16px/1.5 system-ui}
main{padding-bottom:32px}header{color:#ffa35c;letter-spacing:.18em;font-weight:650;font-size:.78rem}
h1,h2{font-family:Georgia,serif;font-weight:400;line-height:1.04}h1{font-size:clamp(46px,7vw,74px);margin:14px 0}h2{font-size:32px}
a{color:#ffb16d;text-underline-offset:3px}aside,nav,form,footer,.line{display:flex;gap:12px;flex-wrap:wrap;align-items:center}
aside{margin:26px 0;gap:30px}b{display:block;color:white;font-size:1.5em;font-variant-numeric:tabular-nums}
input,select,button{padding:10px 14px;border:1px solid #58504a;background:#262423;color:white;border-radius:8px;font:inherit;max-width:100%}
input{flex:1;min-width:190px}button{cursor:pointer}button:disabled{opacity:.35}button:hover:enabled{border-color:coral}
section,details{margin-top:24px;padding-top:16px;border-top:1px solid #51493f}summary{cursor:pointer;color:#ffc892}
small,p,aside,footer{color:#c6c1b9}small{display:block}article{display:grid;grid-template-columns:2fr 1.4fr 1fr 1fr;gap:12px;border-top:1px solid #373533;padding:14px 0;overflow-wrap:anywhere}
article strong{font:20px/1.2 Georgia}footer{justify-content:space-between;margin-top:12px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#222;padding:16px;border-radius:10px}
@media(max-width:720px){article{grid-template-columns:1fr 1fr}aside{gap:16px}body{font-size:14px}}
</style></head><body>
<header>TYSONLM　/　BIBLIOTHÈQUE LITTÉRAIRE</header><main>
<h1>Alexandria</h1>
<p>Textes en français · Consultation locale · Les liens des sources ouvrent des pages externes.</p>
<aside>__STATS__</aside>
<nav><a href="../manifests/licences.csv">Sources et droits</a> <a href="bilan.json">Statistiques</a> <a href="../README.md">Mode d’emploi</a></nav>
__EXP__
<section><h2>Parcourir les œuvres</h2>
<form id="filters"><input aria-label="Titre ou auteur" placeholder="Rechercher un titre ou un auteur" id="query" type="search">
<select id="epoch" aria-label="Époque"><option value="">Toutes les époques</option></select>
<select id="genre" aria-label="Genre"><option value="">Tous les genres</option></select>
<select id="split" aria-label="Ensemble"><option value="">Tous les ensembles</option></select>
<button type="reset">Effacer</button></form>
<p id="n" aria-live="polite"></p><div id="list"></div>
<footer><button id="back">← Page précédente</button><span id="page"></span><button id="next">Page suivante →</button></footer></section></main>
<script>
const shelf=__SHELF__, el=id=>document.getElementById(id);
const fold=s=>s.toLowerCase().normalize('NFD').replace(/[\\u0300-\\u036f]/g,'').replace(/œ/g,'oe').replace(/[^a-z0-9]/g,'');
let index=0, size=20;
for(const [i,id] of [[2,'epoch'],[3,'genre'],[4,'split']]){
 for(const v of [...new Set(shelf.map(r=>r[i]))].sort())el(id).add(new Option(v,v))
}
function node(tag,text){const obj=document.createElement(tag);obj.textContent=text;return obj}
function render(){
 const q=fold(el('query').value), a=el('epoch').value, b=el('genre').value,c=el('split').value;
 const found=shelf.filter(r=>(!a||a==r[2])&&(!b||b==r[3])&&(!c||c==r[4])&&fold(r[0]+r[1]).includes(q));
 el('list').replaceChildren();el('n').textContent=found.length+' résultat(s)';
 for(const [title,author,era,g,part,uid,url,words] of found.slice(index,index+size)){
 const art=document.createElement('article'),col1=node('div',''),col2=node('div',author),col3=node('div',g),col4=node('div',part);
 const link=node('a','Source ↗');link.href=url;link.rel='noreferrer';link.target='_blank';
 col1.append(node('strong',title),node('small',uid));col2.append(node('small',era));col3.append(node('small',words.toLocaleString('fr')+' mots'));
 col4.append(node('small',''));col4.lastChild.append(link);art.append(col1,col2,col3,col4);el('list').append(art)}
 el('back').disabled=index==0;el('next').disabled=index+size>=found.length;
 el('page').textContent=found.length?'Page '+(index/size+1)+' / '+Math.ceil(found.length/size):'';
}
function reset(){index=0;render()}
el('filters').oninput=reset;el('filters').onsubmit=e=>e.preventDefault();el('filters').onreset=()=>setTimeout(reset);
function move(d){index+=d;render();el('filters').scrollIntoView()}
el('back').onclick=()=>move(-size);el('next').onclick=()=>move(size);render()
</script></body></html>"""


def render():
    folder=ROOT/'reports'
    stats=read(folder/'bilan.json')
    values=[(stats['works'],'œuvres'),(stats['named_author_keys'],'signatures nommées'),
            (stats['volume_totals']['words'],'mots'),(stats['volume_totals']['tokens'],'tokens préparés')]
    head=''.join(f'<div><b>{v:,}</b>{label}</div>'.replace(',',' ') for v,label in values)
    shelf=[]
    with (ROOT/'manifests/catalogue.jsonl').open(encoding='utf8') as f:
        for line in f:
            r=json.loads(line)
            shelf.append([r[k] for k in ['title','author','period','genre','split','id','url','words']])
    if len(shelf)!=stats['works']:raise ValueError('Catalogue incomplet')
    shelf.sort(key=lambda r:r[0].casefold())
    data=json.dumps(shelf,ensure_ascii=False).replace('<','\\u003c')
    exp=''
    if (folder/'tysonbench.json').exists():
        b=read(folder/'tysonbench.json')
        exp=f"""<details><summary>TysonBench Literature · Essai de {b['last_step']} étapes</summary>
        <aside><div><b>{b['avant']['test']['bpc']:.4f}</b>BPC avant</div><div><b>{b['apres']['test']['bpc']:.4f}</b>BPC après</div>
        <div><b>{100*b['coverage']:.3f} %</b>du lot littéraire d’entraînement vu</div></aside>
        <p>Étape retenue sur la validation {b['best_step']}. Le test porte sur {b['test_tokens']} cibles de {b['works']} œuvres.
        Un BPC inférieur indique que la prochaine lettre est mieux prédite. La qualité narrative reste à juger séparément.</p>
        <a href="tysonbench.json">Mesures et tirages</a> · <a href="apprentissage.json">Journal d’apprentissage</a>"""
        for a,z in zip(b['avant']['raw'],b['apres']['raw']):
            exp+=f"<h3>{escape(a['prompt'])}</h3><small>Graine {a['seed']} · Avant puis après</small>"
            for sample in (a,z):
                exp+='<pre>'+escape(sample['raw'])+'</pre>'
        exp+='</details>'
    with output(folder/'Alexandria.html') as f:
        f.write(HTML.replace('__STATS__',head).replace('__EXP__',exp).replace('__SHELF__',data))


if __name__=='__main__':render()
