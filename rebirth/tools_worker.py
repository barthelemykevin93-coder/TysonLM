import os,sys,json,contextlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'tysonlm_hybrid'))
sys.path.insert(1,str(root))
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
def main():
    req=json.load(sys.stdin); cmd=req['cmd']; q=req['query']
    if cmd=='academy':
        from academy_litterature import answer
        return answer(q) or 'Aucune lecon correspondante.'
    if cmd in ('syntax','correct','linguistic'):
        from linguistic_engine import route
        return route('/'+cmd+' '+q)
    if cmd=='semantic':
        from semantic_engine import search
        return search(q,3,'base')
    if cmd=='genesis':
        from genesis_router import evidence
        return '\n\n'.join(str(a)+': '+str(b) for a,b in evidence(q)) or 'Aucune preuve trouvee.'
    if cmd=='documents':
        from knowledge_engine import search
        return '\n\n'.join(str(r[1])+' | '+str(r[2])+'\n'+str(r[3])[:1000] for r in search(q,3)) or 'Aucun document trouve.'
    raise ValueError('Commande inconnue')
try:
    with contextlib.redirect_stdout(sys.stderr): result=main()
    print(json.dumps({'answer':result},ensure_ascii=False))
except Exception as e:
    print(json.dumps({'error':str(e)},ensure_ascii=False));sys.exit(1)
