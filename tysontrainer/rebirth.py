
"""TysonTrainer REBIRTH: diagnostic et evaluation, sans modifier les poids."""
from pathlib import Path
import argparse, ast, json, sqlite3, subprocess, sys, time, datetime, traceback, re, unicodedata
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'tysontrainer'/'rebirth_reports'
HY=ROOT/'tysonlm_hybrid'
MODEL=HY/'models/qwen2.5-3b-instruct-q4_k_m.gguf'
TESTS=[
 ('culture','En deux phrases, distingue romantisme et realisme.',None),
 ('oeuvre','Dans quel roman de Victor Hugo apparait Claude Frollo ?', 'notre-dame'),
 ('oeuvre','Dans Les Miserables, quel est le nom du personnage qui adopte Cosette ?', 'valjean'),
 ('langue','Distingue nostalgie et melancolie en trois phrases.',None),
 ('creation','Invente une scene originale de retrouvailles apres dix ans, en 120 mots maximum. Aucun personnage connu.',None),
 ('edition','Reecris avec une image poetique : Il etait triste et regardait la pluie tomber sur la ville.',None)]
def norm(s):
 return ''.join(c for c in unicodedata.normalize('NFKD',s.lower()) if not unicodedata.combining(c))
def factual_check(q, answer, expected):
 if not expected: return None
 a=norm(answer)
 if 'frollo' in norm(q):
  return bool(re.search(r'notre[ -]dame\s+de\s+paris',a)) and not any(x in a for x in ('miserables','javert','jean valjean'))
 return expected in a

def diagnostic():
 rows=[]
 def check(name,fn):
  try: rows.append(dict(test=name,ok=True,detail=fn()))
  except Exception as e: rows.append(dict(test=name,ok=False,detail=repr(e)))
 for folder in ['tysontrainer','comprehension','reveil','tysonlibrary','tysonlm_hybrid']:
  for p in sorted((ROOT/folder).glob('*.py')):
   check(str(p.relative_to(ROOT)),lambda p=p: (ast.parse(p.read_text(encoding='utf-8-sig')), 'Syntaxe OK')[1])
 for rel,table in [('tysonlibrary/indexes/bibliotheque.db','library'),('runs/v037/tysonlex.sqlite3','entries'),('runs/v037/mythes.sqlite3','syn'),('tysonlm_hybrid/memory.db','memories')]:
  def dbcheck(rel=rel,table=table):
   p=ROOT/rel
   with sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True) as db:
    return db.execute('SELECT COUNT(*) FROM '+table).fetchone()[0]
  check(rel,dbcheck)
 for rel in ['tysontrainer/config.json','tysontrainer/academy.json','tysonlibrary/reports/tysonbench.json','tysonlibrary/datasets/essai/meilleur.pt','tysontrainer/sessions/dernier.pt']:
  def exists(rel=rel):
   p=ROOT/rel
   if not p.is_file(): raise FileNotFoundError(rel)
   if p.suffix=='.json': json.loads(p.read_text(encoding='utf-8-sig'))
   return p.stat().st_size
  check(rel,exists)
 check('GGUF',lambda: MODEL.stat().st_size)
 check('RAM',lambda: __import__('psutil').virtual_memory().available//2**20)
 return rows

def benchmark():
 import psutil
 if psutil.virtual_memory().available < 2500*2**20: raise RuntimeError('Fermer TITAN et les applications lourdes; minimum prudent 2500 Mio libres.')
 from llama_cpp import Llama
 llm=Llama(model_path=str(MODEL),n_ctx=2048,n_threads=4,n_threads_batch=4,n_batch=128,n_gpu_layers=0,use_mmap=True,chat_format='chatml',verbose=False)
 rows=[]
 try:
  for kind,q,expected in TESTS:
   llm.reset(); start=time.perf_counter(); first=None; chunks=[]
   stream=llm.create_chat_completion(messages=[{'role':'system','content':'Tu es TysonLM, assistant litteraire francais. Reponds avec precision et concision.'},{'role':'user','content':q}],max_tokens=256,temperature=0.2,stream=True)
   finish=None
   try:
    for event in stream:
     choice=event['choices'][0]; s=choice.get('delta',{}).get('content','') or ''
     if s and first is None: first=time.perf_counter()
     chunks.append(s); finish=choice.get('finish_reason') or finish
   finally: stream.close()
   end=time.perf_counter(); answer=''.join(chunks); n=len(llm.tokenize(answer.encode(),add_bos=False))
   row=dict(kind=kind,question=q,answer=answer,keyword_check=factual_check(q,answer,expected),seconds=round(end-start,2),first_token_seconds=round(first-start,2) if first else None,tokens=n,finish=finish)
   rows.append(row); print(json.dumps(row,ensure_ascii=False),flush=True)
   save('benchmark_partial',rows)
 finally: llm.close()
 return rows

def save(kind,data):
 OUT.mkdir(exist_ok=True)
 p=OUT/(datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'_'+kind+'.json')
 p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8'); return p

def main():
 parser=argparse.ArgumentParser(); parser.add_argument('action',choices=['diagnostic','benchmark','legacy-tests'],nargs='?',default='diagnostic'); a=parser.parse_args()
 try:
  if a.action=='diagnostic': data=diagnostic()
  elif a.action=='benchmark': data=benchmark()
  else:
   old=ROOT.parent/'.venv/Scripts/python.exe'
   if not old.exists(): raise FileNotFoundError(old)
   r=subprocess.run([str(old),'-X','utf8','-B','-m','unittest','test_trainer'],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=300)
   data=dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
  p=save(a.action,data); print(json.dumps(data,ensure_ascii=False,indent=2)); print('RAPPORT :',p)
 except Exception:
  p=save('error',traceback.format_exc()); print(traceback.format_exc()); print('RAPPORT :',p); return 1
 return 0
if __name__=='__main__': sys.exit(main())
