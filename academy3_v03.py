"""Independent French curriculum experiment. Run from TysonLM project root."""
import argparse, copy, json, math, os, random, signal, shutil, time, uuid
from pathlib import Path
import torch, psutil, msvcrt
from tysonlibrary.entrainer import read, batch, backwards, connect, Samples
from tysonlibrary.traiter import TOK, tokenize, CHARS
from tysonlibrary.acquerir import digest
from tysontrainer.academy import School, CACHE
from tysontrainer.langue import evaluate
from modele035 import TysonD

MIX = {'literature':30,'semantic':25,'orthography':15,'agreement':10,'syntax':10,'verbs':5,'narration':5}

def banks():
    def load(n):
        return json.loads(Path('tysongrammar',n+'_v01.json').read_text(encoding='utf8'))
    ortho=[]
    for s in load('orthographe'):
        if s.startswith(('Corrige : ','Orthographe correcte : ')):
            q,a=s.rsplit(' : ',1); q+=' : '
        elif s.startswith('Comment écrire correctement '):
            q,a=s.split(' ? ',1); q+=' ? '
        else:
            continue
        # Keep diagnostic words out of explicit correction exercises.
        if a.rstrip('.') in {'fenêtre','adresse','pain','patience'}: continue
        ortho.append((q,a))
    syntax=[s.replace('Lorsque Alice','Lorsqu’Alice').replace('Lorsque Emma','Lorsqu’Emma').replace('Lorsque Hugo','Lorsque Hugo').replace('Lorsque Anna','Lorsqu’Anna').replace('Lorsque Arthur','Lorsqu’Arthur').replace('Lorsque Alice','Lorsqu’Alice').replace('Lorsque Hugo','Lorsque Hugo').replace('Lorsque Emma','Lorsqu’Emma') for s in load('syntaxe')]
    # Avoid unnatural isolated transitive verb forms; use them only as conjugation examples.
    raw={'semantic':load('semantique')+load('relations'),'agreement':load('accords'),'syntax':syntax,'verbs':load('conjugaison')+load('irreguliers'),'narration':load('narration')}
    result={k:[('',s) for s in v] for k,v in raw.items()}; result['orthography']=ortho
    encoded={}
    for k,rows in result.items():
        encoded[k]=[]
        for q,a in rows:
            p=tokenize(q); b=tokenize(q+a+'\t'); mask=max(0,len(p)-1)
            if not b.startswith(p) or len(b)>192 or CHARS.index('~') in b or 0 in b[:-1] or mask>=len(b)-1: raise ValueError((k,q,a))
            encoded[k].append((b,mask))
        print(k,len(encoded[k]),flush=True)
    return encoded

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--steps',type=int,default=100); ap.add_argument('--resume',type=Path,default=Path('tysonlm_reference_7250.pt')); args=ap.parse_args()
    if not 1<=args.steps<=1000: ap.error('steps: 1..1000')
    if psutil.virtual_memory().available<1800*2**20: raise MemoryError('Need 1800 MiB free RAM')
    if shutil.disk_usage('.').free<500*2**20: raise OSError('Need 500 MiB free disk')
    lockpath=Path('tysontrainer/sessions/training.lock'); lock=lockpath.open('a+b'); lock.seek(0)
    try:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:
        lock.close(); raise RuntimeError('Another trainer may be running')
    try: run(args)
    finally:
        lock.seek(0); msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1); lock.close()

def run(args):
    torch.set_num_threads(2); ck=read(args.resume)
    if ck['tokenizer']!=TOK or ck['academy']!=digest(CACHE): raise ValueError('Tokenizer or academy mismatch')
    state=copy.deepcopy(ck['state']); model=TysonD(); model.load_state_dict(ck['weights'],strict=True)
    opt=torch.optim.AdamW(model.parameters()); opt.load_state_dict(ck['optimizer'])
    if any(int(v['step'])!=state['step'] for v in opt.state.values()): raise ValueError('Optimizer step mismatch')
    torch.set_rng_state(ck['rng']); pool=banks(); out=Path('academy3_runs')/('french_'+uuid.uuid4().hex[:12]); out.mkdir(parents=True)
    stopped=False
    def stop(*_):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGINT,stop)
    db=connect()
    try:
        data=Samples(db,ck['catalog']); school=School(db,data); before=evaluate(model,data); print('BEFORE',before['bpc'],before['linguistique'],flush=True)
        counts={k:0 for k in MIX}
        def save(metrics):
            snapshot=copy.deepcopy(state); snapshot['metrics']=metrics
            target=out/'experimental.pt'; tmp=out/(uuid.uuid4().hex+'.part')
            torch.save(dict(format='academy3-experimental-v1',weights=model.state_dict(),optimizer=opt.state_dict(),state=snapshot,rng=torch.get_rng_state(),catalog=ck['catalog'],tokenizer=TOK,academy=ck['academy'],metrics=metrics,parent=str(args.resume),coverage_tracked=False,curriculum_counts=counts),tmp)
            for i in range(20):
                try: os.replace(tmp,target); break
                except PermissionError:
                    if i==19: raise
                    time.sleep(.1)
            print('SAVED',target,flush=True)
        for i in range(args.steps):
            if stopped or psutil.virtual_memory().available<1200*2**20 or shutil.disk_usage('.').free<200*2**20: break
            step=state['step']+1; rng=random.Random(60000+step); rows=[]
            for k in rng.choices(list(MIX),weights=list(MIX.values()),k=6):
                if k=='literature':
                    b,mask,_=school.draw(rng.choice([0,0,3]),rng,5,192)
                else: b,mask=rng.choice(pool[k])
                rows.append((b,mask)); counts[k]+=1
            x,y=batch(rows)
            for j,(_,mask) in enumerate(rows): y[j,:mask]=-100
            model.train(); opt.zero_grad(set_to_none=True); opt.param_groups[0]['lr']=3e-5*math.sqrt(240/step)*state['factor']
            loss=torch.nn.functional.cross_entropy(model(x).transpose(1,2),y); backwards(model,loss); opt.step()
            state['step']=step; state['total']+=int((y!=-100).sum())
            print(f'Step {step}: loss={loss.item():.4f}',flush=True)
            if (i+1)%25==0: save(None)
        save(None)
        after=evaluate(model,data); save(after); print('AFTER',after['bpc'],after['linguistique'],flush=True); print('COUNTS',counts,flush=True)
        for row in after['generations']: print(row['prompt'],row['raw'])
    finally: db.close()

if __name__=='__main__': main()
