"""Sessions CPU et reprise du dernier état complet."""
from .langue import evaluate,adapt
from .academy import *
from tysonlibrary.acquerir import write,digest
import datetime,time,os,psutil,shutil,uuid,zlib,signal,msvcrt
OUT=HOME/'sessions'
OUT.mkdir(exist_ok=True)
LIVE=OUT/'etat.json'
STOP=OUT/'stop'
BASE=HOME.parent/'tysonlibrary/datasets/essai/meilleur.pt'
LAST=OUT/'dernier.pt'
def now():return datetime.datetime.now().astimezone().isoformat()
def readj(p):return json.loads(p.read_bytes())
def guard(cfg):
    v=psutil.virtual_memory().available/1e6
    p=psutil.Process().memory_info()
    b=psutil.sensors_battery()
    if v<cfg['reserve_mb'] or p.rss/1e6>cfg['max_process_mb']:raise MemoryError('Marge mémoire')
    if shutil.disk_usage(HOME).free/1e6<cfg['disk_mb']:raise OSError('Disque')
    if b and not b.power_plugged and b.percent<=cfg['battery']:raise RuntimeError('Batterie faible')
    return dict(ram=round(p.rss/2**20),peak=round(p.peak_wset/2**20),free=round(v),battery=b.percent if b else None)

class Exposure:
    def __init__(self,db,blob=None):
        self.maps={}
        self.chapters=set()
        self.meta={}
        self.total=self.used=self.unique=0
        for uid,n,rec in db.execute("select id,tokens,record from library where split='train'"):
            self.total+=n
            self.meta[uid]=[(x,t) for x,t in json.loads(rec)['sections'] if t.lower().startswith(('chapter','chapitre'))]
        if blob:
            import io,zipfile
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                self.maps={k:int.from_bytes(z.read(k),'little') for k in z.namelist()}
            self.unique=sum(i.bit_count() for i in self.maps.values())
    def pack(self):
        import io,zipfile
        b=io.BytesIO()
        with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for k,v in self.maps.items():z.writestr(k,v.to_bytes((v.bit_length()+7)//8,'little'))
        return b.getvalue()
    def add(self,uid,start,n):
        if uid not in self.meta:raise ValueError('Hors entraînement')
        mask=((1<<n)-1)<<start
        old=self.maps.get(uid,0)
        self.unique+=n-(old&mask).bit_count()
        self.maps[uid]=old|mask
        self.used+=n
        import bisect
        i=bisect.bisect_right(self.meta[uid],(start,'\U0010ffff'))-1
        if i>=0:self.chapters.add((uid,i))
    def report(self):
        return dict(available=self.total,unique=self.unique,repeated=self.used-self.unique,
            coverage=100*self.unique/self.total,epochs=self.used/self.total,works=len(self.maps),chapters_est=len(self.chapters))

def run(args,cfg,report):
    with (OUT/'training.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if STOP.exists():STOP.unlink()
        signal.signal(signal.SIGINT,lambda *_:STOP.touch())
        info=dict(id=time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6],start=now(),status='Chargement',pid=os.getpid(),
            steps=0,tokens=0,mode=args.mode,minutes=args.minutes,events=[],mix_tokens=[0]*4,threads=cfg['threads'][args.cpu-1])
        write(LIVE,info)
        try:
            session(args,cfg,info)
        except Exception as e:
            info.update(status='Arrêt protégé',reason=repr(e))
            raise
        finally:
            info.update(end=now(),pid=None)
            write(LIVE,info)
            report(info)

def session(args,cfg,info):
    guard(cfg)
    import torch
    from tysonlibrary.entrainer import resume as original,read,save,batch,backwards,connect,Samples,PLAN
    from tysonlibrary.traiter import TOK
    from modele035 import TysonD
    torch.set_num_threads(info['threads'])
    torch.manual_seed(26012)
    path=LAST if LAST.exists() else BASE
    info.update(parent=str(path),parent_sha=digest(path))
    if path==BASE and info['parent_sha']!=readj(HOME.parent/'tysonlibrary/reports/tysonbench.json')['digest']:
        raise ValueError('Parent altéré')
    ck=read(path)
    db=connect()
    data=Samples(db,ck['catalog'])
    school=School(db,data)
    cache=digest(CACHE)
    if path==BASE:
        model,opt=original(ck)
        exp=Exposure(db)
        for k,u,a,n in ck['state']['spans']:
            if k in ('prose','theatre'):exp.add(u,a+1,n)
        state=dict(step=ck['step'],total=sum(r['tokens'] for r in ck['state']['logs']),level=1,flat=0,factor=1.,records={},mode='',metrics={})
    else:
        if ck['tokenizer']!=TOK or cache!=ck['academy']:raise ValueError('Corpus ou vocabulaire modifié')
        state=ck['state']
        model=TysonD()
        model.load_state_dict(ck['weights'],strict=True)
        opt=torch.optim.AdamW(model.parameters())
        opt.load_state_dict(ck['optimizer'])
        if any(int(v['step'])!=state['step'] for v in opt.state.values()):raise ValueError('Compteur incompatible')
        torch.set_rng_state(ck['rng'])
        exp=Exposure(db,ck['maps'])
        exp.used=ck['used']
        exp.chapters=set(ck['chapters'])
    del ck
    if args.resume and state['mode']:
        info['mode']=state['mode']
        info['minutes']=state.get('remaining') or info['minutes']
    if not args.resume or not state['mode']:
        state.update(mode=info['mode'],mix=cfg['modes'][info['mode']],debt=[0]*4,flat=0)
        if state['mode']=='Curriculum':state['mix']=cfg['levels'][state['level']-1]
    info.update(status='Validation initiale',initial_step=state['step'],**guard(cfg))
    write(LIVE,info)
    if args.action in ('eval','compare'):
        comparisons={}
        for label,p in [('initial',BASE),('litteraire',OUT/'litteraire.pt'),('langue',OUT/'langue.pt'),('equilibre',OUT/'equilibre.pt'),('dernier',path)]:
            if not p.exists() or args.action=='eval' and label!='dernier':continue
            guard(cfg)
            if STOP.exists():
                info.update(status='Interrompu',reason='arrêt demandé')
                return
            item=read(p)
            model.load_state_dict(item['weights'])
            import hashlib
            signature=hashlib.sha256()
            for weight in item['weights'].values():signature.update(weight.numpy().tobytes())
            key=signature.hexdigest()
            if key not in comparisons:comparisons[key]=evaluate(model,data,True)
            info[label]=dict(comparisons[key],signature=key,step=item['state']['step'])
            print(label,info[label]['bpc'],info[label]['lexique'],flush=True)
            del item
        info.update(status='Évalué',reason='Validation étendue')
        return
    if not state['metrics']:state['metrics']=evaluate(model,data)
    info['before']=state['metrics']
    start=time.monotonic()
    duration=info['minutes']*60
    prev=exp.used
    def update():
        elapsed=time.monotonic()-start
        rate=info['tokens']/max(elapsed,.001)
        info.update(seconds=round(elapsed,2),remaining=max(0,duration-elapsed),step=state['step'],total=state['total'],
          level=state['level'],tps=round(rate),per_min=round(rate*60),per_hour=round(rate*3600),
          hours_epoch=exp.total*elapsed/(exp.used-prev)/3600 if exp.used>prev else None,
          after=state['metrics'],**exp.report())
        write(LIVE,info)
    def checkpoint(scored):
        if not all(torch.isfinite(p).all() for p in model.parameters()):raise ArithmeticError('Poids invalides')
        state['remaining']=max(0,duration-(time.monotonic()-start))/60
        marks=[]
        if scored:
            for tag,key in [('litteraire','bpc'),('langue','linguistique'),('equilibre','equilibre')]:
                score=state['metrics'][key]*(-1 if key=='bpc' else 1)
                if score>state['records'].get(tag,[-100])[0]:
                    state['records'][tag]=[score,state['step']]
                    marks.append(tag)
        obj=dict(weights=model.state_dict(),optimizer=opt.state_dict(),state=state,rng=torch.get_rng_state(),
            catalog=data.catalog,academy=cache,tokenizer=TOK,maps=exp.pack(),used=exp.used,chapters=list(exp.chapters),config=cfg)
        save(LAST,obj)
        for tag in marks:
            dest=OUT/(tag+'.pt')
            tmp=dest.with_suffix('.tmp')
            shutil.copyfile(LAST,tmp)
            tmp.replace(dest)
        info.update(saved=now(),records=state['records'],checkpoint=state['step'])
        update()
    if not LAST.exists():checkpoint(True)
    info['status']='En cours'
    stop='durée atteinte'
    while time.monotonic()-start<duration:
        if STOP.exists():stop='arrêt demandé';break
        if args.steps and info['steps']>=args.steps:stop='plafond de démonstration';break
        try:info.update(guard(cfg))
        except (MemoryError,OSError,RuntimeError) as err:stop=str(err);break
        step=state['step']+1
        rng=random.Random(60000+step)
        rows=[]
        spans=[]
        sizes=[0]*4
        debt=state['debt']
        for i in range(6):
            k=max((j for j in range(4) if state['mix'][j]),key=lambda j:debt[j]+state['mix'][j])
            b,mask,span=school.draw(k,rng,state['level'] if state['mode']=='Curriculum' else 5,
                192 if state['mode']=='Narration' or state['mode']=='Curriculum' and state['level']==5 else 128)
            n=len(b)-1-mask
            if n<=0:raise ValueError('Cible vide')
            sizes[k]+=n
            for j in range(4):debt[j]+=n*state['mix'][j]/100
            debt[k]-=n
            rows.append((b,mask))
            if span:spans.append(span)
        x,y=batch(rows)
        for i,(_,mask) in enumerate(rows):y[i,:mask]=-100
        model.train()
        opt.zero_grad(set_to_none=True)
        lr=3e-5*math.sqrt(240/step)*state['factor']
        opt.param_groups[0]['lr']=lr
        loss=torch.nn.functional.cross_entropy(model(x).transpose(1,2),y)
        grad=backwards(model,loss)
        opt.step()
        for span in spans:exp.add(*span)
        state['step']=step
        state['total']+=sum(sizes)
        info.update(steps=info['steps']+1,tokens=info['tokens']+sum(sizes),lr=lr,loss=loss.item(),grad=grad,
            mix_tokens=[a+b for a,b in zip(info['mix_tokens'],sizes)])
        if step%5==0 or info['steps']==1:update()
        if step%cfg['evaluate']==0:
            metrics=evaluate(model,data)
            changes=adapt(state,metrics,cfg)
            info['events'].append(dict(step=step,bpc=metrics['bpc'],decisions=changes))
            checkpoint(True)
            if state['flat']>=cfg['patience']*2:stop='validation stagnante';break
        elif step%cfg['save']==0:checkpoint(False)
    info.update(status='Sauvegarde',reason=stop)
    checkpoint(False)
    if stop in ('arrêt demandé','durée atteinte','plafond de démonstration','validation stagnante'):
        state['metrics']=evaluate(model,data)
        checkpoint(True)
    info.update(status='Terminé')
    info['delta']={k:info['after'][k]-info['before'][k] for k in ('bpc','lexique','choix','formes','repetition','diversite')}
    info['mix_percent']=[round(100*x/max(1,info['tokens']),2) for x in info['mix_tokens']]
    info['peak']=round(psutil.Process().memory_info().peak_wset/2**20,1)
    info['recommendation']='Renforcer le lexique' if state['metrics']['lexique']<info['before']['lexique'] else 'Continuer sur validation'
