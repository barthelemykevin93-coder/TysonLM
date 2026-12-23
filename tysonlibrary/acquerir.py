"""Archives en lecture seule. Ne jamais extraire ou lancer le contenu d'une archive."""
from pathlib import Path
import urllib.request as web
import hashlib,json,sys,datetime,zipfile,shutil,time,os
ROOT=Path(__file__).resolve().parent
SOURCES={'anr':('ANRChapitres/2000romans19e20e','main','CC0-1.0'),
         'fre':('dracor-org/fredracor','main','CC BY-NC-SA 4.0'),
         'rom':('MiMoText/roman18','master','domaine public selon MiMoText'),
         'elt':('COST-ELTeC/ELTeC-fra','master','domaine public selon ELTeC')}
CAP=840_000_000  # 160 Mo réservés au miroir et à son catalogue.
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=1),encoding='utf8')
    import time
    for attempt in range(20):
        try:
            tmp.replace(p)
            break
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.1)
def get(k):
    repo,branch,license=SOURCES[k]
    url=f'https://codeload.github.com/{repo}/zip/refs/heads/{branch}'
    target=ROOT/'raw'/(k+'.zip')
    path=target.with_suffix('.part')
    meta=ROOT/'manifests'/(k+'.json')
    ledger=ROOT/'manifests/download.json'
    if target.exists() and meta.exists():
        if digest(target)!=json.loads(meta.read_bytes())['sha256']:raise ValueError('Archive altérée')
        return
    if not (ROOT/'licenses'/(k+'-README.md')).exists():raise ValueError('Licence à examiner')
    if shutil.disk_usage(ROOT).free<10**10:raise OSError('Disque')
    if not target.exists():
        log=json.loads(ledger.read_bytes()) if ledger.exists() else {'notices_reserve':200000}
        n=path.stat().st_size if path.exists() else 0
        start=time.time()
        req=web.Request(url,headers={'Range':f'bytes={n}-'} if n else {})
        with web.urlopen(req,timeout=160) as r:
            if r.status==206:
                if not r.headers.get('Content-Range','').startswith(f'bytes {n}-'):raise ValueError('Reprise')
            elif r.status==200:n=0
            else:raise ValueError(r.status)
            if int(r.headers.get('Content-Length',0))+sum(log.values())>CAP:raise ValueError('Budget')
            with path.open('ab' if n else 'wb') as f:
                while True:
                    limit=min(4*1024**2,CAP-sum(log.values()))
                    if limit<=0:raise ValueError('Plafond atteint')
                    # Réservation avant lecture, même si coupure.
                    log[k]=log.get(k,0)+limit
                    write(ledger,log)
                    b=r.read(limit)
                    f.write(b)
                    log[k]-=limit-len(b)
                    write(ledger,log)
                    if not b:break
                    if f.tell()//33554432>(f.tell()-len(b))//33554432:print(k,f.tell(),flush=True)
        if not zipfile.is_zipfile(path):raise ValueError('Archive à reprendre')
        path.rename(target)
    with zipfile.ZipFile(target) as z:
        items=z.infolist()
        sizes=sum(i.file_size for i in items)
        if sizes>5*10**9:raise ValueError('Archive démesurée')
        print(k,len(items),sizes,items[len(items)//2].filename,flush=True)
        write(meta,dict(url=url,repo=repo,license=license,sha256=digest(target),bytes=target.stat().st_size,
              retrieved=datetime.datetime.now().astimezone().isoformat(),expanded=sizes,commit=z.comment.decode('ascii','ignore')))
if __name__=='__main__':
    import msvcrt
    with (ROOT/'manifests/acquisition.lock').open('a+b') as handle:
        msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        for key in sys.argv[1:] or ('fre','anr','rom'):
            get(key)
