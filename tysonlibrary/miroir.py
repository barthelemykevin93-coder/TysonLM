from .acquerir import ROOT,write,digest
import urllib.request as web
import json,time,datetime,shutil
BASE='https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/'
def get(key):
    legacy=key.endswith('-8')
    num=key[:-2] if legacy else key
    catalog=key=='catalog'
    url='https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv' if catalog else BASE+'/'.join(num[:-1] or '0')+f'/{num}/{num}'+('-8.zip' if legacy else '-0.txt')
    p=ROOT/'raw'/('pg_catalog.csv' if catalog else key+('.zip' if legacy else '.txt'))
    table=ROOT/'manifests/miroir.json'
    log=json.loads(table.read_bytes()) if table.exists() else {}
    if p.exists() and key in log and log[key].get('sha256')==digest(p):return p
    if not catalog and not num.isdecimal():raise ValueError(key)
    cap=53000000 if catalog else 7000000
    if sum(t['bytes'] for t in log.values())+cap>160000000 or shutil.disk_usage(ROOT).free<10**10:
        raise ValueError('Plafond du miroir')
    t=log.setdefault(key,dict(bytes=0,url=url))
    t['bytes']+=cap
    write(table,log)
    time.sleep(2)
    try:
        with web.urlopen(url,timeout=35) as res:b=res.read(cap)
    except Exception as exc:
        print(key,exc,flush=True)
        if isinstance(exc,web.HTTPError):t['bytes']-=cap-10000
        write(table,log)
        return
    if len(b)==cap:raise ValueError('Fichier trop grand')
    t['bytes']-=cap-len(b)
    if (b'TEXT#' if catalog else b'PK' if legacy else b'GUTENBERG') not in b[:3000].upper():raise ValueError('Réponse invalide')
    p.write_bytes(b)
    t.update(sha256=digest(p),date=datetime.date.today().isoformat())
    write(table,log)
    print(key,len(b),flush=True)
    return p
if __name__=='__main__':
    import sys,msvcrt
    with (ROOT/'manifests/acquisition.lock').open('a+b') as handle:
        msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        if sys.argv[1:]==['--selection']:
            from .classiques import SPEC
            if not get('catalog'):raise OSError('Catalogue indisponible')
            for ids,*fields in SPEC:
                for n in ids.split():
                    registry=json.loads((ROOT/'manifests/miroir.json').read_bytes())
                    preferred=n+'-8' if registry.get(n+'-8',{}).get('sha256') else n
                    if not get(preferred) and (preferred!=n or not get(n+'-8')):
                        raise OSError('Indisponible '+n)
        else:
            for k in sys.argv[1:]:
                if not get(k):raise OSError('Indisponible '+k)
