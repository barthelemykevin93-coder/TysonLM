"""Import volontaire ponctuel. Module jamais importé par l'application."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import urllib.request

RAW = Path(__file__).parent / 'sources'
MOT = 'https://raw.githubusercontent.com/verbarium/french-dictionary/main/'
FR = 'https://raw.githubusercontent.com/LibreOffice/dictionaries/c82ad83da55f7c0d4667edea003b8038e473dcd1/fr_FR/'
FILES = {
    'LICENSE-MotValide.txt': (MOT+'LICENSE', 'CC BY-SA 4.0'),
    'README-MotValide.md': (MOT+'README.md', 'CC BY-SA 4.0'),
    'forms.csv.gz': (MOT+'data/forms.csv.gz', 'CC BY-SA 4.0'),
    'lemmas.csv.gz': (MOT+'data/lemmas.csv.gz', 'CC BY-SA 4.0'),
    'README_thes_fr.txt': (FR+'README_thes_fr.txt','LGPL-2.1-or-later'),
    'thes_fr.dat': (FR+'thes_fr.dat','LGPL-2.1-or-later'),
}
LIMIT = 249_000_000  # 1 Mo de réserve pour les vérifications de métadonnées


def acquire():
    RAW.mkdir(exist_ok=True)
    file = RAW / 'sources.json'
    stats = json.loads(file.read_bytes()) if file.exists() else {}
    for name,(url,license_) in FILES.items():
        dest = RAW / name
        if dest.exists():
            with dest.open('rb') as previous:
                if name not in stats or hashlib.file_digest(previous,'sha256').hexdigest()!=stats[name]['sha256']:
                    raise ValueError('Fichier préexistant divergent')
            continue
        allowance = LIMIT - sum(p.stat().st_size for p in RAW.iterdir() if p.is_file())
        if allowance <= 0:
            raise OSError('Budget de téléchargement épuisé')
        with urllib.request.urlopen(url,timeout=60) as res:
            if res.status!=200 or int(res.headers.get('Content-Length',0))>allowance:
                raise ValueError('Taille ou statut imprévu')
            tmp = dest.with_suffix(dest.suffix + '.part')
            with tmp.open('xb') as f:
                while f.tell()<allowance:
                    chunk = res.read(min(131072,allowance-f.tell()))
                    if not chunk:
                        break
                    f.write(chunk)
            n = tmp.stat().st_size
            if not 0<n<allowance or int(res.headers.get('Content-Length',n))!=n:
                raise IOError('Import interrompu')
            with tmp.open('rb') as f:
                digest = hashlib.file_digest(f,'sha256').hexdigest()
            stats[name] = dict(url=url,license=license_,bytes=n,sha256=digest,
                               retrieved=datetime.now(timezone.utc).isoformat())
            file.write_text(json.dumps(stats,indent=2),encoding='utf8')
            tmp.rename(dest)
            print(name,n,digest,flush=True)


if __name__=='__main__':
    acquire()
