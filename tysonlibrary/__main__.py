"""Reprendre l'indexation ou ajouter des titres depuis les archives vérifiées."""
import argparse
from contextlib import closing
from .acquerir import ROOT, digest
from .catalogue import read
from .traiter import run, open_db
from .classiques import run as extras
from .rapport import run as audit
from .vitrine import render


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--objectif',type=int,default=1300,help='Taille minimale du catalogue actif')
    parser.add_argument('--verifier',action='store_true',help='Relire toutes les empreintes et vérifier FTS5')
    args=parser.parse_args()
    if args.objectif<1:
        parser.error('Objectif positif requis')
    for folder in ('indexes','reports','datasets','quarantine','metadata'):
        (ROOT/folder).mkdir(exist_ok=True)
    for k in ('anr','rom','fre'):
        raw=ROOT/'raw'/(k+'.zip')
        if not raw.exists():
            parser.error('Archive absente. Relancer python -m tysonlibrary.acquerir '+k)
        if digest(raw)!=read(ROOT/'manifests'/(k+'.json'))['sha256']:
            raise ValueError('Archive altérée '+k)
    extras()
    while True:
        with closing(open_db()) as db:
            n=db.execute('SELECT count(*) FROM library').fetchone()[0]
        if (ROOT/'pause.txt').exists():
            print('Suspendu',n)
            return
        if n<args.objectif:run(args.objectif)
        if n>=args.objectif and not args.verifier:
            report=ROOT/'reports/bilan.json'
            if report.exists() and read(report)['works']==n:
                print(n,'œuvres. Aucun ajout nécessaire.')
                render()
                return
        bilan=audit()
        render()
        if bilan['works']>=args.objectif or bilan['works']<=n or not bilan['reserve']:return


if __name__=='__main__':
    main()
