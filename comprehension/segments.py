"""Deuxième expérience. Même début que progression, copie d'extraits et rappel littéraire."""
from .entrainer import Data,Ledger,OUT,read_json,write_json,run

def main():
    if (OUT/'selection.json').exists():raise RuntimeError('Test ouvert')
    with Ledger(OUT).exclusive() as ledger:
        d=Data(spans=True)
        s=run(d,'segments',900,ledger,read_json(OUT/'cpu.json')['threads'])
        if not s:return
        report=read_json(OUT/'comparaison.json')
        report['scores']['segments']=max(v['score'] for v in s['checks'] if v['step']<=300)
        results={k:read_json(OUT/k/'journal.json')['best'] for k in report['scores']}
        report.update(winner=max(results,key=results.get),all_scores=results)
        write_json(OUT/'comparaison.json',report)
        print(report,flush=True)
if __name__=='__main__':main()
