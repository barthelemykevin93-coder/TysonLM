"""Rejouer les tests v035 et conserver une sortie séparée."""
import json
from pathlib import Path
import evaluation035 as old

OUT=Path(__file__).resolve().parent/'runs/v036'

def write(name,obj):
    OUT.mkdir(exist_ok=True,parents=True)
    file=OUT/name
    temp=file.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
    temp.replace(file)

if __name__=='__main__':
    old.write=lambda name,data:write('baseline.json',data)
    old.run('D')
    prev=old.get('D.json')
    now=json.loads((OUT/'baseline.json').read_bytes())
    print('Identité sorties',all(a['text']==b['text'] for a,b in zip(now['samples'],prev['samples'],strict=True)))
