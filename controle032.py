"""Contrôles des mesures, de la réserve de mises à jour et du carnet."""
import json
from pathlib import Path
import re
import html
import hashlib
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent
BASE=ROOT/"runs/v032"


def verify():
    with ZipFile(ROOT/"TysonLM_v0.3.1.zip") as z:
        assert len(z.namelist())==177
        for p in z.namelist():
            if p not in ("README.md","tysonlm.py"):
                assert z.read(p)==(ROOT/p).read_bytes(),p
    outputs=[]
    batches=[]
    for b in ("A+","C"):
        data=json.loads((BASE/b/"metrics.json").read_bytes())
        track=data["track"]
        rows=track["history"]
        assert [x["step"] for x in rows]==list(range(0,track["step"]+1,50))
        assert track["step"]<=(450 if b=="A+" else 500)
        assert len(track["batches"])==track["step"]
        assert min(rows,key=lambda x:x["validation"]["bits_character"])["step"]==track["best_step"]
        assert all(x["global_step"]==data["meta"]["offset"]+x["step"] for x in rows)
        batches.append([(r["chars"],r["tokens"]) for r in track["batches"]])
        checks=json.loads((BASE/b/"verified.json").read_bytes())
        for which,obj in checks.items():
            assert hashlib.sha256((BASE/b/(which+".pt")).read_bytes()).hexdigest()==obj["sha256"]
        for row in rows:
            if row["step"]%100==0 or row["step"]==track["best_step"]:
                assert len(row["generations"])==10
            for sample in row.get("generations",[]):
                assert sample["seed"] in (42,87) and sample["temperature"]==.85
                outputs.append(sample["continuation"])
        test=json.loads((BASE/b/"test.json").read_bytes())
        assert test["before"]["characters"]==test["after"]["characters"]==621289
        print(b,track["step"],track["best_step"],track["tokens"],track["chars"])
    assert batches[0]==batches[1][:len(batches[0])]
    page=(ROOT/"rapports/LECTURE-v032.html").read_text(encoding="utf-8")
    cards=re.findall(r'<article data-model="[^"]+"><b>[^<]+</b><p>(.*?)</p>',page,re.S)
    values=[html.unescape(v) if not v.startswith("<em>") else "" for v in cards]
    assert sorted(values)==sorted(outputs)
    print("Générations vérifiées",len(outputs))


if __name__=="__main__":
    verify()
