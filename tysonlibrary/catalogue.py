"""Inventaire TEI. Les originaux restent dans les archives, sans extraction globale."""
from pathlib import Path
from collections import Counter
import json,re,zipfile,unicodedata,urllib.parse,hashlib
import xml.etree.ElementTree as ET
from .acquerir import ROOT,write,digest
META=ROOT/'metadata/inventaire.json'
SCOPE='Personnel, non commercial. Attribution et partage à l’identique pour les adaptations CC BY-NC-SA.'
def read(p):return json.loads(p.read_bytes())
def space(s):return ' '.join(s.split())
def norm(s):
    t=unicodedata.normalize('NFKD',s.casefold().replace('œ','oe').replace('æ','ae'))
    return space(re.sub('[^a-z0-9]+','',re.sub(r'[\u0300-\u036f]','',t)))
def text(x):
    return space(' '.join(x.itertext())) if x is not None else ''
def year(t):
    m=re.search(r'\b(1[4-9][0-9][0-9])\b',t or '')
    return int(m[1]) if m else None
def period(y):
    return ('XV','XVI','XVII','XVIII','XIX','XX','XXI')[(y-1401)//100] if y and 1400<y<=2100 else '?'
def tag(s):return s.rsplit('}',1)[-1]
def inspect(z,name,k,info):
    with z.open(name) as f:
        start=f.read(16384)
        if b'</teiHeader>' not in start:start+=f.read(262144)
    if b'<!ENTITY' in start or b'</teiHeader>' not in start:raise ValueError('entête')
    xml=start.split(b'</teiHeader>')[0]+b'</teiHeader></TEI>'
    root=ET.fromstring(xml.decode('utf-8-sig'))
    for x in root.iter():x.tag=tag(x.tag)
    stmt=root.find('.//titleStmt')
    title=text(stmt.find('title')).split(': MiMoText')[0].strip()
    aut=stmt.findall('author')
    if not aut:raise ValueError('auteur')
    url='https://github.com/'+info['repo']+'/blob/'+info['commit']+'/'+urllib.parse.quote(name.split('/',1)[1])
    edition=info['repo']
    date=None
    issue=None
    death=None
    flags=[]
    genres=[]
    if k=='anr':
        authors=[a.get('name','') or text(a) for a in aut]
        deaths=[year(a.get('to')) for a in aut]
        death=max(deaths) if all(deaths) else None
        for d in root.findall('.//date'):
            if d.get('type')=='created':date=year(d.get('when') or text(d))
            if d.get('type')=='issued':issue=year(d.get('when') or text(d))
        date=date or year(name.split('/')[-1][:4])
        ed=stmt.find('editor')
        if ed is not None:edition+=' · '+str(ed.get('name') or text(ed))
        genres=[text(t) for t in root.findall('.//term') if text(t)]
        if not death or death>1940 or not date or date>death or date<death-105:flags.append('dates ou droits à contrôler')
    if k=='fre':
        authors=[text(a.find('persName')) or text(a) for a in aut]
        events={e.get('type'):year(e.get('when')) for e in root.findall('.//event')}
        issue=events.get('print')
        date=issue or events.get('premiere')
        if not date:
            d=re.search(rb'<docDate when="(\d{4})',start)
            if d:date=int(d[1])
        if not date or date>1900:flags.append('datation de la pièce')
        genres=[text(s) for s in stmt.findall('title')[1:]]
        if not any('by-nc-sa/4.0' in l.get('target','') for l in root.findall('.//licence')):flags.append('licence locale')
        edition+=' · Paul Fièvre, Théâtre Classique'
    if k=='rom':
        authors=[re.sub(r'\s*\(.*','',text(a)) for a in aut]
        date=year(text(root.find(".//bibl[@type='firstEdition']/date")))
        issue=year(text(root.find(".//bibl[@type='printSource']/date")))
        edition+=' · '+text(root.find(".//bibl[@type='printSource']/publisher"))
        if not date or date>1810:flags.append('date MiMoText')
        if not any('publicdomain' in l.get('target','') for l in root.findall('.//licence')):flags.append('licence locale')
    if not title or not all(authors):flags.append('notice incomplète')
    genre=next(iter(genres),'Théâtre' if k=='fre' else 'Roman')
    if re.search(r'(?i)tradui|traduction|traducteur|adapté de|trad\. ',title+' '+' '.join(genres)+' '+text(stmt.find('respStmt'))):
        flags.append('traduction à documenter')
    if re.search(r"(?i)\b(?:tom(?:e|es)|vol(?:ume)?|livre|partie|série|épisode|t)\.?\s*(?:\d+|[ivxl]+)\b|\b(?:[ivxl]+|[1-9])\s*$|[œo]e?uvres (?:de |compl)|recueil|extraits?|fragments?|anthologie|(?:^|[\s_])(?:Tome|Vol)[-_ ]",title+' '+name.split('/')[-1].replace('_',' ')):
        flags.append('volume ou recueil')
    if re.search(r'(?i)\b(?:fragment|extrait|recueil|œuvres complètes)\b',title):flags.append('fragment')
    uid=k+'-'+hashlib.sha256(name.encode()).hexdigest()[:14]
    return dict(id=uid,title=title,authors=authors,author=' / '.join(authors),death=death,year=date,
        edition=edition,issued=issue,genre=genre,genres=genres,period=period(date),source=k,url=url,raw=[name],
        language='fr',original='fr présumé selon la collection',translator=None,
        license=info['license'],retrieved=info['retrieved'],status='attente' if flags else 'admissible',
        reasons=flags,scope=SCOPE)
def scan():
    records=[]
    for k in ('anr','rom','fre'):
        info=read(ROOT/'manifests'/(k+'.json'))
        path=ROOT/'raw'/(k+'.zip')
        if digest(path)!=info['sha256']:raise ValueError('SHA-256 '+k)
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if not n.endswith('.xml') or (k=='fre' and '/tei/' not in n) or (k=='rom' and '/XML-TEI/files/' not in n):continue
                try:r=inspect(z,n,k,info)
                except (ET.ParseError,ValueError,AttributeError) as e:
                    r=dict(raw=[n],source=k,status='attente',reasons=['XML '+str(e)])
                records.append(r)
    pair=[r for r in records if 'Notre-Dame-de-Paris_(Tome-' in r['raw'][0]]
    if len(pair)==2 and all(r['reasons']==['volume ou recueil'] for r in pair):
        first,second=sorted(pair,key=lambda r:r['raw'])
        first.update(title='Notre-Dame de Paris',status='admissible',reasons=[],raw=first['raw']+second['raw'])
        second['reasons']=['rattaché à '+first['id']]
    print(Counter((r['source'],r['status']) for r in records),Counter(x for r in records for x in r['reasons']).most_common(10))
    write(META,records)
if __name__=='__main__':scan()
