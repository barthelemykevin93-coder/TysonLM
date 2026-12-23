"""Liste blanche Gutenberg sur miroir. Une seule entrée pour l'ensemble des volumes."""
from .traiter import *
from .miroir import get
import csv
# années de l'œuvre ou de l'édition française (séparées), autorités du catalogue et pages de titre
SPEC=[
('17489 17493 17494 17518 17519','Les Misérables','Victor Hugo','fr',None,1862,None,'Roman historique','XIX',1885),
('14285','L’Iliade','Homère','grec ancien','Leconte de Lisle',None,None,'Épopée','Antiquité',1894),
('14286','L’Odyssée','Homère','grec ancien','Leconte de Lisle',None,None,'Épopée','Antiquité',1894),
('13794','Tarass Boulba','Nicolas Gogol','ru','Louis Viardot',1835,None,'Roman historique','XIX',1883),
('14192','Le Portrait de Dorian Gray','Oscar Wilde','en','Albert Savine',1890,1893,'Fantastique','XIX',1927),
('17736','La Vita nuova','Dante Alighieri','it','Maxime Durand-Fardel',None,1898,'Poésie','Moyen Âge',1899),
('35969','Les Mille et Une Nuits — Contes choisis','Traditions arabes, persanes et indiennes','ar','Antoine Galland',None,None,'Conte','Composite',1715),
('44958','Les Quatre Livres de philosophie morale et politique de la Chine','Confucius / Mencius','zh','Guillaume Pauthier',None,1846,'Philosophie','Antiquité',1873),
('45374','Choix de contes et nouvelles traduits du chinois','Auteurs chinois divers','zh','Théodore Pavie',None,1839,'Conte','Composite',1896),
('46828','Le Livre de jade','Poètes chinois divers','zh','Judith Gautier (adaptations)',None,1867,'Poésie','Composite',1917),
('48383','Histoires grotesques et sérieuses','Edgar Allan Poe','en','Charles Baudelaire',None,1865,'Nouvelle','XIX',1867),
('55456','Aventures d’Alice au pays des merveilles','Lewis Carroll','en','Henri Bué',1865,None,'Fantastique','XIX',1929),
('56327','Fables','Jean de La Fontaine','fr',None,1668,None,'Fable','XVII',1695),
('62207','Simples Contes des collines','Rudyard Kipling','en','Albert Savine',1888,None,'Conte','XIX',1936),
('73210','Les Parisiens peints par un Chinois','Tcheng Ki-Tong','fr',None,1891,1891,'Essai','XIX',1907),
('20479 20640','Le Râmâyana','Vālmīki','sa','Hippolyte Fauche',None,1864,'Épopée','Antiquité',1869),
('23954','Fables et légendes du Japon','Claudius Ferrand','tradition japonaise','Claudius Ferrand (adaptation française)',None,None,'Fable','Composite',1930),
('77403','Sacountala','Kālidāsa','sa','Abel Bergaigne et Paul Lehugeur',None,1884,'Théâtre','Antiquité',1933)]
for n,t,ed,g,era in [('13868','Macbeth',1864,'Tragédie','XVII'),('15032','Hamlet',1864,'Tragédie','XVI–XVII'),
   ('15071','La Tempête',1864,'Théâtre','XVII'),('18143','Roméo et Juliette',1864,'Tragédie','XVI'),
   ('18179','Othello',1863,'Tragédie','XVII'),('18312','Le Roi Lear',1862,'Tragédie','XVII')]:
    SPEC.append((n,t,'William Shakespeare','en','François Guizot',None,ed,g,era,1874))

def entries():
    table=read(ROOT/'manifests/miroir.json')
    with (ROOT/'raw/pg_catalog.csv').open(encoding='utf-8-sig') as f:
        info={r['Text#']:r for r in csv.DictReader(f) if r['Language']=='fr' and r['Type']=='Text'}
    for ids,title,author,orig,tr,y,ed,g,era,last in SPEC:
        nums=ids.split()
        keys=[n if table.get(n,{}).get('sha256') else n+'-8' for n in nums]
        files=[k+('.zip' if k.endswith('-8') else '.txt') for k in keys]
        if not all(n in info for n in nums) or any(not table.get(k,{}).get('sha256') for k in keys):continue
        dates=[int(m) for n in nums for m in re.findall(r'-(\d{4})\b',info[n]['Authors'])]
        if last>1940 or not dates or max(dates)>1954:raise ValueError(ids)
        if tr and not any('Translator' in info[n]['Authors'] for n in nums) and ids!='23954':raise ValueError('Traducteur '+ids)
        rec=dict(id='pg-'+nums[0],source='pg',title=title,author=author,authors=author.split(' / '),
            year=y,issued=ed,edition='Gutenberg '+ids,period=era,original=orig,translator=tr,language='fr',
            genres=[g],genre=g,status='admissible',reasons=[],scope='Texte seul, hors images, marque et notes de production.',
            url='https://www.gutenberg.org/ebooks/'+nums[0],urls=[table[k]['url'] for k in keys],
            license='Domaine public France · auteurs et traducteurs anciens, CPI L123-1 et L112-3',
            last_death_text=last,authorities=[info[n]['Authors'] for n in nums],verified=True,
            retrieved=table[keys[0]]['date'],raw=files)
        yield rec,[table[k]['sha256'] for k in keys]

def parts(p):
    if p.suffix=='.zip':
        with zipfile.ZipFile(p) as z:
            if z.getinfo(p.stem+'.txt').file_size>8000000:raise ValueError('taille')
            s=z.read(p.stem+'.txt').decode('cp1252')
    else:s=p.read_text(encoding='utf-8-sig')
    a=re.split(r'(?im)^\*\*\* *(?:START|END) OF .*?\*\*\*',s)
    if len(a)!=3 or re.search('(?i)copyrighted',a[0]):raise ValueError('balises PG')
    t=re.split(r"(?im)^End of (?:the )?Project Gutenberg",a[1].replace('\r',''))[0].strip()
    if t.startswith(('Produced by','Note: Images','Au lecteur')):
        t=re.split(r'\n\s*\n',t,maxsplit=1)[-1]
    t=re.sub(r'(?ims)^\s*\[Illustration[^\]]*\]',r'\n',t)
    if p.stem in ('55456','56327'):
        start='AVENTURES D' if p.stem=='55456' else 'FABLES'
        t=t[t.index(start):]
    if p.stem.split('-')[0] in ('13868','15032','15071','18143','18179','18312'):
        t=re.sub(r'(?is)^.*?ce document est tiré de:', '',t)
    if p.stem=='35969-8':
        t=t[t.index('MILLE ET UNE NUITS'):]
    t=re.split(r"(?im)^[ \t]*(?:Liste des modifications:|IMPRIMERIE NELSON,|NOUVELLE BIBLIOTHÈQUE CLASSIQUE)",t)[0]
    if p.stem in ('73210','56327'):
        t=re.split(r'(?m)^[ \t]*TABLE DES (?:MATIÈRES|FABLES)',t)[0]
    def lines():
        verse=p.stem in ('56327','46828')
        for s in re.split(r'\n\s*\n',t):
            if not s.strip() or re.fullmatch(r'[\s*=_-]+',s):continue
            u='\n'.join(l.strip() for l in s.splitlines()) if verse else space(s)
            if re.search('(?i)gutenberg|distributed proofreading|www.ebooksgratuits|^produced by|^LONDRES[.]--IMPRIMERIE',u):continue
            yield ('head' if len(u)<165 and re.match(r'(?i)^(chapitre|chant|partie|livre|acte|scène|tome)\b',u) else 'p'),u
    return list(lines())

def run():
    with closing(open_db()) as db:
        for r,hashes in entries():
            if db.execute('select 1 from works where id=?',(r['id'],)).fetchone():continue
            paths=[ROOT/'raw'/f for f in r['raw']]
            if not eligibility(r) or [digest(p) for p in paths]!=hashes:raise ValueError(r['title'])
            try:
                item=ingest(db,r,[parts(p) for p in paths],hashes)
                with db:db.execute('DELETE FROM rejected WHERE id=?',(r['id'],))
                print(item['title'],item['words'])
            except (ValueError,UnicodeError) as e:
                print(r['id'],e)
                with db:db.execute('insert or replace into rejected values(?,?)',(r['id'],str(e)))
if __name__=='__main__':run()
