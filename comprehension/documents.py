"""Sélection locale D38. Aucun modèle importé, aucune base ouverte en écriture.

Les scores heuristiques départagent les extraits. Ils ne constituent ni probabilités
ni garanties de sens. Les notes retenues sont toujours celles du profil et du fil.
"""
from difflib import SequenceMatcher
import re

from reveil.lexique import key, plain, search
from reveil.memoire import RELATED, tokens


# Groupes d'indices de domaine, sans texte de réponse.
DOMAINS = tuple(set(s.split()) for s in (
    "fruit cuisine legumes salade plat chair manger couper assiette recette pepin peau noyau noyaux avocatier",
    "droit proces barreau tribunal proces juge plaidoyer audience defense plaider avocat juridique justice",
    "souriceau rongeur animal mammifere chat domestique animaux vivant cage",
    "ordinateur informatique clavier ecran cliquer clic peripherique numerique usb logiciel curseur deplacement",
    "riviere eau courant fleuve lac torrent mer ocean port navire bateau marin",
    "argent credit investissement finance banque commerce acheter entreprise bancaire paiement compte",
    "lettre mot texte alphabet voyelle consonne ecriture grammaire langue",
    "courrier enveloppe poste envoyer timbre destinataire adresse",
    "graine fleur plante arbre fruitier jardin botanique branche feuille vegetal",
    "sport ballon dribbler basket joueur arbitre match equipe terrain",
    "transports transport avion gare deplacement voyage train aeroport vol depart",
    "police delit voler derober infraction objet monnaie voleur soustraction plainte",
    "verre miroir reflet visage image regarder salle reflechir",
    "froid eau glacer glace neige gel hiver solide lac gele",
    "dessert sucre vanille chocolat creme parfum deguster glacerie",
    "vetement chemise veste manteau pantalon coudre couture boutonniere",
    "commande interrupteur touche bouton appuyer appareil allumer arreter",
    "multiplication division calcul resultat chiffres nombre mathematiques geometrie algebre",
    "chirurgien chirurgie medecin maladie hopital operer medecine douleur sante"
))
KINDS = (
    ('synonyme', r'\bsynonymes?\s+'),
    ('contraire', r'\b(?:contraires?|antonymes?)\s+'),
    ('infinitif', r'\binfinitif\s+'),
    ('pluriel', r'\bpluriel\s+'),
    ('conjugaison', r'\b(?:conjugue|conjuguer|conjugaison)\s+'),
    ('définition', r"\b(?:définis|définir|définition|définition du mot|c'est quoi|que (?:signifie|veut dire)|"
                   r"ça (?:signifie|veut dire) quoi|explique(?:-moi)? (?:le mot|l'expression)|quel sens a)\s+"
                   r"|\bqu'est-ce (?:que |qu')"),
)
SKIP = set("avec pour dans quand pas que qui leur les ce cet cette des dont definition sens mot verbe adjectif exemple nom signifie".split())
POS = {'adjectif':'adjectif','verbe':'verbe','nom':'nom','adverbe':'adverbe'}


def _request(q):
    text=key(q).strip(' ?!.,;')
    for kind,rx in KINDS:
        match=re.search(rx,text)
        if not match:
            continue
        chunk=text[match.end():].lstrip(' :')
        chunk=re.sub(r"^(?:(?:de |du |des |d'|un |une |le |la |les |l'|mot |verbe |nom |adjectif |adverbe |expression )+)",'',chunk)
        quoted=re.match(r"""[«"]\s*(.{1,60}?)\s*[»"]""",chunk)
        term=quoted[1] if quoted else re.split(
            r"[,;:?]|\s(?:au |dans|en |avec |s'il te plaît|pour |comme |quand |sur |stp\b)", chunk)[0]
        term=term.strip(' «»"!.')
        if 1<=len(term)<=60:
            return kind,term
    m=re.match(r"^([a-zà-ÿœ'-]+)[, ]+ça veut dire quoi$",text)
    return ('définition',m[1]) if m else ('','')


def _senses(d,term,q):
    lookup=plain(term)
    context={w for w in tokens(q)-tokens(term)-SKIP if len(w)>2}
    context-=set("une est quoi dire veut veux quel quelle sens definis donne signifie moi que".split())
    active=[domain for domain in DOMAINS if context & domain]
    explicit=next((v for k,v in POS.items() if k in tokens(q)-tokens(term)),None)
    scores=[]
    for e in d['entries']:
        pos=e['pos']
        if explicit and pos!=explicit:
            continue
        target=plain(e['lemma'])
        bias=3*(target==lookup)+{'nom':1.5,'verbe':1,'adjectif':.5}.get(pos,0)
        if pos=='verbe' and target.endswith(('er','ir','re')):
            bias+=1
        for i,sense in enumerate(e['senses']):
            if not sense or not sense.strip() or any(ch in sense for ch in '[]\n\r\t'):
                continue
            terms=tokens(sense)-{target}-SKIP
            overlap=len(terms&context)
            domain=sum(min(2,len(terms&g)) for g in active)
            score=bias+4*overlap+2*domain-.45*i-min(len(sense),250)/300
            scores.append((score,e['lemma'],i,sense,pos))
    return max(scores,key=lambda s:s[0]) if scores else None


def _brief(text):
    if len(text)<=124:
        return text
    # Une proposition lisible quand la première définition est trop longue.
    for delimiter in (' ; ', ' : ', ', ', ' et ', ' qui '):
        part=text.split(delimiter)[0]
        if 12<=len(part)<=124:
            return part+'…'
    return text[:121].rsplit(' ',1)[0]+'…'


def lexical_context(q):
    """Au plus un extrait, uniquement sur demande linguistique identifiable."""
    kind,term=_request(q)
    if not kind:
        return None
    d=search(term)
    original=term
    label=kind.capitalize()
    value=''
    details={}
    if d['mode']=='absent' and len(term)>=6:
        # Aucune correction silencieuse des noms propres ou des graphies nouvelles.
        near=[guess for guess in d['suggestions']
              if SequenceMatcher(None,plain(guess),plain(term),autojunk=False).ratio()>=.89]
        if len(near)==1:
            term=near[0]
            d=search(term,fuzzy=False)
            details['approximation']=term
    if kind=='définition':
        ranked=_senses(d,term,q)
        if ranked:
            _,label,i,text,pos=ranked
            value=_brief(text)
            details.update(sens=i+1,pos=pos)
    elif kind=='contraire' and d['antonyms']:
        value=d['antonyms'][0]
    elif kind=='synonyme':
        options=[w for syn in d['synonyms'] for w in syn['terms']
                 if w and plain(w)!=plain(term) and not any(c in w for c in '[]\n\r\t')]
        if options:
            value=min(options,key=lambda w:(not w.isalpha(),len(w)>18))
    elif kind=='infinitif':
        value=next((r['lemma'] for r in d['forms'] if r['pos']=='verbe'),'')
    elif kind=='pluriel':
        value=next((r['form'] for r in d['flexions'] if r['number']=='pluriel' and r['pos']=='nom'),'')
    elif kind=='conjugaison' and {'nous','present'}<=tokens(q):
        label='Présent, nous'
        value=next((r['form'] for r in d['flexions'] if r['mood']=='indicatif' and
                    r['tense']=='présent' and r['number']=='pluriel' and r['person']=='1'),'')
    if not value:
        return None
    source='TysonLex' if 'approximation' not in details else f'TysonLex · graphie approchée ({term})'
    return dict(source=source,term=original,text=f'[{label} : {value}]',resource=kind,**details)


ALIASES={k:set(v.split()) for k,v in RELATED.items()}
ALIASES['etudes'].update('matiere specialite discipline domaine filiere apprends etudier cursus'.split())
ALIASES['prenom'].update('prénomme prenomme prenom'.split())
ALIASES['loisir'].update('pratique loisirs activite'.split())
ALIASES['ville'].update('logement maison demenage installer habiter vivre'.split())
ALIASES.update({
    'ami':set('copain ami camarade pote'.split()),'amie':set('copine amie camarade'.split()),
    'couleur':set('couleur teinte coloris couleurs'.split()),'age':set('age ans'.split())
})
IGNORE=set('mon ma mes de du le la les des un une personnel personnelle moi utilisateur principale en et'.split())


def relevant(mem,cid,profile,q):
    """Recherche bornée, même schéma que TysonMemory. Ne modifie jamais les notes."""
    if not cid or not mem.enabled(cid,profile):
        return []
    query=tokens(q)
    if query&{'ton','ta','tes','toi'} and not query&{'mon','ma','mes','moi','je'}:
        return []
    if _request(q)[0] and not query&{'mon','ma','mes','moi'}:
        return []
    if 'passe-temps' in plain(q):
        query.add('loisir')
    ranked=[]
    for note in mem.list(cid,profile):
        keys=tokens(note['label'])-IGNORE
        if not keys:
            continue
        aliases=set().union(*(ALIASES.get(k,set()) for k in keys))
        direct=keys&query
        related=aliases&query
        if not (direct or related):
            continue
        # Un nom de proche n'est pas le prénom de l'utilisateur.
        owners=keys&{'ami','amie','frere','soeur','pere','mere','chat','chien','collegue'}
        if owners and not any((ALIASES.get(o,set())|{o})&query for o in owners):
            continue
        score=5*len(direct)+2*len(related)-.1*len(keys)
        ranked.append((score,note))
    ranked.sort(key=lambda pair:-pair[0])
    count=2 if query&{'et','aussi'} or len(query&set(ALIASES))>=2 else 1
    return [note for _,note in ranked[:count]]
