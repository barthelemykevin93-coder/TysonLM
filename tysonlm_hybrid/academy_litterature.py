import re, unicodedata

def norm(s):
    return ' '.join(re.findall(r"[^\W_]+", ''.join(c for c in unicodedata.normalize('NFKD',s.lower()) if not unicodedata.combining(c))))

LESSONS = {
"figure de style": ("Une figure de style est un procédé d’expression qui produit un effet particulier sur le lecteur ou l’auditeur.", "Le vent murmure entre les arbres.", "C’est une personnification : le vent reçoit une capacité humaine."),
"comparaison": ("La comparaison rapproche deux éléments à l’aide d’un outil comparatif, comme ‘comme’ ou ‘tel’.", "Ses yeux brillent comme des étoiles.", "Le mot ‘comme’ rend le rapprochement explicite."),
"metaphore": ("La métaphore rapproche deux éléments sans outil comparatif explicite.", "Ses yeux sont des étoiles.", "Les yeux sont assimilés à des étoiles pour évoquer leur éclat."),
"personnification": ("La personnification attribue des caractéristiques humaines à un animal, un objet ou une idée.", "La ville s’éveille.", "La ville est présentée comme un être vivant capable de se réveiller."),
"hyperbole": ("L’hyperbole amplifie volontairement une réalité pour produire un effet.", "Je t’ai attendu une éternité.", "La durée est exagérée."),
"litote": ("La litote dit moins pour suggérer davantage.", "Ce n’est pas mauvais.", "Selon le contexte, cette formule peut exprimer une forte appréciation."),
"euphemisme": ("L’euphémisme atténue une réalité jugée pénible ou brutale.", "Il nous a quittés.", "Cette expression peut atténuer l’annonce d’un décès."),
"oxymore": ("L’oxymore réunit deux termes contradictoires dans un même groupe de mots.", "Un silence assourdissant.", "Le silence est associé à un bruit intense."),
"antithese": ("L’antithèse oppose deux idées ou expressions dans un même passage.", "Il riait le jour, il pleurait la nuit.", "Les deux attitudes sont mises en opposition."),
"anaphore": ("L’anaphore répète un mot ou groupe de mots au début de segments successifs.", "Je veux comprendre, je veux apprendre, je veux avancer.", "La répétition initiale crée un rythme."),
"gradation": ("La gradation ordonne des termes selon une intensité croissante ou décroissante.", "Il murmure, parle, crie.", "L’intensité de la voix augmente."),
"metonymie": ("La métonymie désigne une réalité par une autre qui lui est liée.", "Elle lit un Balzac.", "Le nom de l’auteur désigne son œuvre."),
"synecdoque": ("La synecdoque est une forme de métonymie fondée notamment sur un rapport entre partie et tout.", "Cent voiles approchaient du port.", "Les voiles désignent les navires."),
"alliteration": ("L’allitération répète un son consonantique.", "Le serpent siffle sous les saules.", "Le son s se répète."),
"assonance": ("L’assonance répète un son vocalique.", "La lune illumine la rue.", "Le son u se répète."),
"ironie": ("L’ironie fait comprendre une intention différente du sens apparent, souvent critique.", "Quel temps magnifique ! dit-il sous une pluie torrentielle.", "Le contexte révèle le décalage."),
"focalisation interne": ("La focalisation interne limite les informations narratives à ce que perçoit ou sait un personnage.", "Paul entendit un bruit derrière lui, sans savoir qui approchait.", "Le lecteur partage son ignorance."),
"focalisation externe": ("La focalisation externe présente les faits observables sans accès direct aux pensées des personnages.", "Paul ouvrit la porte et recula.", "Seuls ses gestes sont décrits."),
"focalisation zero": ("La focalisation zéro permet au narrateur d’en savoir davantage que les personnages.", "Paul ignorait que Marie l’attendait déjà au port.", "Le narrateur révèle une information inconnue de Paul."),
"analepse": ("L’analepse est un retour narratif sur un événement antérieur.", "En voyant la maison, il se souvint de son enfance.", "Le récit revient vers le passé."),
"prolepse": ("La prolepse anticipe un événement ultérieur dans le récit.", "Il ignorait que ce départ serait son dernier.", "Le récit annonce un événement futur."),
"ellipse narrative": ("L’ellipse narrative passe sous silence une durée de l’histoire.", "Dix ans plus tard, elle revint.", "Les dix années intermédiaires ne sont pas racontées."),
"champ lexical": ("Un champ lexical rassemble des mots associés à un même thème.", "Vague, écume, rivage, marée.", "Ces mots évoquent la mer."),
"registre tragique": ("Le registre tragique suscite notamment la terreur ou la pitié face à une situation sans issue.", "Quoi qu’il choisisse, il perdra un être aimé.", "Le personnage est confronté à une impasse."),
}

def legacy_answer(question):
    q=norm(question)
    # Only standalone definitions; do not hijack analysis, creative requests or follow-ups.
    m=re.fullmatch(r"(?:c est quoi|qu est ce qu est|qu est ce que|qu est ce qu|que signifie|definis|definition de|explique moi) (?:un |une |la |le |l |les )?(.+)",q)
    if not m: return None
    term=re.sub(r" (?:et|ey) (?:donne|donnes|donnez)(?: moi)? (?:un|une) exemple$","",m.group(1))
    term={"figures de style":"figure de style"}.get(term,term)
    if term not in LESSONS: return None
    d,e,x=LESSONS[term]
    return f"{d}\n\nExemple : « {e} »\n{x}"


def answer(question):
    q=norm(question)
    if len(q.split())>40: return None
    # Only explicit educational requests; never intercept creative or text-analysis tasks.
    if re.search(r"\b(analyse|identifie|repere|reecris|invente|ecris|redige|corrige|traduis|dans ce texte|dans cette phrase|dans ce poeme)\b",q): return None
    aliases={"figures de style":"figure de style", "metaphores":"metaphore", "comparaisons":"comparaison"}
    for alias,term in aliases.items(): q=re.sub(r"\b"+alias+r"\b",term,q)
    terms=[t for t in LESSONS if re.search(r"\b"+re.escape(t)+r"\b",q)]
    if len(terms)>1 and 'figure de style' in terms: terms.remove('figure de style')
    if not terms: return None
    articles=r"(?:un |une |la |le |l |les |des |de |d )*"
    prefix=r"(?:c est quoi|qu est ce qu une|qu est ce qu un|qu est ce qu est|qu est ce que|qu est ce qu|que signifie|definis|definition de|explique moi|explique|tu peux m expliquer ce qu est|comment fonctionne|donne moi un exemple de|donne un exemple de) "
    suffix=r"(?: (?:et |ey )?(?:donne(?:s|z)?(?: moi)? (?:un|une) exemple(?: et explique(?: le| la)?)?|avec un exemple|explique(?: le| la)?))*"
    if len(terms)==1:
        t=terms[0]
        if not re.fullmatch(prefix+articles+re.escape(t)+suffix,q): return None
        d,e,x=LESSONS[t]; return f"{d}\n\nExemple : « {e} »\n{x}"
    if len(terms)==2:
        a,b=sorted(terms,key=q.index)
        pair=articles+re.escape(a)+r" (?:et|avec|de|ou) "+articles+re.escape(b)
        if not re.fullmatch(r"(?:quelle est la difference entre|difference entre|compare|distingue|quelles sont les differences entre) "+pair+suffix,q): return None
        parts=[]
        for t in (a,b):
            d,e,x=LESSONS[t]; parts.append(f"{t.capitalize()} : {d}\nExemple : « {e} »\n{x}")
        return "\n\n".join(parts)
    return None


# Conservative application layer; unknown examples remain with TITAN.
_definition_answer=answer

def apply_lesson(question):
    m=re.fullmatch(r"\s*(.*?)\s*[:：]\s*[«\"“]?(.*?)[»\"”]?\s*",question,re.S)
    if not m: return None
    intent, phrase=norm(m[1]),m[2].strip()
    if not phrase or len(phrase)>250: return None
    q=norm(phrase)
    if intent in ('transforme cette comparaison en metaphore','transforme en metaphore'):
        # Only copular comparisons: preserve subject and agreement already present.
        t=re.fullmatch(r'(.+?\b(?:est|sont|etait|etaient|semble|semblent))\s+comme\s+((?:un|une|des|le|la|les)\s+[^,.!?;:]+)[.!?]?',phrase,re.I)
        if t and norm(t[1]).split()[-1] in ('est','sont'):
            return f'« {t[1]} {t[2]}. »\nL’outil comparatif « comme » est supprimé. Le rapprochement devient direct.'
        return None
    if intent not in ('identifie la figure de style','quelle est la figure de style','repere la figure de style','analyse cette figure de style','quelle figure de style','analyse cette phrase'): return None
    hits=[]
    # Explicit, restricted patterns; not a universal literary classifier.
    if re.search(r'\b(?:brille|brillent|court|courent|rapide|fort|forte|doux|douce|blanc|blanche|leger|legere|froid|froide) comme (?:un|une|des|le|la|les)\b',q):
        hits.append(('Comparaison','Le mot « comme » introduit un rapprochement explicite.'))
    if re.search(r'\b(?:le vent|la lune|la mer|la nuit|la ville|les arbres|le soleil) (?:murmure|murmurent|chuchote|chuchotent|sourit|sourient|pleure|pleurent|danse|dansent)\b',q):
        hits.append(('Personnification','Un élément non humain reçoit une action associée à un être humain.'))
    if re.search(r'\b(?:je|j) (?:t ai |vous ai )?attendu (?:une eternite|mille ans)\b',q) or re.search(r'\b(?:je meurs de faim|je t ai dit mille fois)\b',q):
        hits.append(('Hyperbole','L’expression amplifie la réalité de façon manifeste dans son emploi figuré.'))
    if re.search(r'\b(?:silence assourdissant|obscure clarte|douce violence|brulante glace)\b',q):
        hits.append(('Oxymore','Deux termes de sens opposés sont rapprochés.'))
    parts=[norm(x) for x in re.split(r'[,;]',phrase) if norm(x)]
    if len(parts)>=3 and len(set(parts))==len(parts):
        starts=[x.split()[:2] for x in parts]
        if len(starts[0])==2 and all(x==starts[0] for x in starts):
            hits.append(('Anaphore','Les segments successifs commencent par « '+ ' '.join(starts[0])+' ».'))
    if not hits: return None
    return '\n'.join(f'{name} (lecture probable) : {why}' for name,why in hits)

def answer(question):
    result=apply_lesson(question)
    return result if result is not None else _definition_answer(question)
