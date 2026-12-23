"""Curriculum de copie, de rappel et de relations 0.3.8. Aucune dépendance à PyTorch."""
from contextlib import closing
import json
from random import Random
import re

from reveil.lexique import connect, DB
from reveil.memoire import profile_context

NAMES = """Anaïs Côme Doria Eliot Flavio Gabin Hiba Inès Jules Kamil Louise Marwan
Nadège Oriane Pia Quentin Rayan Sabine Timéo Ulrich Valérie Wassim Yuna Zoé
Alma Bruno Célia Dany Élodie Fadi Gloria Hanaïs Ismaël Judy Léo Marius
Norah Ophélie Paco Romane Sofiane Thomas Ugo Vera Yanis Zélie Armel Bilal Chloé Désiré""".split()
CITIES = """Albi Beauvais Colmar Dieppe Épinal Figeac Grenoble Hyères Issoire Lens Mâcon
Nanterre Pau Quimper Roubaix Saumur Troyes Vannes Brest Caen Laval Tours Rennes Blois""".split()
COLORS = "rouge vert jaune bleu mauve orange violet marron noir blanc rose gris".split()
ANIMALS = "chat chien lapin hamster poney canard coq paon poisson perroquet hérisson furet".split()
SPORTS = "vélo tennis chant dessin théâtre ski jardinage karaté basket piano kayak rugby".split()
STUDIES = "biologie histoire chimie géographie musique gestion physique économie géologie droit architecture littérature".split()
DATES = "lundi mardi mercredi jeudi vendredi samedi dimanche".split()
LEX = """passé série plaisir demain avenir malade siège issue profit salaire atelier sportif
inconnu fermeture communiqué bénéfice désert rond excès flash barrage cimetière look globe
rose silence moteur achat lancer canal logement difficulté élément dette majeur tâche""".split()


def item(family, intent, q, a, h=(), docs='', cat='contexte', val=False):
    return dict(q=q, a=a, h=[list(p) for p in h], intent=intent, family=('controle.' if val else 'atelier.') + family,
                split='val' if val else 'train', cat=cat, docs=docs)


def memory(**kwargs):
    return ''.join(f'[{k} : {v}]\n' for k,v in kwargs.items())


def entity_rows(rng):
    for i,who in enumerate(NAMES):
        friend=NAMES[(i+7)%len(NAMES)]
        city=CITIES[(i*5+i//24)%24]
        place=CITIES[(i*5+i//24+7)%24]
        sport=SPORTS[i%12]
        topic=STUDIES[(i*7+i//12)%12]
        tag='REFERENCE_CONTEXTE'
        intro=[
            f"Au fait, moi c'est {who}.", f"On m'appelle {who}.", f"Mon prénom est {who}.",
            f"Je me présente, je m'appelle {who}.", f"Tu peux m'appeler {who}.",f"Salut, c'est {who} !"
        ][i%6]
        yield item('presentation','PRESENTATION',intro,who+'.')
        where=[f"J'habite à {city}.", f"Je vis à {city}.",f"Ma ville, c'est {city}."][i%3]
        facts=[(intro,"Enchanté !"),(where,"Ça te plaît ?"),
               (f"Je fais du {sport}.","Depuis longtemps ?"),
               (f"Ma spécialité : {topic}.","Ça te passionne ?")]
        rng.shuffle(facts)
        for k,(key,a,qs) in enumerate([
            ('moi',who,["Tu te rappelles mon prénom ?","Tu sais comment je m'appelle ?","Mon prénom ?","redis mon nom"]),
            ('ville',city,["Dans quelle ville je vis ?","J'habite où déjà ?","Tu retiens ma ville ?", "Tu sais où je vis ?"]),
            ('loisir',sport,["C'est quoi mon loisir ?","Je pratique quoi déjà ?","Quel est mon passe-temps ?","Quel loisir ai-je cité ?"]),
            ('cours',topic,["Quelle matière est ma spécialité ?","Quelle matière j'étudie ?","Tu connais mon domaine d'études ?","Quelle discipline ai-je citée ?"])
        ]):
            # Retirer un distracteur sur certains fils pour varier la longueur.
            target=(who,city,sport,topic)[k]
            turns=list(facts)
            if (i+k)%3==0:
                turns.remove(next(z for z in turns if target not in z[0]))
            yield item('rappel.'+key,tag,qs[(i//3+k)%4],a+'.',turns)
        # Attribuer deux identités distinctes aux rôles malgré les inversions.
        me=f"Je m'appelle {who}"
        friend=rng.choice('Côme Eliot Flavio Gabin Jules Kamil Marwan Quentin Rayan Timéo Ulrich Wassim Bruno Fadi Ismaël Léo Marius Paco Sofiane Ugo Yanis Armel Bilal Désiré'.split())
        if who==friend: friend='Éric'
        other=f"Mon ami s'appelle {friend}"
        if i%2:
            me,other=other,me
        statement=me+' et '+other[0].lower()+other[1:]+'.'
        for part,q,a in [('moi',"Quel est mon prénom ?",who),('ami',"Comment s'appelle mon ami ?",friend)]:
            if i%3:
                yield item('amis.'+part,tag,q,a+'.',[(statement,"D'accord.")])
            else:
                yield item('amis.'+part,tag,statement+' '+q,a+'.')
        cities=[f"Moi, je vis à {city}.",f"{friend} habite à {place}."]
        if i%2: cities.reverse()
        for q,a in [(f"Où habite {friend} ?",place),("Et moi, où est-ce que je vis ?",city)]:
            yield item('deux.villes',tag,q,a+'.',[(' '.join(cities),"Je vois.")])
        # Une note ciblée et un distracteur, à position variable.
        notes=[('Prénom',who),('Ville',city),('Loisir',sport),('Études',topic)]
        if i%4==0:
            notes=notes[:2]
        elif i%4==1:
            notes=notes[2:]
        rng.shuffle(notes)
        questions={
            'Prénom':["Tu sais mon prénom ?","Comment je m'appelle ?","Retrouve mon nom."],
            'Ville':["Où est ma résidence ?","Dis-moi le nom de ma ville.","Où est-ce que j'habite ?"],
            'Études':["Qu'est-ce que j'étudie ?", "Quelles études je fais ?", "Ma formation porte sur quoi ?"],
            'Loisir':["Quel loisir je pratique ?","Tu connais mon loisir ?", "Quelle est ma passion ?"]}
        for k,a in notes:
            yield item('notes.'+k,tag,questions[k][i%3],a+'.',docs=memory(**dict(notes)))
        # Nécessite le changement de locuteur.
        for q,a in [("Lequel de nous deux s'appelle TysonLM ?", "Moi."),
                    ("Quel est ton prénom à toi ?", "TysonLM."), ("Et le mien ?",who)][i%3:i%3+1]:
            h=[(intro,"Moi, c'est TysonLM.")]
            if q=="Et le mien ?":h.append(("Ton nom ?","TysonLM."))
            yield item('locuteur',tag,q,a+'.' if a==who else a,h)

    short=[("Salut !","Salut !"),("Du neuf ?","Raconte !"),("Ça va.","Tant mieux !"),("Je lis.","Quoi ?"),
           ("Un polar.","Verdict ?"),("Génial !","Top !"),("Une pause ?","Oui."),("Me revoilà.","Coucou !")]
    for i in range(24):
        name=NAMES[i]
        h=short[:(4 if i%3==0 else 8)]
        h.insert(i%len(h),(f"Moi c'est {name}.","Enchanté !"))
        yield item('long.nom','REFERENCE_CONTEXTE','Mon prénom, déjà ?',name+'.',h)


def corrections(rng):
    for field,values,announce,query in [
        ('nom',NAMES,"Je m'appelle {}.","Comment je m'appelle ?"),
        ('ville',CITIES,"Mon domicile est à {}.","Ma ville actuelle ?"),
        ('loisir',SPORTS,"Mon loisir préféré ? Le {}.","Quel est mon loisir préféré ?"),
        ('date',DATES,"Le rendez-vous est prévu pour {}.","Quel jour on se voit ?"),
        ('nombre',[str(n) for n in range(12,104,4)],"Le code du cadenas est {}.","Quel est le bon code ?"),
        ('animal',ANIMALS,"Mon animal est un {}.","Quel est mon animal ?"),
        ('couleur',COLORS,"Ma couleur préférée : {}.","Quelle couleur je préfère ?")
    ]:
        for i,new in enumerate(values):
            old=values[(i+3)%len(values)]
            first=announce.format(old)
            intro=[(first,"Compris.")]
            change=[f"Non, je voulais dire {new}.",f"Je corrige : {new}, pas {old}.",
                    f"Oublie {old}. La bonne réponse est {new}.", f"Petite erreur, remplace {old} par {new}."]
            yield item('correction.'+field,'CORRECTION',query,new+'.',intro+[(change[i%4],"C'est noté.")])
            # Dernière mention invalide, ou négation portant sur la proposition entière.
            keep=[f"Je confirme, surtout pas {new}.",f"On m'a parlé de {new}, mais je garde {old}.",
                  f"Je maintiens ma réponse. Oublie {new}.",f"J'ai dit {old}, et non {new}."]
            yield item('maintien.'+field,'NEGATION',query,old+'.',intro+[(keep[i%4],"Bien reçu.")])
            if field in ('nom','ville','loisir','couleur'):
                label={'nom':'Prénom','ville':'Ville','loisir':'Loisir','couleur':'Couleur'}[field]
                yield item('note.corrigee.'+field,'CORRECTION',query,new+'.',
                           [(announce.format(new)+" Ma fiche est dépassée.","D'accord.")],memory(**{label:old}))
            # Choix entre deux options sans s'appuyer sur la position du mot.
            q=[f"Je choisis {new}, pas {old}. Quel est mon choix ?",
               f"Entre {old} et {new}, je préfère {new}. Je préfère quoi ?",
               f"Pas {old} ! Je garde {new}. Je garde quoi ?",
               f"Entre {new} et {old}, j'écarte {old}. Que reste-t-il ?"][i%4]
            yield item('choix.'+field,'PREFERENCE',q,new+'.')

def relations(rng):
    for i in range(72):
        p,r=rng.sample(NAMES,2)
        x,y=rng.sample(ANIMALS,2)
        a,b=rng.sample(COLORS,2)
        h=[(f"{p} a un {x} {a}. {r} a un {y} {b}.","D'accord.")]
        for key,q,answer in [
            ('qui',f"Qui possède le {x} ?",p),('qui',f"Qui possède le {y} ?",r),
            ('animal',f"Quel animal appartient à {p} ?",x),
            ('couleur',f"De quelle couleur est le {y} ?",b),
            ('couleur',f"De quelle couleur est le {x} ?",a),
            ('attribut',f"Quel animal est {b} ?",y),
            ('verite',f"Le {x} est-il {a} ?","Oui"),('verite',f"Le {x} est-il {b} ?","Non")
        ]:
            yield item('animaux.'+key,'QUESTION_FACTUELLE',q,answer+'.',h,cat='relation')
    for who in NAMES[:24]:
        p,r=rng.sample([w for w in NAMES if w!=who],2)
        x,y=rng.sample("stylo carnet vélo tuba colis canif livre billet bol sac chapeau ballon badge".split(),2)
        h=[(f"{who} donne son {x} à {p}, puis son {y} à {r}.","D'accord.") ]
        for q,a in [(f"Qui a donné le {x} ?",who),(f"Qui a reçu le {y} ?",r),
                    (f"Quel objet reçoit {p} ?",x),("Quel objet est donné en premier ?",x),
                    ("Quel objet est offert en dernier ?",y)]:
            yield item('don','QUESTION_FACTUELLE',q,a+'.',h,cat='relation')
    for noun,adj in zip("robe tasse affiche chemise lampe fenêtre souris couverture chaise veste écharpe feuille".split(),
                        "rouge bleue blanche verte grise jaune noire mauve violette rose brune orange".split()):
        plural=adj+'s' if adj!='orange' else adj
        for space,answer in [(f"La {noun} est ...",adj),(f"Les {noun}s sont ...",plural)]:
            choices=[adj,plural] if adj!=plural else [adj,'oranges']
            rng.shuffle(choices)
            yield item('accord','QUESTION_LEXICALE',
                           f"Complète : {space} ({choices[0]} ou {choices[1]})",answer+'.',cat='relation')


POLY = [
    ("avocat","fruit","Je tranche un avocat pour la salade.","juriste","Son avocat plaide au tribunal."),
    ("souris","animal","La souris se cache sous une armoire.","accessoire","Je branche la souris sur mon ordinateur."),
    ("glace","dessert","Ils dégustent une glace au café.","miroir","Je me regarde dans la glace."),
    ("vol","trajet","Notre vol décolle demain.","délit","Le vol de mon sac a été signalé."),
    ("feuille","papier","Prends une feuille pour écrire.","végétal","Une feuille pousse sur la branche."),
    ("maître","enseignant","Le maître interroge sa classe.","propriétaire","Le chien obéit à son maître."),
    ("carte","menu","Le serveur tend la carte des desserts.","plan","Le sentier est tracé sur la carte."),
    ("banc","siège","Elle se repose sur un banc public.","groupe","Un banc de sardines passe au large."),
    ("cour","espace","Les élèves jouent dans la cour.","tribunal","La cour a rendu son jugement."),
    ("bouton","commande","Appuie sur le bouton rouge.","attache","Il manque un bouton à ma chemise."),
    ("mine","visage","Tu as bonne mine !","gisement","Une mine de cuivre a ouvert."),
    ("pêche","fruit","Cette pêche est bien mûre.","activité","Il pratique la pêche au large."),
    ("lettre","caractère","La lettre A vient avant B.","courrier","Une lettre de ma cousine est arrivée."),
    ("pied","corps","Il a mal au pied droit.","support","Le pied de la lampe est cassé."),
    ("pièce","monnaie","Cette pièce vaut deux euros.","salle","La pièce est éclairée par trois fenêtres."),
    ("tour","construction","La tour mesure vingt mètres.","promenade","Nous faisons un tour au parc."),
    ("piano","instrument","Elle accorde son piano.","nuance","Le chef nous demande de jouer piano."),
    ("opération","calcul","Pose cette opération sur ton cahier.","chirurgie","Le chirurgien termine son opération."),
    ("orange","fruit","Elle presse une orange.","couleur","Il porte un pull orange."),
    ("chaîne","bijou","La chaîne à son cou est en or.","télévision","Change de chaîne avec la télécommande.")
]


def lexical(rng):
    for word,a,ca,b,cb in POLY:
        for cls,clue in [(a,ca),(b,cb)]:
            for left,right in [(a,b),(b,a)]:
                q=f"{clue} Ici, {word} signifie {left} ou {right} ?"
                yield item('poly.'+word,'QUESTION_LEXICALE',q,cls+'.',cat='lexique')
    with closing(connect(DB)) as db:
        senses={}
        for word in LEX:
            entry=db.execute('SELECT senses FROM entries WHERE k=? AND pos=? ORDER BY freq DESC',(word,'nom')).fetchone()
            text=json.loads(entry[0])[0]
            assert 5<=len(text)<=45 and text.endswith('.'),(word,text)
            senses[word]=text
        for i,(word,d) in enumerate(senses.items()):
            docs=memory(**{word:d})
            alt=LEX[(i+7)%len(LEX)]
            add=memory(**{alt:senses[alt]})
            pair=docs+add if i%2 else add+docs
            options=(alt,word) if i%2 else (word,alt)
            for key,query,answer,source in [
                ('seul',f"Que veut dire {word} ?",d,docs),
                ('choix',f"Définis le mot {word}.",d,pair),
                ('inverse',f"Quel mot correspond à cette définition ? {d}",word+'.',pair),
                ('choix.inverse',f"{d} Est-ce {options[0]} ou {options[1]} ?",word+'.','')
            ]:
                yield item('sens.'+key,'QUESTION_LEXICALE',query,answer,docs=source,cat='lexique')
        for k,b in db.execute('SELECT k,other FROM opposite ORDER BY k,other'):
            if not (k.isalpha() and b.isalpha()): continue
            yield item('contraire','QUESTION_LEXICALE',f"Donne un antonyme de {k}.",b+'.',
                       docs=memory(Contraire=b),cat='lexique')
        # Formes du présent vérifiées par correspondance exacte avec la base locale.
        verbs="""aller allons avoir avons être sommes faire faisons tenir tenons dire disons
        prendre prenons voir voyons écrire écrivons lire lisons dormir dormons finir finissons
        sortir sortons marcher marchons donner donnons chanter chantons écouter écoutons
        choisir choisissons boire buvons rendre rendons mettre mettons savoir savons
        gagner gagnons venir venons ouvrir ouvrons acheter achetons
        apprendre apprenons parler parlons grandir grandissons peindre peignons vivre vivons
        plaire plaisons partir partons courir courons pouvoir pouvons vouloir voulons
        attendre attendons servir servons manger mangeons commencer commençons""".split()
        for v,f in dict(zip(verbs[::2],verbs[1::2])).items():
            if db.execute("SELECT 1 FROM forms WHERE l=? AND k=? AND pos='verbe'",(v,f)).fetchone():
                yield item('infinitif','QUESTION_LEXICALE',f"Donne l'infinitif de {f}.",v+'.',
                           docs=memory(Infinitif=v),cat='lexique')
                yield item('present','QUESTION_LEXICALE',f"Conjugue {v} au présent avec nous.",f+'.',
                           docs=f'[Présent, nous : {f}]\n',cat='lexique')
                yield item('verbe','QUESTION_LEXICALE',f"Au présent, on dit : nous ... ({v}).",f+'.',cat='relation')

def fiction():
    facts=[
        ("Tu habites où, Tyson Yasuke ?","Dans le Queens."),
        ("Dans quel quartier de New York vis-tu ?","Dans le Queens."),
        ("Tu travailles dans quoi, Tyson ?","Je suis comptable freelance."),
        ("Tyson, quel métier exerces-tu ?","Je suis comptable freelance."),
        ("Tu as grandi dans quel pays ?","En France."),
        ("Où as-tu passé ton enfance ?","En France."),
        ("Parle-moi de tes origines.","Maliennes et guyanaises."),
        ("Ton épouse, elle s'appelle comment ?","Gwen Stacy."),
        ("Tu es marié avec qui ?","Gwen Stacy."),
        ("Gwen fait quoi dans la vie ?","Elle est scientifique et héroïne."),
        ("Gwen est-elle une héroïne ?","Oui."),
        ("Flame Will a sa propre conscience ?","Oui."),
        ("Flame Will est une partie de Venom ?","Non."),
        ("Venom et Flame Will ont la même personnalité ?","Non."),
        ("Gwenom est une conscience distincte ?","Non."),
        ("Tu es un héros masqué ?","Oui."),
        ("Ton identité de héros, c'est quoi ?","Spider-Man."),
        ("Tu as quel âge, Tyson ?","23 ans."),
        ("Dis-moi ton âge.","23 ans."),
        ("Tu assumes tes erreurs ?","Oui."),
    ]
    for q,a in facts:
        yield item('yasuke','DEMANDE_NARRATION',q,a,
                   docs=profile_context('yasuke',q)+'\n',cat='social')


def validation():
    # Noms, valeurs et constructions distincts de ceux du générateur d'apprentissage.
    for i,(p,r,city,place,topic) in enumerate([
        ('Maëlys','Nival','Dijon','Brive','astronomie'),('Sylvan','Ivar','Orléans','Agen','informatique'),
        ('Théane','Nino','Toulon','Fécamp','médecine'),('Lisandre','Aziz','Nice','Bastia','photographie'),
        ('Prune','Tom','Nancy','Cholet','psychologie'),('Gabriel','Noam','Amiens','Clermont','sociologie')
    ]):
        tag='REFERENCE_CONTEXTE'
        h=[(f"Appelle-moi {p}.","Salut !"),(f"Mon copain se nomme {r}.","Et ensuite ?")]
        if i%2:h.reverse()
        for q,a in [("Redonne-moi mon prénom.",p),("Mon copain, il s'appelle comment ?",r)]:
            yield item('personnes',tag,q,a+'.',h,val=True)
        h=[(f"Mon adresse est à {place}.","Ah bon ?"),
           (f"Je rectifie : j'habite à {city} et non à {place}.","Entendu.")]
        yield item('demenagement','CORRECTION',"Dans quelle ville est mon logement ?",city+'.',h,val=True)
        h=[(f"J'ai choisi {city} pour y vivre.","Je vois."),
           (f"Finalement, je ne déménagerai pas à {place}.","Je comprends.")]
        yield item('demi.tour','NEGATION',"Du coup, quelle ville je garde ?",city+'.',h,val=True)
        doc=memory(Études=topic,Ville=city,Prénom=p) if i%2 else memory(Prénom=p,Ville=city,Études=topic)
        yield item('formation',tag,"Tu me rappelles ma branche d'études ?",topic+'.',docs=doc,val=True)
        yield item('fiche',tag,"Tu as gardé mon prénom en tête ?",p+'.',docs=doc,val=True)
        x,y="vase gilet disque stylo pull bol".split()[i],"coussin ballon réveil pantalon rideau manteau".split()[i]
        a,b=COLORS[i],COLORS[-1-i]
        h=[(f"Le {x} {a} est à {p}. Le {y} {b} est à {r}.","Très bien.")]
        for q,v in [(f"À qui appartient le {x} ?",p),(f"Le {y}, il est de quelle couleur ?",b),
                    (f"Le {x} est-il {b} ?",'Non'), (f"Le {y} est-il {b} ?",'Oui')]:
            yield item('propriete','QUESTION_FACTUELLE',q,v+'.',h,cat='relation',val=True)
    for k,d in [('bénévole','Personne qui aide gratuitement.'),('vélo','Bicyclette.'),
                ('boussole','Instrument pour trouver le nord.'),('flocon','Petit amas de neige.'),
                ('torchon','Linge pour essuyer.'),('savon','Produit qui sert à laver.')]:
        yield item('definition','QUESTION_LEXICALE',f"Quel sens a le mot {k} ?",d,docs=memory(**{k:d}),
                   cat='lexique',val=True)


def rows():
    rng=Random(380402)
    yield from entity_rows(rng)
    yield from corrections(rng)
    yield from relations(rng)
    yield from lexical(rng)
    yield from fiction()
    yield from validation()


if __name__=='__main__':
    from collections import Counter
    from corpus031 import project
    data=list(rows())
    print(Counter((d['split'],d['cat']) for d in data))
    seen=set()
    for d in data:
        prefix=d['docs']+''.join(f'Moi : {u}\nTysonLM : {a}\n' for u,a in d['h'])+'Moi : '+d['q']+'\nTysonLM : '
        assert prefix not in seen, d
        seen.add(prefix)
        assert len(project(prefix+d['a']+'\t'))<=512, d
    print(len(data),'contextes uniques',len({d['family'] for d in data}),'familles')
