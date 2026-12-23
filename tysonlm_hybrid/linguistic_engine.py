
from pathlib import Path
import sys, re, unicodedata
ROOT=Path(__file__).parent
_nlp=None
_gc=None

def analyze(text):
    global _nlp
    if _nlp is None:
        import spacy
        _nlp=spacy.load('fr_core_news_md')
    doc=_nlp(text)
    labels={'NOUN':'nom','VERB':'verbe','AUX':'auxiliaire','ADJ':'adjectif','ADV':'adverbe','PRON':'pronom','DET':'déterminant','PROPN':'nom propre','ADP':'préposition','CCONJ':'conjonction','SCONJ':'subordonnant'}
    lines=[]
    for t in doc:
        if t.is_space or t.is_punct: continue
        role={'nsubj':'sujet','obj':'complément direct','iobj':'complément indirect','ROOT':'racine','amod':'modificateur adjectival'}.get(t.dep_,t.dep_)
        lines.append(f'{t.text} : {labels.get(t.pos_,t.pos_)} | lemme : {t.lemma_} | fonction : {role} | {t.morph}')
    return '\n'.join(lines) or 'Aucun mot analysable.'

def errors(text):
    global _gc
    if _gc is None:
        sys.path.insert(0,str(ROOT/'linguistic_vendor'))
        from grammalecte import GrammarChecker
        _gc=GrammarChecker('fr')
    result=[]
    for paragraph in text.splitlines():
        if not paragraph.strip(): continue
        grammar, spelling=_gc.getParagraphErrors(paragraph)
        for e in list(grammar)+list(spelling):
            a,b=e.get('nStart',0),e.get('nEnd',0)
            suggestions=e.get('aSuggestions',[]) or []
            result.append(f'« {paragraph[a:b]} » : {e.get("sMessage","Orthographe à vérifier")}'+ (' | Suggestions : '+', '.join(suggestions[:5]) if suggestions else ''))
    return '\n'.join(result) or 'Aucune erreur détectée (cela ne garantit pas un texte parfait).'

def route(prompt):
    m=re.match(r'^\s*(/syntax|/correct|/linguistic|analyse (?:grammaticalement|syntaxiquement)|analyse (?:grammaticale|syntaxique)|corrige (?:les fautes de )?(?:cette phrase|ce texte))\s*(?::\s*|\s+)(.+)$',prompt,re.I|re.S)
    if not m: return None
    action,text=m[1].lower(),m[2].strip()
    if len(text)>12000: return 'Texte trop long : limite de 12 000 caractères.'
    if action=='/linguistic': return analyze(text)+'\n\n'+errors(text)+'\n[Sources : spaCy et Grammalecte]'
    if action=='/correct' or action.startswith('corrige'): return errors(text)+'\n[Source : Grammalecte]'
    return analyze(text)+'\n[Source : spaCy]'
