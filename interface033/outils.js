"use strict";
const release={},profiles={};
let reviewing=null, correcting=false, noticeTimer;

function flash(msg){
  clearTimeout(noticeTimer);
  $('notice').textContent=msg;
  $('notice').hidden=false;
  noticeTimer=setTimeout(()=>$('notice').hidden=true,3600);
}
function flags(){
  const mode=$('mode').value, aug=mode==='augmente';
  return {mode,profile:$('persona').value,memory:aug&&$('useMem').checked,
    lexicon:aug&&$('useLex').checked,guide:aug&&$('useLex').checked&&$('guide').checked};
}
function updateMode(){
  const pure=$('mode').value==='pur', direct=$('mode').value==='direct';
  if(pure)$('persona').value='tyson';
  $('augment').hidden=pure||direct;
  $('guide').disabled=!$('useLex').checked;
  $('input').placeholder=direct?'Chercher un mot ou taper /memoires…':'Écrire à '+profiles[$('persona').value].name+'…';
  $('subtitle').textContent=direct?'Cherche dans TysonLex ou consulte tes notes. Aucun calcul neuronal.':
    pure?'Écris à Tyson ou choisis une amorce.':'Le réseau peut recevoir des extraits de tes sources locales.';
  $('ideas').hidden=direct;
  $('greet').textContent=direct?'Consultation locale':'On discute';
  if(!direct)$('greet').append(tag('span',' ?'));
  $('about').title=profiles[$('persona').value].name+' · Modes et commandes';
  if(prefs)update();
}
function restoreContext(extra){
  $('mode').value=extra?.mode||'pur';
  $('persona').value=profiles[extra?.profile]?extra.profile:'tyson';
  if(extra?.mode==='augmente'){
    $('useLex').checked=extra.lexicon;
    $('useMem').checked=extra.memory;
    $('guide').checked=extra.guide;
  }
  updateMode();
}
function action(text,fn){
  const btn=tag('button',text,'compare');
  btn.type='button';btn.onclick=protect(fn);
  return btn;
}
function showInfo(title,content){
  $('sheetTitle').textContent=title;
  $('info').replaceChildren(...content);
  $('details').showModal();$('details').scrollTop=0;
}
function explain(){
  const p=profiles[$('persona').value];
  showInfo('Modes et commandes',[
    tag('h3',p.name+' · '+p.universe),tag('p',p.description),
    tag('h3','Neuronal pur'),tag('p','Seuls le modèle et les tours récents du même mode sont utilisés. La réponse peut être fausse, même si sa forme est naturelle.'),
    tag('h3','Neuronal augmenté'),tag('p','Le réseau reçoit les notes pertinentes et les indices lexicaux activés. Choisir Tyson Yasuke ajoute sa fiche ALPHA-56. Le guidage lexical favorise certaines lettres, sans les imposer.'),
    tag('h3','Consultation directe'),tag('p','Résultats documentaires affichés à part. Les commandes fonctionnent aussi depuis les deux autres modes.'),
    tag('pre','/lexique lumière\n/synonymes heureux\n/contraire facile\n/conjuguer venir\n/classe adverbe\n/profil\n/memoriser prénom = Noa\n/memoires\n/corriger prénom = Alma\n/oublier prénom\n/memoire off\n/memoire on'),
    tag('p','La mémoire persistante se limite à cette conversation et à ce profil. Elle n’apprend rien automatiquement.'),
    tag('h3','Décodage'),tag('p','Avec Top-k égal à 1, régénérer donne le même résultat. Augmente Top-k pour essayer une autre graine. Les formats Dialogue et Suite libre emploient le chemin littéraire.')]);
}
function turnTools(t,note){
  const extra=t.extra||{}, panel=tag('div',undefined,'actions037');
  const mode=extra.mode==='augmente'?'Augmenté':'Pur';
  const character=profiles[extra.profile]?.name||'TysonLM';
  if(t.settings.model==='TITAN'){
    const u=extra.usage||{};
    note.textContent=[
      (u.prompt_tokens??'?')+' tokens en entree',
      (t.included||0)+' echange(s) repris',
      'Pur',
      character
    ].join(' | ');
  }
  note.textContent+=' · '+[mode,character,(t.settings.model==='TITAN'
      ? (extra.usage?.completion_tokens ?? '?')+' tokens produits'
      : Array.from(t.answer).length+' tokens produits'),
    (t.seconds||0).toFixed(2)+' s',t.reason||''].join(' · ');
  panel.append(action('Comparer',()=>compareTurn(t)), action('Régénérer',()=>send(t)),
    action('Contexte',()=>{
      const content=[tag('h3',modelName(t.settings.model)+' · '+character),
        tag('p',mode+' · '+(t.included||0)+' tour(s) · graine '+t.settings.seed),
        tag('p',t.settings.model==='TITAN'?
          'Temperature 0.5 | Top-k 40 | Top-p 0.95 | Limite 384 tokens | ChatML':
'Température '+t.settings.temperature+' · Top-k '+t.settings.k+' · Top-p '+t.settings.p+
          ' · limite '+t.settings.length+' · '+t.settings.format)];
      if(extra.guide)content.push(tag('p','Guidage lexical actif'));
      if(extra.regenerated_from)content.push(tag('p','Nouvelle génération du tour '+extra.regenerated_from));
      if(extra.dropped)content.push(tag('p',extra.dropped+' extrait(s) écarté(s) faute de place.'));
      for(const row of extra.sources||[])content.push(tag('h3',row.source),tag('p',row.text));
      content.push(tag('h3','Texte transmis au réseau'),tag('pre',t.prompt));
      showInfo('Contexte',content);
    }));
  if(t.status==='ok')panel.append(action('Évaluer',()=>{
    reviewing=t.id;$('review').reset();$('better').required=false;$('rating').showModal();
  }));
  $('messages').append(panel);
}
function flexion(r){
  return [r.form,r.lemma!==r.form?'→ '+r.lemma:'',r.pos,r.gender,r.number,r.mood,r.tense,
    r.person?'pers. '+r.person:'',r.hypothesis?'analyse possible':''].filter(Boolean).join(' · ');
}
function displayLex(d){
  const out=$('matches'), row=d.info;
  $('term').value=row.term;out.replaceChildren();
  out.append(tag('h3',(row.term||$('pos').value)+' · '+row.mode));
  if(row.mode==='absent'){
    out.append(tag('p','Aucune entrée trouvée. Un mot absent peut être un nom ou une invention.'));
    for(const word of row.suggestions)out.append(action(word,()=>lookup(word,'')));
    return;
  }
  const syn=tag('section'),flex=tag('details');
  if(row.antonyms.length)syn.append(tag('h3','Contraires possibles'),tag('p',row.antonyms.join(' · ')),tag('small',row.sources.antonyms));
  if(row.synonyms.length){
    syn.append(tag('h3','Synonymes possibles'));
    for(const s of row.synonyms)syn.append(tag('p',s.lemma+' · '+s.pos+' — '+s.terms.join(', ')));
    syn.append(tag('small',row.sources.synonyms));
  }
  if(row.flexions.length){
    flex.append(tag('summary','Formes attestées · '+row.flexions.length));
    for(const r of row.flexions)flex.append(tag('p',flexion(r)));
    flex.append(tag('small',row.sources.forms));
    flex.open=d.action==='conjugaison';
  }
  if(['synonyme','contraire'].includes(d.action))out.append(syn);
  if(d.action==='conjugaison')out.append(flex);
  for(const r of row.forms)out.append(tag('p',flexion(r),'analysis'));
  if(row.forms.length)out.append(tag('small',row.sources.forms));
  for(const r of row.entries){
    const block=tag('section');
    block.append(tag('h3',[r.lemma,r.pos,r.gender].filter(Boolean).join(' · ')));
    const meta=[r.domain,r.region,r.register,r.freq?'Zipf '+r.freq:''].filter(Boolean);
    if(meta.length)block.append(tag('small',meta.join(' · ')));
    const ol=tag('ol');
    for(const s of r.senses)ol.append(tag('li',s));
    block.append(ol,tag('small',r.source));out.append(block);
  }
  if(!syn.isConnected)out.append(syn);
  if(row.flexions.length&&!flex.isConnected)out.append(flex);
}
async function lookup(word,category){
  error('');
  if(!word.trim()&&!category)throw Error('Écris un mot ou sélectionne une classe.');
  $('pos').value=category;
  const query=word.trim()?'/lexique '+word:'/classe '+category;
  displayLex(await api('document',{query,pos:category,profile:$('persona').value}));
  $('dictionary').scrollTop=0;
}

function resetEntry(){
  $('entry').reset();$('key').readOnly=false;$('discard').hidden=true;
  $('saveNote').textContent='Mémoriser';correcting=false;
}
async function displayNotes(d){
  if(current!==d.chat){
    current=d.chat;chats=(await api('list')).chats;list();
  }
  $('memTitle').textContent=d.scope+' · '+d.notes.length+' note(s)';
  $('enabled').checked=d.enabled;
  const out=$('saved');out.replaceChildren();resetEntry();
  for(const item of d.notes){
    const block=tag('section');
    block.append(tag('h3',item.label),tag('p',item.value),
      action('Corriger',()=>{
        $('key').value=item.label;$('key').readOnly=true;$('discard').hidden=false;
        $('value').value=item.value;correcting=true;$('saveNote').textContent='Corriger';$('value').focus();
      }),action('Oublier',async()=>{
        if(confirm('Supprimer la note « '+item.label+' » ?'))await changeNotes('forget',item.label);
      }));
    out.append(block);
  }
  if(!d.notes.length)out.append(tag('p','Aucune note pour ce profil dans la conversation.'));
  $('clearNotes').hidden=!d.notes.length;
  if(!$('memories').open)$('memories').showModal();
}
async function changeNotes(operation,arg='',confirm=false){
  error('');
  const data=await api('memory',{operation,arg,confirm,chat:current,profile:$('persona').value});
  await displayNotes(data);
}
async function consult(query){
  disable(true);mobileClose();error('');
  try{
    if(/^\/oublier\s/i.test(query.trim())&&!confirm('Oublier cette note ?'))return;
    const d=await api('document',{query,chat:current,profile:$('persona').value});
    if(d.document==='memoire')await displayNotes(d);
    if(d.document==='lexique'){
      $('pos').value='';$('dictionary').showModal();displayLex(d);$('dictionary').scrollTop=0;
    }
    if(d.document==='fiche')showInfo('Fiche locale · '+d.profile.name,
      [tag('h3',d.profile.universe),tag('p',d.profile.description),
        ...Object.values(d.profile.facts).map(s=>tag('p',s))]);
  }finally{disable(false)}
}
async function runRebirthTool(tool,query){
  if(busy)return;
  disable(true);error('');
  try{const d=await api('rebirth_tool',{tool,query});showInfo('Hybrid · '+tool,[tag('pre',d.answer)]);}
  finally{disable(false);}
}
function initTools(data){
  $('rebirthTools').onclick=()=>showInfo('Outils Hybrid',[
    ...Object.entries({academy:'Académie littéraire',syntax:'Analyse syntaxique',correct:'Correction',linguistic:'Analyse complète',semantic:'Recherche sémantique',genesis:'Genesis Router',documents:'Documents locaux',alexandria:'Alexandria + TITAN'}).map(([k,v])=>action(v,()=>{$('details').close();$('input').value='/'+k+' ';$('input').oninput();$('input').focus();}))]);
  $('rebirthTrainer').onclick=protect(async()=>{if(busy)return;if(confirm('Ouvrir TysonTrainer dans une console séparée ? Ne lance pas de génération pendant un entraînement.')){await api('rebirth_trainer');flash('Lancement TysonTrainer demandé.');}});
  Object.assign(release,data.release);
  Object.assign(profiles,data.profiles);
  for(const [id,p] of Object.entries(profiles))$('persona').append(new Option(p.name,id));
  for(const rating of data.ratings)$('ratingType').append(new Option(rating,rating));
  $('report').hidden=!data.report;
  $('ratingType').onchange=()=>$('better').required=$('ratingType').value===data.ratings.at(-1);
  $('review').onsubmit=protect(async e=>{
    e.preventDefault();
    await api('feedback',{chat:current,turn:reviewing,category:$('ratingType').value,correction:$('better').value});
    $('rating').close();flash('Avis enregistré sur ce PC. Aucun apprentissage lancé.');
  });
  $('mode').onchange=updateMode;
  $('about').onclick=explain;
  $('useLex').onchange=updateMode;
  $('persona').onchange=()=>{
    if($('persona').value!=='tyson'&&$('mode').value==='pur')$('mode').value='augmente';
    updateMode();
  };
  $('lex').onclick=()=>{
    mobileClose();error('');$('dictionary').showModal();$('term').focus();
  };
  $('lookup').onsubmit=protect(async e=>{
    e.preventDefault();await lookup($('term').value,$('pos').value);
  });
  $('notes').onclick=protect(async()=>{mobileClose();await changeNotes('list')});
  $('entry').onsubmit=protect(async e=>{
    e.preventDefault();
    if($('key').value.includes('='))throw Error('La clé ne peut pas contenir un signe égal.');
    await changeNotes(correcting?'correct':'create',$('key').value+'='+$('value').value);
  });
  $('discard').onclick=resetEntry;
  $('enabled').onchange=protect(async()=>{
    try{await changeNotes('switch',$('enabled').checked?'on':'off')}
    catch(e){$('enabled').checked=!$('enabled').checked;throw e}
  });
  $('clearNotes').onclick=protect(async()=>{
    if(confirm('Supprimer toutes les notes de ce profil dans cette conversation ?'))await changeNotes('clear','',true);
  });
}
