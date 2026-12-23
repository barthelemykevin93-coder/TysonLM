"use strict";
const $=id=>document.getElementById(id);
const token=document.querySelector('meta[name=session]').content;
let current=null, chats=[], turns=[], prefs, defaults, busy=false, editing=null, closed=false;
const icon=name=>'<svg aria-hidden="true"><use href="#i-'+name+'"></use></svg>';
document.querySelectorAll('[data-icon]').forEach(i=>i.innerHTML=icon(i.dataset.icon));
const tag=(name,text,cls)=>{
  const el=document.createElement(name);
  if(text!==undefined) el.textContent=text;
  if(cls) el.className=cls;
  return el;
};
function error(e){
  document.querySelectorAll('.panelError').forEach(n=>n.remove());
  const modal=document.querySelector('dialog[open]');
  if(e&&modal){const p=tag('p',e?.message||String(e),'panelError');p.role='alert';modal.prepend(p);modal.scrollTop=0;return;}
  $('error').hidden=!e;
  $('error').textContent=e?.message||e||'';
}
function protect(fn){return async(...args)=>{try{await fn(...args)}catch(e){error(e)}}}
async function api(action,fields={},consume=()=>{}){
  const res=await fetch('/api',{method:'POST',headers:{'Content-Type':'application/json','X-Tyson':token},
    body:JSON.stringify({action,...fields})});
  if(!res.ok) throw Error('Connexion locale refusée. Rouvre TysonLM.');
  const stream=res.body.getReader(), decoder=new TextDecoder();
  let pending='',last;
  for(;;){
    const part=await stream.read();
    if(part.done)break;
    pending+=decoder.decode(part.value,{stream:true});
    const rows=pending.split('\n');pending=rows.pop();
    for(const row of rows){
      last=JSON.parse(row);
      if(last.error)throw Error(last.error);
      consume(last);
    }
  }
  if(!last||pending||action==='send'&&!last.done)throw Error('Transmission interrompue. Vérifie ton historique.');
  return last;
}
function mobileClose(){document.body.classList.remove('open')}
function disable(lock){
  busy=lock;
  for(const id of ['model','settings','new','quit','input','lex','notes','mode','persona','about'])$(id).disabled=lock;
  $('augment').inert=lock;$('messages').inert=lock;$('ideas').inert=lock;
  $('history').inert=lock;
  $('send').disabled=lock||!$('input').value.trim();
}
function update(){
  if(prefs.model==='TITAN'){
    $('model').value='TITAN';
    $('params').textContent='Qwen 2.5 3B';
    $('format').textContent='Conversation';
    $('count').textContent='Contexte TITAN : 1024 tokens';
    $('send').disabled=!busy&&!$('input').value.trim();
    return;
  }
  const c=prefs.model!=='A+', width=prefs.model.startsWith('D')?512:c?128:64;
  $('model').value=prefs.model;
  $('params').textContent=release[prefs.model]?release[prefs.model].params.toLocaleString('fr-FR')+' paramètres':width===512?'2 969 423 paramètres':c?'648 207 paramètres':'122 639 paramètres';
  $('format').textContent={roles:'Conversation',dialogue:'Dialogue',suite:'Suite libre'}[prefs.format];
  const text=$('input').value;
  const n=Array.from(text.normalize('NFC')).length+({roles:17,dialogue:5,suite:0})[prefs.format];
  $('count').textContent=n>width?'Début tronqué · '+width+' tokens':'Contexte · '+width+' tokens';
  $('send').disabled=!busy&&!text.trim();
}
function list(){
  const panel=$('history');panel.replaceChildren();
  const q=$('query').value.toLocaleLowerCase();
  for(const chat of chats.filter(x=>x.title.toLocaleLowerCase().includes(q))){
    const line=tag('div',undefined,'item'+(chat.id===current?' current':''));
    const open=tag('button'),more=tag('button','•••');
    const glyph=tag('i');glyph.innerHTML=icon('bubble');
    open.append(glyph,tag('span',chat.title));open.title=chat.title;
    open.onclick=protect(()=>read(chat.id));
    more.title='Renommer ou supprimer';more.setAttribute('aria-label',more.title);
    more.onclick=()=>{editing=chat.id;$('title').value=chat.title;$('actions').showModal()};
    line.append(open,more);panel.append(line);
  }
  if(!panel.children.length)panel.append(tag('p',q?'Aucun résultat':'Aucune conversation'));
}
function fillForm(opts){
  for(const [k,v] of Object.entries(opts))$('options').elements.namedItem(k).value=v;
}
async function apply(opts){
  const prev=prefs.model;
  if(opts.model!==prev){
    disable(true);$('status').textContent='Chargement…';
    try{await api('load',{model:opts.model})}
    catch(e){$('model').value=prev;$('status').textContent='Chargement impossible';throw e}
    finally{disable(false)}
  }
  prefs={...opts};update();$('status').textContent='Local · CPU';error('');
}
function bubble(who,text,stamp,model){
  const item=tag('article',undefined,who),meta=tag('div',undefined,'meta');
  const label=modelName(model);
  meta.append(tag(who==='user'?'span':'strong',who==='user'?'Vous':'TysonLM '+label));
  if(stamp){
    const d=new Date(stamp);
    const date=tag('time',d.toLocaleTimeString('fr-FR',{hour:'2-digit',minute:'2-digit'}));date.title=d.toLocaleString('fr-FR');
    meta.append(date);
  }
  const msg=tag('div',text,'bubble');
  if(who!=='user'){
    const copy=tag('button');copy.title='Copier la réponse';copy.setAttribute('aria-label',copy.title);
    const glyph=tag('i');glyph.innerHTML=icon('copy');copy.append(glyph);
    copy.onclick=protect(async()=>{
      await navigator.clipboard.writeText(msg.textContent);
      copy.textContent='Copié';setTimeout(()=>copy.replaceChildren(glyph),1200);
    });
    meta.append(copy);
  }
  item.append(meta,msg);$('messages').append(item);
  return msg;
}
function bottom(){$('feed').scrollTop=$('feed').scrollHeight}
const versions={};
const modelName=model=>model==='TITAN'?'TITAN 3B · Rebirth':model==='D38'?'D 0.3.8 · Understanding':release[model]?'D 0.3.7 · '+release[model].role:versions[model]?'D 0.3.6 · '+versions[model]:model==='D'?'D 0.3.5':model==='C34'?'C 0.3.4':model+' 0.3.2';
$('leave').onclick=()=>$('comparison').close();
$('comparison').oncancel=e=>{if(busy)e.preventDefault()};
$('cancel').onclick=protect(()=>api('stop'));
async function compareTurn(t){
  if(t.settings.model==='TITAN')
    throw Error('Comparaison TITAN non disponible dans cette alpha.');
  if(busy)return;
  disable(true);$('comparison').showModal();$('leave').disabled=true;$('cancel').hidden=false;
  $('question').textContent=t.message;$('variants').replaceChildren();
  $('state').textContent='Génération en série · graine '+t.settings.seed;
  let text;
  try{
    const result=await api('compare',{chat:current,turn:t.id},event=>{
      if(event.model){
        const card=tag('section');text=tag('pre','');
        card.append(tag('strong','TysonLM '+modelName(event.model)),text,
          tag('small',event.context+' tokens en entrée'+(event.cut?' · début tronqué':'')));
        $('variants').append(card);
      }
      if(event.token!==undefined)text.textContent+=event.token;
      if(event.reason)text.parentElement.lastChild.textContent+=' · '+event.reason;
    });
    if(!result.done)throw Error('Transmission incomplète.');
    $('state').textContent=(result.stopped?'Comparaison interrompue':'Terminé')+' · Historique inchangé';
  }catch(e){$('state').textContent=e.message}
  finally{disable(false);$('leave').disabled=false;$('cancel').hidden=true}
}
function show(){
  $('messages').replaceChildren();$('welcome').hidden=turns.length!==0;
  for(const t of turns){
    bubble('user',t.message,t.sent);
    if(t.answer){
      const el=bubble('assistant',t.answer,t.finished,t.settings.model);
      el.parentElement.title='Graine '+t.settings.seed+' · '+t.settings.format+' · '+t.answer.length+' tokens';
    }
    const notes=[];
    if(t.status==='erreur')notes.push('Erreur : '+t.reason);
    if(t.status==='interrompu'||t.status==='pending')notes.push('Génération interrompue');
    if(!t.answer&&t.status==='ok')notes.push('Fin de séquence sans texte généré.');
    if(t.cut)notes.push('Début du message hors contexte');
    const previous=t.included===0?'Aucun échange repris':t.included+(t.included===1?' échange repris':' échanges repris');
    notes.push(t.prompt.length+' tokens en entrée · '+previous);
    const note=tag('p',notes.join(' · '),'note');
    $('messages').append(note);
    turnTools(t,note);
  }
  list();bottom();
}
async function read(id){
  if(busy)return;
  disable(true);mobileClose();error('');
  try{
    const rows=id?(await api('read',{chat:id})).turns:[];
    current=id;turns=rows;
    $('input').value='';$('input').style.height='';show();
  }finally{disable(false);update();$('input').focus()}
  if(turns.length){
    restoreContext(turns.at(-1).extra);
    await apply(turns.at(-1).settings);
  }
}
async function send(regen=null){
  if(prefs?.model==='TITAN' && !busy && regen)
    throw Error('Regeneration TITAN non disponible dans cette alpha.');
  if(busy){$('progress').textContent='Arrêt…';await api('stop');return}
  const text=regen?regen.message:$('input').value;
  if(!text.trim()||!prefs)return;
  const toolMatch=!regen&&text.trim().match(/^\/(academy|syntax|correct|linguistic|semantic|genesis|documents)\s+([\s\S]+)$/i);
  if(toolMatch){await runRebirthTool(toolMatch[1].toLowerCase(),toolMatch[2]);return;}
  const alexandriaCommand =
    prefs.model==='TITAN' &&
    $('mode').value==='pur' &&
    text.toLowerCase().startsWith('/alexandria ');

  if(!regen&&!alexandriaCommand&&
     (text.trim().startsWith('/')||$('mode').value==='direct')){
    await consult(text);$('input').value='';$('input').style.height='';update();return;
  }
  if(regen&&$('mode').value==='direct')throw Error('Choisis un mode neuronal pour régénérer.');
  const settings=regen?{...prefs,seed:(regen.settings.seed+1)%2147483648}:prefs;
  disable(true);error('');mobileClose();$('welcome').hidden=true;
  $('send').innerHTML='<i>'+icon('stop')+'</i>';
  $('send').title='Arrêter';$('send').setAttribute('aria-label','Arrêter');
  $('progress').textContent='Génération…';
  let reply,received=false,issue;
  bubble('user',text,new Date());bottom();
  try{
    await api('send',{chat:current,message:text,options:settings,context:flags(),regenerate:regen?.id},event=>{
      if(event.chat){
        received=true;current=event.chat;if(!regen){$('input').value='';$('input').style.height='';}
        $('send').disabled=false;
        $('count').textContent=event.context+' tokens en entrée';
      }
      if(event.token!==undefined){
        if(!reply)reply=bubble('assistant','',new Date(),prefs.model);
        reply.textContent+=event.token;bottom();
      }
    });
  }catch(e){issue=e}
  try{
    chats=(await api('list')).chats;
    if(received)turns=(await api('read',{chat:current})).turns;
    show();
  }finally{
    $('send').innerHTML='<i>'+icon('send')+'</i>';
    $('send').setAttribute('aria-label','Envoyer');$('send').title='Envoyer (Entrée)';
    $('progress').textContent='';disable(false);update();$('input').focus();
    if(issue)error(issue);
  }
}
$('input').oninput=()=>{const t=$('input');t.style.height='auto';t.style.height=Math.min(140,Math.max(48,t.scrollHeight))+'px';update()};
$('input').onkeydown=e=>{
  if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();if(!busy&&!e.repeat)protect(send)()}
};
$('send').onclick=protect(()=>send());
$('new').onclick=protect(()=>read(null));
$('model').onchange=protect(()=>apply({...prefs,model:$('model').value}));
$('query').oninput=list;
$('settings').onclick=()=>{fillForm(prefs);$('prefs').showModal()};
$('defaults').onclick=()=>fillForm(defaults);
$('options').onsubmit=protect(async e=>{
  e.preventDefault();const opts=Object.fromEntries(new FormData(e.target));
  for(const k in opts)if(typeof defaults[k]==='number')opts[k]=Number(opts[k]);
  $('prefs').close();await apply(opts);
});
$('edit').onsubmit=protect(async e=>{
  e.preventDefault();$('actions').close();
  await api('rename',{chat:editing,title:$('title').value});chats=(await api('list')).chats;list();
});
$('remove').onclick=protect(async()=>{
  if(!confirm('Supprimer définitivement cette conversation et tous ses messages ?'))return;
  $('actions').close();await api('delete',{chat:editing,confirm:true});
  chats=(await api('list')).chats;if(current===editing)await read(null);else list();
});
document.querySelectorAll('.close').forEach(b=>b.onclick=()=>b.closest('dialog').close());
document.querySelectorAll('[data-start]').forEach(b=>b.onclick=()=>{
  if($('mode').value==='direct')$('mode').value='pur';
  prefs.format=b.dataset.start.startsWith('Dans ')?'suite':b.dataset.start.startsWith('—')?'dialogue':'roles';
  updateMode();
  $('input').value=b.dataset.start;$('input').oninput();$('input').focus();
});
$('menu').onclick=()=>document.body.classList.toggle(matchMedia('(max-width:800px)').matches?'open':'closed');
$('shade').onclick=mobileClose;
$('quit').onclick=protect(async()=>{
  if(!confirm('Quitter le serveur local de TysonLM ? Ton historique est enregistré.'))return;
  await api('quit');closed=true;disable(true);$('send').disabled=true;$('status').textContent='Arrêté';
  error('TysonLM est fermé. Utilise le raccourci pour le relancer.');
});
setInterval(()=>{if(!closed)api('ping').catch(()=>error('Serveur arrêté. Relance TysonLM depuis le Bureau.'))},20000);
disable(true);$('send').disabled=true;
protect(async()=>{
  const data=await api('list');
  initTools(data);
  defaults=release.D37?{...data.defaults,model:release.D38?'D38':'D37',k:1,length:80}:data.defaults;
  prefs={...defaults,model:data.model||'C'};
  Object.assign(versions,data.versions);
  for(const select of [$('model'),$('options').elements.namedItem('model')]){
    const group=document.createElement('optgroup');
    group.label='TysonLM D · 512 tokens';
    for(const id of [...Object.keys(release),...Object.keys(versions)])group.append(new Option(modelName(id),id));
    select.prepend(group);
    select.append(new Option('TITAN 3B - Rebirth','TITAN'));
  }
  chats=data.chats;disable(false);update();list();$('status').textContent='Local · CPU';
  prefs={...defaults};update();
  updateMode();$('input').focus();
})();
