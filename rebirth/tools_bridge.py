import subprocess,sys,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
COMMANDS={'academy','syntax','correct','linguistic','semantic','genesis','documents'}
def run_tool(cmd,query):
    if cmd not in COMMANDS or not query.strip() or len(query)>12000: raise ValueError('Commande ou texte invalide.')
    import psutil
    if psutil.virtual_memory().available < 1800*2**20: raise MemoryError('RAM insuffisante pour cet outil.')
    p=subprocess.run([str(ROOT/'tysonlm_hybrid/.venv/Scripts/python.exe'),'-X','utf8','-B',str(ROOT/'rebirth/tools_worker.py')],input=json.dumps({'cmd':cmd,'query':query}),capture_output=True,encoding='utf-8',timeout=240,cwd=str(ROOT),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try: result=json.loads(p.stdout)
    except ValueError: raise RuntimeError('Outil interrompu: '+p.stderr[-500:])
    if p.returncode or 'error' in result: raise RuntimeError(result.get('error','Outil interrompu'))
    return result['answer']
def trainer():
    python=ROOT.parent/'.venv/Scripts/python.exe'
    subprocess.Popen([str(python),'-X','utf8','-B','-m','tysontrainer'],cwd=str(ROOT),creationflags=getattr(subprocess,'CREATE_NEW_CONSOLE',0))
