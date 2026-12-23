from .engine import *
import argparse,webbrowser,threading,html,secrets
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer

def report(info):
    p=OUT/info['id']
    write(p.with_suffix('.json'),info)
    lines=['# TysonTrainer · '+info['id']]
    for k,v in info.items():
        if isinstance(v,dict) and 'bpc' in v:
            lines.append(f"## {k} · {v['bpc']:.4f} BPC · lexique {v['lexique']:.1%} · choix {v['choix']}/8")
            lines.extend('    '+r['prompt']+r['raw'] for r in v['generations'])
        else:lines.append(f'- {k} — {v}')
    p.with_suffix('.md').write_text('\n\n'.join(lines),encoding='utf8')
    print(info['status'],info.get('reason'),p,flush=True)

def dashboard():
    token=secrets.token_urlsafe(24)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def do_GET(self):
            if self.path!='/':return self.send_error(404)
            body=(HOME/'panel.html').read_text('utf8').replace('TOKEN',token)
            files=sorted(OUT.glob('20*.json'),reverse=True)
            data=[readj(LIVE) if LIVE.exists() else {}]+[readj(p) for p in files[:30]]
            body=body.replace('PAYLOAD',json.dumps(data).replace('<','\\u003c')).encode()
            self.send_response(200)
            self.send_header('Content-Type','text/html;charset=utf-8')
            self.end_headers()
            self.wfile.write(body)
        def do_POST(self):
            if self.path!='/'+token:return self.send_error(403)
            STOP.touch()
            self.send_response(303)
            self.send_header('Location','/')
            self.end_headers()
    s=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    threading.Thread(target=s.serve_forever,daemon=True).start()
    url='http://127.0.0.1:'+str(s.server_port)
    print(url,flush=True)
    webbrowser.open(url)
    return s

def main():
    cfg=readj(HOME/'config.json')
    modes=list(cfg['modes'])
    parser=argparse.ArgumentParser()
    parser.add_argument('action',nargs='?',default='menu',choices=['menu','train','resume','stats','stop','eval','compare'])
    parser.add_argument('--minutes',type=float,default=15)
    parser.add_argument('--mode',type=int,choices=range(1,8),default=6)
    parser.add_argument('--cpu',type=int,choices=[1,2,3],default=2)
    parser.add_argument('--steps',type=int,default=0)
    parser.add_argument('--web',action='store_true')
    a=parser.parse_args()
    if any(len(m)!=4 or min(m)<0 or sum(m)!=100 for m in list(cfg['modes'].values())+cfg['levels']):
        parser.error('Chaque mélange doit totaliser 100 %')
    if min(cfg['evaluate'],cfg['save'],cfg['patience'])<1 or not all(1<=n<=8 for n in cfg['threads']):
        parser.error('Configuration CPU ou intervalles invalides')
    menu=a.action=='menu'
    if menu:
        print('TYSONTRAINER\n1  15 min   2  30 min   3  1 h   4  3 h   5  6 h   6  8 h\n7  Durée libre   8  Reprendre   9  Tableau de bord\n10 Évaluer   11 Comparer   12 Arrêt propre')
        i=int(input('Choix > '))
        if not 1<=i<=12:raise ValueError('Choix')
        a.action='train' if i<=7 else ['resume','stats','eval','compare','stop'][i-8]
        if i<=7:
            a.minutes=[15,30,60,180,360,480][i-1] if i<=6 else float(input('Minutes > '))
            for j,m in enumerate(modes,1):print(j,m)
            a.mode=int(input('Mode > '))
        if i<=8:a.cpu=int(input('CPU 1 économique, 2 équilibré, 3 performance > ') or 2)
        a.web=True
    if a.action=='stop':
        STOP.touch()
        print('Arrêt demandé')
        return
    if a.action=='stats':
        if a.web:dashboard();input('Entrée pour fermer le tableau')
        elif LIVE.exists():print(LIVE.read_text('utf8'))
        return
    a.resume=a.action=='resume'
    if not 1<=a.mode<=7 or not 1<=a.cpu<=3 or not 0<a.minutes<=1440 or a.steps<0:raise ValueError('Options invalides')
    if a.resume and not LAST.exists():raise ValueError('Aucune session à reprendre')
    if a.minutes>60 or a.resume:
        if input('Confirmer la durée ou le solde de la reprise (O/N) > ').lower()!='o':return
    a.mode=modes[a.mode-1]
    if a.web:dashboard()
    run(a,cfg,report)
    if a.web:input('Rapport prêt. Entrée pour quitter.')
if __name__=='__main__':main()
