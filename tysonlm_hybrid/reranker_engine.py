
from pathlib import Path
import math
ROOT=Path(__file__).resolve().parent
_model=None

def engine():
    global _model
    if _model is None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        models={x['model'] for x in TextCrossEncoder.list_supported_models()}
        name='BAAI/bge-reranker-v2-m3'
        if name not in models: raise RuntimeError('Reranker multilingue absent de cette version FastEmbed : '+str(models))
        _model=TextCrossEncoder(model_name=name,cache_dir=str(ROOT/'reranker_models'),threads=4)
    return _model

def rank(query, rows):
    if not rows: return []
    scores=list(engine().rerank(query,[r[1] for r in rows],batch_size=4))
    if len(scores)!=len(rows) or not all(math.isfinite(float(x)) for x in scores): raise ValueError('Scores invalides')
    return [r[0] for _,r in sorted(zip(scores,rows),key=lambda x:float(x[0]),reverse=True)]

if __name__=='__main__':
    q='Un homme pleure la mort de son épouse.'
    rows=[(1,'Le mariage était joyeux et le repas délicieux.'),(2,'Depuis la mort de sa femme, il pleurait chaque nuit.'),(3,'Le jardin était rempli de fleurs.')]
    result=rank(q,rows); print('Classement test:',result)
    if result[0]!=2: raise SystemExit('Test de pertinence non réussi.')
