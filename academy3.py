"""TysonAcademy III: independent experimental CPU trainer."""
import argparse, copy, math, os, random, time, uuid
from pathlib import Path
import torch
from tysonlibrary.entrainer import read, batch, backwards, connect, Samples
from tysonlibrary.traiter import TOK
from tysonlibrary.acquerir import digest
from tysontrainer.academy import School, CACHE
from tysontrainer.academy2 import exercise
from tysontrainer.langue import evaluate
from modele035 import TysonD


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--resume', type=Path, default=None)
    args = parser.parse_args()
    if not 1 <= args.steps <= 1000:
        parser.error('steps must be between 1 and 1000')
    import psutil
    if psutil.virtual_memory().available < 1800*2**20:
        raise MemoryError('Insufficient available RAM (1800 MiB required)')
    torch.set_num_threads(2)
    source = args.resume if args.resume is not None else Path('tysontrainer/sessions/dernier.pt')
    out = Path('academy3_runs') / uuid.uuid4().hex[:12]
    out.mkdir(parents=True, exist_ok=False)
    ck = read(source)
    if ck['tokenizer'] != TOK or ck['academy'] != digest(CACHE):
        raise ValueError('Tokenizer or academy mismatch')
    state = copy.deepcopy(ck['state'])
    model = TysonD()
    model.load_state_dict(ck['weights'], strict=True)
    opt = torch.optim.AdamW(model.parameters())
    opt.load_state_dict(ck['optimizer'])
    if any(int(v['step']) != state['step'] for v in opt.state.values()):
        raise ValueError('Optimizer step mismatch')
    torch.set_rng_state(ck['rng'])
    db = connect()
    try:
        data = Samples(db, ck['catalog'])
        school = School(db, data)
        before = evaluate(model, data)
        print('BEFORE', before['bpc'], before['linguistique'], flush=True)
        # Independent experimental format: do not use as a Trainer checkpoint.
        def save_result(metrics):
            target = out / 'experimental.pt'
            temp = out / (uuid.uuid4().hex + '.part')
            torch.save(dict(format='academy3-experimental-v1', weights=model.state_dict(), optimizer=opt.state_dict(), state=state, rng=torch.get_rng_state(), catalog=ck['catalog'], tokenizer=TOK, academy=ck['academy'], metrics=metrics, parent=str(source), coverage_tracked=False), temp)
            for i in range(20):
                try:
                    os.replace(temp, target)
                    break
                except PermissionError:
                    if i == 19: raise
                    time.sleep(.1)
            print('SAVED', target, flush=True)
        for i in range(args.steps):
            if psutil.virtual_memory().available < 1200*2**20:
                print('STOP: low RAM', flush=True)
                break
            step = state['step'] + 1
            rng = random.Random(60000 + step)
            rows = []
            for k in (0, 0, 1, 1, 2, 3):
                sample = exercise(school.sent, rng, 128) if k == 1 and rng.random() < .2 else None
                b, mask, _ = sample if sample is not None else school.draw(k, rng, 5, 128)
                if not 0 <= mask < len(b)-1: raise ValueError('Invalid mask')
                rows.append((b, mask))
            x,y = batch(rows)
            for j,(_,mask) in enumerate(rows): y[j,:mask] = -100
            model.train()
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]['lr'] = 3e-5*math.sqrt(240/step)*state['factor']
            loss = torch.nn.functional.cross_entropy(model(x).transpose(1,2), y)
            backwards(model, loss)
            opt.step()
            state['step'] = step
            state['total'] += int((y != -100).sum())
            print(f'Step {step}: loss={loss.item():.4f}', flush=True)
            if (i+1)%10 == 0: save_result(None)
        after = evaluate(model,data)
        state['metrics'] = after
        save_result(after)
        print('AFTER', after['bpc'], after['linguistique'], flush=True)
        for row in after['generations']: print(row['prompt'], row['raw'])
    finally:
        db.close()

if __name__ == '__main__':
    main()
