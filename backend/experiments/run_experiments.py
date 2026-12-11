"""Reproduce the independent training-seed experiment; never overwrite app models."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse, csv, hashlib, json, platform, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import numba
from pixel_drift.train import (train, load_policy, BENCHMARK_POLICIES, TRAINABLE_MODELS,
    TRAINING_TRACK_SEEDS, COLLISION_PENALTY_SECONDS)
from pixel_drift.learning import evaluate_one, LEARNED_POLICY
from pixel_drift.neural import Network, evaluate_neural
from pixel_drift.physics import DT, MAX_STEPS, N_ACTIONS
from pixel_drift.track import SURFACES, generate

ROOT = Path(__file__).resolve().parents[2]
METRICS = ('completion_pct','time_s','adjusted_time_s','collisions','offroad_s','reward','progress_pct')

def scenarios(start, count):
    rng = np.random.default_rng(726)
    surfaces = tuple(SURFACES)
    return [(generate(start+i, surfaces[i%len(surfaces)]), float(rng.uniform(-4,4)),
             float(rng.uniform(-.07,.07))) for i in range(count)]

def evaluate(name, seed, checkpoint, agent, cases, kind):
    policy = dict(BENCHMARK_POLICIES)[name]
    q = agent[0] if isinstance(agent, tuple) else np.empty((0,N_ACTIONS),np.float32)
    rows=[]
    for i,(track,offset,heading) in enumerate(cases):
        vals = (evaluate_neural(agent,track,offset,heading) if isinstance(agent,Network) else
                evaluate_one(q,track.curvature,track.ds,track.grip,policy,500+i,offset,heading))
        reward, duration, collisions, off, finished, progress = map(float,vals)
        rows.append(dict(kind=kind,model=name,train_seed=seed,checkpoint=checkpoint,track_seed=track.seed,
            surface=track.surface,initial_offset=offset,initial_heading=heading,eval_rng_seed=500+i,
            completion_pct=100*finished,time_s=duration,adjusted_time_s=duration+COLLISION_PENALTY_SECONDS*collisions,
            collisions=collisions,offroad_s=off*DT,reward=reward,progress_pct=min(progress,1)*100))
    return rows

def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def job(args):
    name,seed,episodes,root,start,count=args
    root=Path(root); folder=root/'checkpoints'; folder.mkdir(exist_ok=True)
    print(f'Train {name} seed={seed} episodes={episodes}',flush=True)
    meta=train(name,episodes,seed,output=folder,checkpoint_every=episodes)
    checkpoint=meta['checkpoint']
    agent=load_policy(name,folder,checkpoint)
    rows=evaluate(name,seed,checkpoint,agent,scenarios(start,count),'independent')
    payload={'metadata':meta,'rows':rows}
    dest=root/'runs'/f'{name}_seed{seed}.json'; dest.write_text(json.dumps(payload,indent=2))
    print(f'Done {name} seed={seed}: adjusted={np.mean([r["adjusted_time_s"] for r in rows]):.2f}s',flush=True)
    return payload

def aggregate(rows, by_surface=False):
    groups=defaultdict(list)
    for r in rows:
        groups[(r['kind'],r['model'],r['surface'] if by_surface else 'all',r['train_seed'])].append(r)
    per_run=[]
    for (kind,model,surface,seed),items in sorted(groups.items(),key=lambda x:str(x[0])):
        per_run.append(dict(kind=kind,model=model,surface=surface,train_seed=seed,scenarios=len(items),
            **{m:float(np.mean([r[m] for r in items])) for m in METRICS}))
    by_model=defaultdict(list)
    for r in per_run: by_model[(r['kind'],r['model'],r['surface'])].append(r)
    summary=[]
    for (kind,model,surface),items in sorted(by_model.items()):
        record=dict(kind=kind,model=model,surface=surface,n_runs=len(items),scenarios_per_run=items[0]['scenarios'])
        for m in METRICS:
            values=[r[m] for r in items]; record[m+'_mean']=float(np.mean(values)); record[m+'_sd']=float(np.std(values,ddof=1)) if len(values)>1 else ''
        summary.append(record)
    return per_run,summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]); p.add_argument('--models',nargs='+',choices=TRAINABLE_MODELS,default=list(TRAINABLE_MODELS))
    p.add_argument('--episodes',type=int,default=10000); p.add_argument('--scenarios',type=int,default=90); p.add_argument('--test-start',type=int,default=10000)
    p.add_argument('--workers',type=int,default=1); p.add_argument('--output',type=Path,default=ROOT/'results'); p.add_argument('--reuse',action='store_true',help='Reuse completed runs only when config matches')
    a=p.parse_args(); root=a.output.resolve(); root.mkdir(parents=True,exist_ok=True); (root/'runs').mkdir(exist_ok=True)
    if len(set(a.seeds))!=len(a.seeds) or len(a.seeds)<3: p.error('Need at least three distinct seeds')
    if len(set(a.models))!=len(a.models) or a.episodes<=0 or a.scenarios<3 or a.workers<1 or min(a.seeds)<0 or a.test_start<0: p.error('Invalid configuration')
    if set(range(a.test_start,a.test_start+a.scenarios)) & set(TRAINING_TRACK_SEEDS): p.error('Test and train tracks overlap')
    source=Path(__file__).resolve().parents[1]/'pixel_drift'
    config=dict(models=a.models,seeds=a.seeds,episodes=a.episodes,scenarios=a.scenarios,test_start=a.test_start,
        train_track_seeds=list(TRAINING_TRACK_SEEDS),surfaces=SURFACES,dt=DT,max_steps=MAX_STEPS,collision_penalty_s=COLLISION_PENALTY_SECONDS,
        evaluation_start_rng_seed=726,python=platform.python_version(),numpy=np.__version__,numba=numba.__version__,
        source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(source.glob('*.py'))})
    cfg=root/'experiment_config.json'
    if cfg.exists():
        if not a.reuse: p.error('Output already has an experiment; use a new --output or --reuse')
        if json.loads(cfg.read_text())!=config: p.error('Configuration differs; choose another output directory')
    cfg.write_text(json.dumps(config,indent=2))
    jobs=[]; payloads=[]
    for name in a.models:
        for seed in a.seeds:
            path=root/'runs'/f'{name}_seed{seed}.json'
            if a.reuse and path.exists():
                payload=json.loads(path.read_text()); meta=payload['metadata']; assert meta['seed']==seed and meta['episodes']==a.episodes
                if not (root/'checkpoints'/name/(meta['checkpoint']+'.npz')).is_file(): raise FileNotFoundError(meta['checkpoint'])
                payloads.append(payload)
            else: jobs.append((name,seed,a.episodes,str(root),a.test_start,a.scenarios))
    if a.workers==1: payloads.extend(job(j) for j in jobs)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool: payloads.extend(pool.map(job,jobs))
    cases=scenarios(a.test_start,a.scenarios)
    rows=[r for payload in payloads for r in payload['rows']]
    for name,policy in BENCHMARK_POLICIES:
        if policy!=LEARNED_POLICY: rows.extend(evaluate(name,'','',None,cases,'baseline'))
    # Single-seed historical checkpoints are evaluated separately on the same new set.
    for name in a.models:
        try: agent=load_policy(name,ROOT/'backend'/'models','legacy')
        except FileNotFoundError: continue
        rows.extend(evaluate(name,42,'legacy',agent,cases,'legacy'))
    rows.sort(key=lambda r:(r['kind'],r['model'],str(r['train_seed']),r['track_seed']))
    write_csv(root/'raw_results.csv',rows)
    per_run,summary=aggregate(rows); surface_runs,surface_summary=aggregate(rows,True)
    write_csv(root/'per_run.csv',per_run); write_csv(root/'summary.csv',summary)
    write_csv(root/'surface_per_run.csv',surface_runs); write_csv(root/'surface_summary.csv',surface_summary)
    histories=[dict(model=p['metadata']['name'],train_seed=p['metadata']['seed'],**h) for p in payloads for h in p['metadata']['history']]
    write_csv(root/'learning_curves.csv',histories)
    from plot_results import plot_all
    plot_all(root)
    print(f'Complete: {len(payloads)} independent training runs, {len(rows)} evaluation rows.',flush=True)

if __name__=='__main__': main()
