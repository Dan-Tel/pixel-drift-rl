"""Re-evaluate exact saved checkpoints and verify raw data/summary (without training)."""
import argparse, csv, json, hashlib
from pathlib import Path
from run_experiments import ROOT, METRICS, scenarios, evaluate, aggregate, load_policy
import numpy as np

def read(path):
    with path.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,default=ROOT/'results'); a=p.parse_args()
    root=a.output.resolve(); cfg=json.loads((root/'experiment_config.json').read_text()); cases=scenarios(cfg['test_start'],cfg['scenarios'])
    for name,digest in cfg['source_sha256'].items():
        path=ROOT/'backend'/'pixel_drift'/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest, f'Source changed: {name}'
    old=read(root/'raw_results.csv'); groups={}
    for r in old: groups.setdefault((r['kind'],r['model'],r['train_seed'],r['checkpoint']),[]).append(r)
    verified=[]
    for (kind,name,seed,checkpoint),expected in groups.items():
        folder=ROOT/'backend'/'models' if kind=='legacy' else root/'checkpoints'
        agent=None if kind=='baseline' else load_policy(name,folder,checkpoint)
        actual=evaluate(name,int(seed) if seed else '',checkpoint,agent,cases,kind)
        assert len(actual)==len(expected)
        for got,want in zip(actual,expected):
            assert got['track_seed']==int(want['track_seed']) and got['surface']==want['surface']
            for metric in METRICS: np.testing.assert_allclose(got[metric],float(want[metric]),rtol=1e-7,atol=1e-7,err_msg=f'{kind} {name} {seed} {metric}')
        verified.extend(actual)
    for by_surface,file in [(False,'summary.csv'),(True,'surface_summary.csv')]:
        _,summary=aggregate(verified,by_surface); expected=read(root/file)
        assert len(summary)==len(expected)
        for got,want in zip(summary,expected):
            for key,value in got.items():
                if isinstance(value,(float,int)): np.testing.assert_allclose(value,float(want[key]),rtol=1e-7,atol=1e-7)
                else: assert value==want[key],key
    print(f'PASS: {len(verified)} evaluation rows and both summary tables reproduced from exact checkpoints.')
if __name__=='__main__': main()
