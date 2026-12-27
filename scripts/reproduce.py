"""Reconstruct the ICML ETS curves and separately test the saved GKD selector."""
import csv
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from paper_candidates import top_five
from prepare_paper import ROOT, DATA, META, validate, SCALES

sys.path.insert(0, str(ROOT))
from baselines.extended_baselines import run_extended_baseline
from models.evaluate import GKDEvaluator, LiveEdgeWorldCache
from scripts.run_gkd_inference import load_graph, rollout_gkd

BUDGETS = (25, 50, 75, 100, 150)
BASELINES = {'DegGreedy': 'DegGreedy', 'NDD': 'NDD', 'FastSelector': 'FastSelector',
             'ComGreedy': 'ComGreedy', 'CELF': 'CELF-ETS', 'TSIM': 'TSIM-lite'}
POLICIES = ('GKD-Recruiter', 'MAIM', 'DQNSelector')
OUT = ROOT/'reports'/'paper'


def environment(d):
    graph = load_graph(d)
    def load(name, dtype=float):
        return np.loadtxt(d/(name+'.txt'), dtype=dtype)
    q,a,fq,fa = [load(key) for key in ('q_matrix','a_matrix','full_q_matrix','full_a_matrix')]
    wi = load('worker_indices',int)
    ev = GKDEvaluator(graph,q,a,load('task_demands'),wi,10,fq,fa,42)
    # Same edge order and random draws as GKDEvaluator._sample_live_edge_world.
    edges = np.array([(u,v) for u in graph for v in graph.successors(u)])
    weights = np.array([graph[u][v]['weight'] for u,v in edges])
    cache = LiveEdgeWorldCache()
    for world in (2000,4000):
        for t in range(q.shape[1]):
            rng = np.random.default_rng(ev._stable_seed(42,world,t))
            live = {}
            for u,v in edges[rng.random(len(edges)) < weights*fa[edges[:,1],t]]:
                live.setdefault(int(u),set()).add(int(v))
            cache.put(t,world,live)
    return (graph,q,a,fq,fa,wi),ev,cache


def check_selection(pairs,k,workers):
    if (len(pairs)!=k or len(set(map(tuple,pairs)))!=k or
        max(Counter(u for u,_ in pairs).values())>2 or
        any(u not in workers or not 0<=t<100 for u,t in pairs)):
        raise ValueError(f'Invalid selection at K={k}')


def run_scale(n, actions):
    d = DATA/str(n)/'env_params'
    args,ev,cache = environment(d)
    workers = set(args[-1])
    pool = top_five(args[1], args[2], args[-1])
    def score(pairs,world=2000):
        return ev.evaluate_with_worlds(pairs,[world],cache=cache)['Effective_Task_Satisfaction']
    for k in BUDGETS:
        for method,impl in BASELINES.items():
            sel = run_extended_baseline(impl,*args,k,5,2,42,evaluate_fn=score,
                                        celf_limit=256,tsim_factor=2,fast_alpha=0.5,candidate_pool=pool)
            check_selection(sel.seed_pairs,k,workers)
            yield n,method,k,'selection',score(sel.seed_pairs,4000)
        for method in POLICIES:
            pairs = actions[f'{n}/{method}/{k}']
            check_selection(pairs,k,workers)
            ets = (ev.evaluate(pairs,seed=42)['Effective_Task_Satisfaction']
                   if method=='GKD-Recruiter' else score(pairs,4000))
            yield n,method,k,'rescore',ets
    print(f'{n}: testing GKD weights independently',flush=True)
    with tempfile.TemporaryDirectory() as temp, np.load(META/f'weights{n}.npz') as npz:
        path = Path(temp)
        for label,kind in [('workers','worker'),('tasks','task')]:
            torch.save(torch.from_numpy(npz[label]),path/f'distilled_{kind}_embeds.pt')
        torch.save({key[2:]:torch.from_numpy(npz[key]) for key in npz if key.startswith('q.')},
                   path/'selector.pt')
        for k in BUDGETS:
            r = rollout_gkd(d,path,path/'selector.pt',k,5,2,10,42,
                            q_network='candidate_aware_dueling',dynamic_candidates=True,
                            wide_candidate_size=128,shortlist_size=32,residual_threshold=.005)
            check_selection(r['seed_pairs'],k,workers)
            yield n,'GKD-Recruiter',k,'inference',r['ets']


def main():
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        raise RuntimeError('Use CUDA_VISIBLE_DEVICES="" for CPU reproduction.')
    for n in SCALES:
        validate(n)
    actions = json.loads((META/'selections.json').read_text())
    # Run the selection/evaluation code before reading any reference scores.
    actual = [row for n in SCALES for row in run_scale(n,actions)]
    with open(META/'reference.csv') as f:
        refs = {(int(r['nodes']),r['method'],int(r['budget'])):float(r['ets'])
                for r in csv.DictReader(f)}
    if len(refs)!=90 or len(actual)!=100:
        raise ValueError('Incomplete grid')
    OUT.mkdir(parents=True,exist_ok=True)
    failed = 0
    with open(OUT/'results.csv','w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['nodes','method','budget','stage','computed','reference','absolute_error','tolerance','pass'])
        for n,name,k,stage,val in actual:
            ref = refs[n,name,k]
            tol = 0.004 if stage=='inference' else (5.01e-7 if name in ('MAIM','DQNSelector') else 1e-10)
            err = abs(val-ref)
            ok = err<=tol
            writer.writerow([n,name,k,stage,val,ref,err,tol,ok])
            if not ok:
                failed+=1
                print('MISMATCH',n,name,k,stage,val,ref)
    print('See reports/paper/results.csv for every value, tolerance and deviation.')
    if failed:
        raise SystemExit(f'{failed} comparisons outside tolerance')
    print('90 curve values checked. 10 independent inference values within 0.004.')


if __name__=='__main__':
    main()
