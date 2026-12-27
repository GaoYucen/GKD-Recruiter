"""Rebuild the archived benchmark from SNAP. No coordinates or IDs in the split files."""
import dataclasses
import gzip
import hashlib
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

import build_snap_benchmark as b
import build_shared_gowalla as shared

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / 'paper'
INPUTS = json.loads((META / 'inputs.json').read_text())
DATA = ROOT / 'data' / 'paper'
SCALES = (3000, 5000)


def digest(path):
    with (gzip.open if path.suffix == '.gz' else open)(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def validate(n):
    out = DATA / str(n) / 'env_params'
    bad = [name for name, expected in INPUTS[str(n)].items()
           if not (out/name).exists() or digest(out/name) != expected]
    if bad:
        raise ValueError(f'{n}: input mismatch {bad}. Run python scripts/prepare_paper.py')


def main():
    cfg = b.load_config(ROOT/'configs/data_gowalla.yaml')
    cfg = dataclasses.replace(cfg, raw_dir=str(ROOT/cfg.raw_dir))
    edge_path, checkin_path = b.locate_raw(cfg)
    for path, key in [(edge_path, 'edges'), (checkin_path, 'totalCheckins')]:
        if digest(path) != INPUTS['source_sha256'][key]:
            raise ValueError(f'{path.name}: unexpected decompressed SHA256')
    edges = b.read_edges(edge_path)
    ids = np.unique(edges.to_numpy().ravel())
    train, _ = b.temporal_split(b.read_checkins(checkin_path), cfg.temporal_train_ratio)
    full = ids[np.load(META/'split5000.npz')['nodes']]
    tasks = b.choose_tasks(train, set(full), cfg)
    basis = shared.compute_global_basis(train, full, tasks, cfg)
    print('Normalization:', *basis, flush=True)
    for n in SCALES:
        split = np.load(META/f'split{n}.npz')
        nodes = ids[split['nodes']]
        idx = split['workers']
        selected = edges[edges.src.isin(nodes) & edges.dst.isin(nodes)]
        graph = nx.from_pandas_edgelist(selected, 'src', 'dst')
        local = np.searchsorted(nodes, selected.to_numpy())
        order = split['edge_order']
        pairs = local[np.lexsort((local[:,1],local[:,0]))][np.abs(order)-1]
        pairs[order<0] = pairs[order<0,::-1]
        directed = np.stack((pairs,pairs[:,::-1]),axis=1).reshape(-1,2)
        stats = b.user_statistics(train, nodes, graph)
        weights = b.directed_weights(graph, nodes, stats, cfg)
        keys = pd.MultiIndex.from_arrays(nodes[directed].T)
        w = weights.set_index(['src_user_id','dst_user_id']).weight.reindex(keys).to_numpy(np.float32)
        q,a,r,h = shared.build_task_matrices_shared(train, nodes, tasks, cfg, *basis)
        out = DATA / str(n) / 'env_params'
        out.mkdir(parents=True,exist_ok=True)
        for name, value in dict(edge_index=directed,worker_indices=idx,w_ij=w,
                                full_q_matrix=q,full_a_matrix=a,task_demands=h,
                                task_rewards=r,q_matrix=q[idx],a_matrix=a[idx]).items():
            np.savetxt(out/(name+'.txt'),value,fmt='%d' if value.dtype.kind=='i' else '%.8f')
        print('Wrote',n,flush=True)
    for n in SCALES:
        validate(n)
    print('Both datasets match the archive.')


if __name__ == '__main__':
    main()
