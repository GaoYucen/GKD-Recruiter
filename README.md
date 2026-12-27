# GKD-Recruiter (ICML 2026)

Official code and reproduction package for **[GKD-Recruiter: Jointly Modeling Social and Task Heterogeneity for Spatial Crowdsourcing via Graph Knowledge Distillation](https://proceedings.mlr.press/v306/gao26ai.html)** (ICML 2026, PMLR 306, pp. 33826–33840).

GKD-Recruiter is a task-aware worker recruitment framework for Spatial Crowdsourcing (SC) that jointly models directional social influence and worker–task affinity to maximize Effective Task Satisfaction (ETS) under worker capacity constraints.

## Key Components

- **Influential GAT (IGAT)**: captures directional social influence conditioned on edge propagation probabilities.
- **Worker–Task Heterogeneous Modeling (RGCN + Correlation Layer)**: encodes worker–task affinity and intra-type similarities.
- **Graph Knowledge Distillation**: fuses social and task views via a gated teacher–student mutual-learning objective.
- **Candidate-Aware Dueling Q-Network**: selects worker–task seed pairs sequentially under capacity constraints using a dynamic residual-aware candidate shortlist.

## Reproducing the Main Results (Figure 3)

This repository reconstructs the **main ETS curves (Figure 3)** across two Gowalla graphs (`|V| = 3,000` and `5,000`), nine methods, and five budgets (`K ∈ {25, 50, 75, 100, 150}`), and additionally evaluates the saved GKD-Recruiter weights via independent rollout inference.

### Environment & Quick Start

Use Python 3.12 from the repository root (tested on CPU execution; allow several GB of RAM and disk space for local Gowalla data preparation):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-paper.txt
python -m unittest discover -s tests
python reproduce.py
```

On first run, `reproduce.py` automatically downloads the two [Stanford SNAP Gowalla files](https://snap.stanford.edu/data/loc-gowalla.html) if they are not already present. For offline execution, place `loc-gowalla_edges.txt.gz` and `loc-gowalla_totalCheckins.txt.gz` (or their uncompressed `.txt` counterparts) under `data/raw/gowalla/`. The script verifies decompressed SHA-256 digests and rebuilds all 18 environment files locally (you can also run `python scripts/prepare_paper.py` directly).

### Outputs

- `reports/paper/results.csv`: per-setting computed ETS, reference value, absolute error, tolerance, and pass flag (exits nonzero if any check fails).
- `reports/paper/ets.png`: reconstructed 90-point ETS curves across both scales (the 10 independent weight-inference rows are reported separately in `results.csv`).

| Stage | Methods | Rows | Description |
|---|---|---:|---|
| `selection` | `DegGreedy`, `NDD`, `FastSelector`, `ComGreedy`, `CELF`, `TSIM` | 60 | Run selection and propagation evaluation directly on the rebuilt environments (`abs_err < 1e-10`). |
| `rescore` | `GKD-Recruiter`, `MAIM`, `DQNSelector` | 30 | Re-evaluate the saved seed selections on the rebuilt environments (`abs_err < 1e-10` for GKD; `<= 5.01e-7` for 6-decimal baseline references). |
| `inference` | `GKD-Recruiter` | 10 | Load the distilled embeddings and Q-network weights, run fresh rollout selection, and report ETS (`abs_err <= 0.004`, max observed `0.003588`). |

## Experimental Setup

| Setting | Configuration |
|---|---|
| Graphs & Splits | Gowalla subgraphs with `\|V\| = 3,000` (300 candidate workers) and `\|V\| = 5,000` (500 candidate workers), 100 shared tasks, per-user 90% temporal split, and shared normalization computed on the 5K graph. |
| Constraints | Budgets `K ∈ {25, 50, 75, 100, 150}`, maximum workload `U_max = 2` distinct tasks per worker. |
| GKD-Recruiter | Candidate-aware dueling selector, dynamic shortlist `128 → 32`, `m = 5`, residual threshold `0.005`; 1 propagation simulation per decision step and 10 evaluation simulations (seed 42). |
| Baselines | Evaluation world `4000`. `CELF` (`CELF-ETS`) and `TSIM` (`TSIM-lite`, factor `2`) use decision world `2000` and global preselection of `256` pairs from per-worker top-5 candidates (`scripts/paper_candidates.py` provides deterministic tie-breaking). |
| ETS Metric | Per-trial capped task satisfaction `min(realized_quality / demand, 1)` averaged across trials and tasks. |

## Training & Custom Benchmarks

To build custom datasets, train the representation and RL selector from scratch, or run custom benchmark configurations (see `configs/custom_benchmark_example.yaml`):

```bash
pip install -r requirements.txt

# 1. Download SNAP data and build benchmark inputs
python scripts/download_snap_data.py --dataset gowalla
python scripts/build_snap_benchmark.py --config configs/data_gowalla.yaml
python scripts/export_processed_to_gkd_inputs.py \
    --processed-dir data/processed/gowalla_v3000_seed42 \
    --output-root data/experiments/gowalla_v3000_seed42

# 2. Train representation model (IGAT + RGCN + Correlation + Distillation)
python scripts/train_representation.py \
    --model-input-dir data/experiments/gowalla_v3000_seed42/model_inputs \
    --pretrain-dir data/experiments/gowalla_v3000_seed42/pretrain

# 3. Train seed selector
python scripts/train_gkd.py \
    --env-dir data/experiments/gowalla_v3000_seed42/env_params \
    --pretrain-dir data/experiments/gowalla_v3000_seed42/pretrain \
    --checkpoint-dir checkpoints/gkd_v3000

# 4. Run custom paired benchmark
python scripts/run_paired_policy_benchmark.py --config configs/custom_benchmark_example.yaml
```

For multi-scale shared-normalization dataset construction, see `scripts/build_shared_gowalla.py`.

## Repository Structure

```text
GKD-Recruiter/
├── reproduce.py                      # Single-command reproduction of Figure 3
├── requirements-paper.txt            # Pinned dependencies for reproduction
├── requirements.txt                  # General dependencies for training/custom runs
├── configs/
│   ├── data_gowalla.yaml             # SNAP data preprocessing config
│   └── custom_benchmark_example.yaml # Example config for custom benchmark runs
├── paper/
│   ├── inputs.json                   # SHA-256 checksums of raw and rebuilt inputs
│   ├── split{3000,5000}.npz          # Subgraph node ranks, worker indices, edge order
│   ├── weights{3000,5000}.npz        # Distilled embeddings and selector weights
│   ├── selections.json               # Saved RL evaluation trajectories
│   └── reference.csv                 # 90-point Figure 3 reference grid
├── models/                           # IGAT, RGCN, Correlation, Distillation, Q-networks, ETS evaluator
├── baselines/                        # DegGreedy, NDD, FastSelector, ComGreedy, CELF, TSIM, MAIM, DQNSelector
├── scripts/                          # Data prep, training, inference, reproduction, plotting
└── tests/
    └── test_paper.py                 # Integrity checks for reproduction assets and tie-breaking
```

## Citation

If you find this repository helpful, please cite our ICML 2026 paper:

```bibtex
@inproceedings{gao2026gkdrecruiter,
  title     = {GKD-Recruiter: Jointly Modeling Social and Task Heterogeneity for Spatial Crowdsourcing via Graph Knowledge Distillation},
  author    = {Gao, Yucen and Yu, Zhemeng and Li, Zhuoran and Guo, Jianxiong and Gao, Xiaofeng},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  pages     = {33826--33840},
  year      = {2026}
}
```

For the Gowalla dataset, please also cite Eunjoon Cho, Seth A. Myers, and Jure Leskovec, *Friendship and Mobility: User Movement in Location-Based Social Networks*, KDD 2011.

## License

This repository is released under the [MIT License](LICENSE). The Gowalla source data remain subject to SNAP's original terms of use.
