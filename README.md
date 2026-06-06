# CuriousRL

Curiosity-driven, goal-conditioned reinforcement learning for multi-objective
analog transistor sizing. A single Soft Actor--Critic (SAC) policy, conditioned
on a 6-dimensional preference weight vector and augmented with an Intrinsic
Curiosity Module (ICM), sizes a **3-stage capacitor-less LDO** (26 design
variables, 6 objectives, 0.18 um CMOS) and recovers the entire objective
trade-off front with one reusable policy.

This bundle contains the code, trained models, training/evaluation logs, and
result artifacts needed to reproduce the experiments.

--------------------------------------------------------------------------------
## Headline result (final 80k policies, seed 1, 500 preference vectors)

| Model  | Hit rate          | Hypervolume |
|--------|-------------------|-------------|
| ICM    | 500/500 (100%)    | 1.2375      |
| no-ICM | 436/500 (87.2%)   | 0.4471      |

Same architecture, training budget, and evaluation set; the only difference is
the intrinsic-curiosity bonus.

--------------------------------------------------------------------------------
## Folder layout

```
CuriousRL/
├── README.md
├── ngspice/                 SPICE simulation back-end
│   ├── ldo3_intf.py           NGSpice interface (writes netlist, runs sim, returns metrics)
│   ├── ldo3_moo_env.py        Gym environment: params, bounds, 6 objectives, feasibility
│   └── models_292p.txt        BSIM transistor model card
├── icm/                     Intrinsic Curiosity Module
│   ├── icm.py                 forward + inverse dynamics models
│   └── icm_norm.py            normalized curiosity wrapper (eta = 0.035)
├── training_scripts/        resumable, seed-namespaced trainers
│   ├── train_icm.py           ICM-augmented SAC
│   └── train_no_icm_rs.py     identical SAC, no curiosity (ablation)
├── transcripts/             per-seed training/evaluation logs
│   ├── icm/                   icm_seed{0,1,2}_evals.csv, _rewardcurve.{csv,npy}
│   └── no_icm/                no_icm_seed{0,1,2}_evals.csv, _rewardcurve.{csv,npy}
├── reward_curves/           the two-panel reward figure + plotting script
│   ├── exp1_reward_curves.pdf / .png
│   └── plot_rewards.py
├── hypervolume/             HV calculation + large-N deployment evaluations
│   ├── compute_hv.py          standalone HV calculator (clip 1.2 reported / 1.0 fair)
│   ├── eval_big.py            resumable N-preference evaluator (computes hit rate + HV)
│   ├── icm_seed1_500pt_*      feasible objective rows (.npy) + summary (.json)
│   ├── no_icm_seed1_500pt_*
│   ├── icm_seed0_500pt_*
│   └── no_icm_seed0_100pt_*
├── models/                  trained policies (replay buffers excluded; weights only)
│   ├── icm/                   icm_seed{0,1,2}_{best,final80k}.zip, _icm.pt
│   └── no_icm/                no_icm_seed{0,1,2}_{best,final80k}.zip
└── nsga/                    NSGA-II baseline (NOT used in the paper, see note)
    ├── nsga.py, nsga_ms.py
    ├── nsga_seed{0,1,2}_front.npy
    └── nsga_summary.csv
```

--------------------------------------------------------------------------------
## Naming convention

In raw filenames, `sl` = strong-ICM agent, `ni` = no-ICM agent. In this bundle
they have been renamed to `icm` / `no_icm` for clarity.

--------------------------------------------------------------------------------
## Log formats

`*_evals.csv` (checkpoint evaluations, every 5000 steps on 32 fixed goals):
```
step, hit, feasible, hv, best_hv, no_improve
```

`*_rewardcurve.{csv,npy}` (per-episode training curve):
```
global_step, ep_idx, ep_ret_ext, ep_ret_int, ep_ret_total, valid_frac, best_scalar
```

`*_500pt_summary.json` / `*_100pt_summary.json`:
```
{ "done": N, "hits": <feasible count>, "total": N }
```
The corresponding `*_rows.npy` holds the N x 6 feasible objective vectors.

--------------------------------------------------------------------------------
## Environment / requirements

- `ngspice` on PATH
- Python: `torch`, `stable-baselines3`, `gymnasium`, `numpy`, `pymoo`,
  `matplotlib`, `pandas`
- Single-threaded is recommended for reproducibility:
  `export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`
- One candidate simulation costs ~26 ms; a deployment rollout (one preference)
  is ~1 s (30 steps).

**Note on running:** the Python modules import each other by flat name
(e.g. `from ldo3_moo_env import ...`). To run the scripts, place the `.py`
files from `ngspice/`, `icm/`, `training_scripts/`, and `hypervolume/` in a
single working directory (or add those folders to `PYTHONPATH`).

--------------------------------------------------------------------------------
## Reproducing

Train (resumable, in chunks):
```
python train_icm.py     --seed 0 --total 80000 --chunk 2500 --eval_every 5000 --patience 999 --eta 0.035
python train_no_icm_rs.py --seed 0 --total 80000 --chunk 2500 --eval_every 5000 --patience 999
```
Both keep the best-by-HV checkpoint (`*_best_model.zip`) and the final 80k
model (`*_model.zip`), and log the curve + 32-goal evals.

Deploy / large-N evaluation (resumable):
```
python eval_big.py --model icm_seed1_final80k.zip --tag icm_s1 --total 500 --chunk 200
```

Hypervolume from saved rows:
```
python compute_hv.py icm_seed1_500pt_rows.npy            # reported metric (clip 1.2)
python compute_hv.py icm_seed1_500pt_rows.npy --clip 1.0 # fair spec-box scheme
```

Reward figure:
```
python plot_rewards.py     # reads the rewardcurve files, writes exp1_reward_curves.{pdf,png}
```

--------------------------------------------------------------------------------
## Note on the NSGA-II baseline

NSGA-II results are included for completeness but are **not** part of the paper.
NSGA-II is not goal-conditioned, and it optimizes the raw objectives without the
spec-box constraint, so its fronts spread far outside the design-spec region and
its hypervolume under the reported (spec-box) metric is not directly comparable
to the goal-conditioned policies. See `nsga_summary.csv` for the raw runs.

--------------------------------------------------------------------------------
## Per-seed summary (best-of-checkpoints HV, 32 goals)

| seed | ICM   | no-ICM |
|------|-------|--------|
| 0    | 0.793 | 0.989  |
| 1    | 1.267 | 0.701  |
| 2    | 0.969 | 0.820  |
| best | 1.267 | 0.989  |
| mean | 1.010 | 0.837  |
