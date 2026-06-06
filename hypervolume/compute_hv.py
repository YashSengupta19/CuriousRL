"""
Standalone hypervolume (HV) calculator for CuriousRL.

Loads a set of feasible objective vectors (shape N x 6) and computes the
hypervolume of their non-dominated set under the design-spec normalization
used throughout the paper.

Objectives (all minimized), in column order:
    [dropout_mv, qpower_uw, loadreg_mv, linereg_mv, psrr_lf_db, psrr_hf_db]

Normalization: each objective is mapped to [0, clip] by fixed lower/upper
bounds (OBJ_LO / OBJ_HI, identical to ldo3_moo_env), then HV is computed on
the non-dominated subset with reference point 1.1 in every dimension.

    clip = 1.2  -> the metric reported in the paper / training logs
    clip = 1.0  -> "fair" spec-box scheme (caps anything worse than spec at
                   the spec boundary; used when comparing against methods
                   whose fronts spread outside the spec box, e.g. NSGA-II)

Usage:
    python compute_hv.py rows.npy                 # clip 1.2 (reported)
    python compute_hv.py rows.npy --clip 1.0      # fair spec-box scheme

Requires: numpy, pymoo
"""
import argparse
import numpy as np
from pymoo.indicators.hv import HV

# Must match ldo3_moo_env.OBJ_LO / OBJ_HI
OBJ_LO = np.array([0, 20, 0, 0, -80, -20], dtype=float)
OBJ_HI = np.array([400, 250, 60, 3, -30, 5], dtype=float)
REF = np.ones(6) * 1.1


def nondominated(F):
    F = np.asarray(F, float)
    keep = np.ones(len(F), bool)
    for i in range(len(F)):
        if keep[i]:
            keep[np.all(F <= F[i], 1) & np.any(F < F[i], 1)] = False
    return F[keep]


def hypervolume(rows, clip=1.2):
    rows = np.asarray(rows, float)
    if len(rows) == 0:
        return 0.0
    norm = np.clip((rows - OBJ_LO) / (OBJ_HI - OBJ_LO), 0.0, clip)
    return float(HV(ref_point=REF)(nondominated(norm)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", help="path to an N x 6 .npy of feasible objective vectors")
    ap.add_argument("--clip", type=float, default=1.2,
                    help="normalized clip bound (1.2 = reported metric, 1.0 = fair spec-box)")
    a = ap.parse_args()
    F = np.load(a.rows)
    print(f"{a.rows}: n={len(F)}  HV(clip={a.clip}) = {hypervolume(F, a.clip):.4f}")
