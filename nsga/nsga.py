import argparse, warnings, time
warnings.filterwarnings("ignore")
import numpy as np
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.sampling.lhs import LHS
from pymoo.optimize import minimize
from pymoo.indicators.hv import HV
from ldo3_intf import simulate_ldo3
from ldo3_moo_env import LO, HI, OBJ_KEYS, OBJ_LO, OBJ_HI

cnt = {"n": 0, "feas": 0}


def nd(F):
    F = np.asarray(F, float); k = np.ones(len(F), bool)
    for i in range(len(F)):
        if k[i]:
            k[np.all(F <= F[i], 1) & np.any(F < F[i], 1)] = False
    return F[k]


class LDO3Problem(ElementwiseProblem):
    def __init__(self):
        super().__init__(n_var=26, n_obj=6, n_ieq_constr=1,
                         xl=LO.astype(float), xu=HI.astype(float))

    def _evaluate(self, x, out, *a, **k):
        cnt["n"] += 1
        m = simulate_ldo3(x)
        if not m["valid"]:
            out["F"] = [1e3] * 6; out["G"] = [1.0]; return
        cnt["feas"] += 1
        out["F"] = [float(m[kk]) for kk in OBJ_KEYS]; out["G"] = [-1.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=40)
    ap.add_argument("--gen", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    res = minimize(LDO3Problem(), NSGA2(pop_size=a.pop, sampling=LHS()),
                   ("n_gen", a.gen), seed=a.seed, verbose=False)
    F = res.F if res.F is not None else np.empty((0, 6))
    np.save("nsga_ldo3_front.npy", F)
    hv = 0.0
    if len(F):
        norm = np.clip((np.asarray(F) - OBJ_LO) / (OBJ_HI - OBJ_LO), 0, 1.2)
        hv = float(HV(ref_point=np.ones(6) * 1.1)(nd(norm)))
    feas_rate = 100.0 * cnt["feas"] / max(cnt["n"], 1)
    print(f"NSGA-II pop={a.pop} gen={a.gen}: {cnt['n']} sims, "
          f"{cnt['feas']} feasible evals ({feas_rate:.0f}% feasibility), "
          f"front points={len(F)}, HV={hv:.4f}, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
