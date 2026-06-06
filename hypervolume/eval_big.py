import warnings; warnings.filterwarnings("ignore")
import numpy as np, os, json, argparse, time
from stable_baselines3 import SAC
from ldo3_moo_env import LDO3MooEnv, OBJ_KEYS, OBJ_LO, OBJ_HI
from pymoo.indicators.hv import HV


def nd(F):
    F = np.asarray(F, float); k = np.ones(len(F), bool)
    for i in range(len(F)):
        if k[i]:
            k[np.all(F <= F[i], 1) & np.any(F < F[i], 1)] = False
    return F[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--total", type=int, default=500)
    ap.add_argument("--chunk", type=int, default=220)
    ap.add_argument("--seed", type=int, default=777)
    a = ap.parse_args()
    st_p, rows_p = f"{a.tag}_evalbig_state.json", f"{a.tag}_evalbig_rows.npy"

    # full deterministic sequence of weight vectors (identical for every model)
    rng = np.random.default_rng(a.seed)
    W = rng.exponential(1, (a.total, 6)); W = (W / W.sum(1, keepdims=True)).astype(np.float32)

    if os.path.exists(st_p):
        st = json.load(open(st_p)); done, hits = st["done"], st["hits"]
        rows = list(np.load(rows_p)) if os.path.exists(rows_p) and done > 0 else []
    else:
        done, hits, rows = 0, 0, []

    if done >= a.total:
        print(f"[{a.tag}] already complete: {done}/{a.total}")
    else:
        m = SAC.load(a.model)
        ev = LDO3MooEnv(horizon=30)
        end = min(done + a.chunk, a.total)
        t0 = time.time()
        for i in range(done, end):
            ev.fixed_weights = W[i]
            o, _ = ev.reset(); d = False; info = {}
            while not d:
                act, _ = m.predict(o, deterministic=True)
                o, r, term, trunc, info = ev.step(act); d = term or trunc
            if info.get("best_valid"):
                hits += 1
                rows.append([info["best_metrics"][k] for k in OBJ_KEYS])
        done = end
        np.save(rows_p, np.array(rows, float) if rows else np.zeros((0, 6)))
        json.dump({"done": done, "hits": hits, "total": a.total}, open(st_p, "w"))
        print(f"[{a.tag}] ->{done}/{a.total} in {time.time()-t0:.0f}s | hits so far={hits}")

    if done >= a.total:
        raw = np.load(rows_p)
        hv = 0.0
        if len(raw):
            norm = np.clip((raw - OBJ_LO) / (OBJ_HI - OBJ_LO), 0, 1.2)
            hv = float(HV(ref_point=np.ones(6) * 1.1)(nd(norm)))
        print(f"[{a.tag}] FINAL: hit={hits}/{a.total}  feasible={len(raw)}  HV={hv:.4f}")


if __name__ == "__main__":
    main()
