"""Long strong-ICM run (eta=0.035) to test whether sustained curiosity
eventually turns over and lets extrinsic reward take over. Resumable in
sub-chunks; every `eval_every` steps it runs a deployment evaluation
(hit-rate / #feasible / front HV), saves the BEST model so far (by HV), and
stops early if HV fails to improve for `patience` consecutive evals.

Checkpoints: ldo3_sl_{model,buffer,icm,best_model}, ldo3_sl_state.json,
reward curve ldo3_curve_sl.{npy,csv}, eval history ldo3_sl_evals.csv.
"""
import argparse, warnings, time, csv, os, json
warnings.filterwarnings("ignore")
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from ldo3_moo_env import LDO3MooEnv, OBJ_KEYS, OBJ_LO, OBJ_HI
from icm_norm import NormCuriosityWrapper
from pymoo.indicators.hv import HV

HDR = ["global_step", "ep_idx", "ep_ret_ext", "ep_ret_int",
       "ep_ret_total", "valid_frac", "best_scalar"]


def nd(F):
    F = np.asarray(F, float); k = np.ones(len(F), bool)
    for i in range(len(F)):
        if k[i]:
            k[np.all(F <= F[i], 1) & np.any(F < F[i], 1)] = False
    return F[k]


class Logger(BaseCallback):
    def __init__(self, csv_p, npy_p, existing, flush_every=20):
        super().__init__()
        self.csv_p, self.npy_p, self.flush_every = csv_p, npy_p, flush_every
        self.records = [list(r) for r in existing]
        self._e = self._i = self._t = 0.0
        self._v = self._n = 0

    def _on_step(self):
        for i, info in enumerate(self.locals["infos"]):
            r = float(self.locals["rewards"][i])
            self._e += float(info.get("r_ext", r))
            self._i += float(info.get("r_int", 0.0))
            self._t += r
            self._v += int(bool(info.get("valid", False)))
            self._n += 1
            if self.locals["dones"][i]:
                self.records.append([int(self.num_timesteps), len(self.records),
                                     self._e, self._i, self._t,
                                     self._v / max(self._n, 1),
                                     float(info.get("best_scalar", np.nan))])
                self._e = self._i = self._t = 0.0
                self._v = self._n = 0
                if len(self.records) % self.flush_every == 0:
                    self._flush()
        return True

    def _flush(self):
        np.save(self.npy_p, np.array(self.records, float))
        with open(self.csv_p, "w", newline="") as f:
            w = csv.writer(f); w.writerow(HDR); w.writerows(self.records)

    def _on_training_end(self):
        self._flush()


def deploy_eval(model, weights=32):
    rng = np.random.default_rng(777)
    ev = LDO3MooEnv(horizon=30)
    hits, raw = 0, []
    for _ in range(weights):
        we = rng.exponential(1, 6); we /= we.sum()
        ev.fixed_weights = we.astype(np.float32)
        o, _ = ev.reset(); d = False; info = {}
        while not d:
            act, _ = model.predict(o, deterministic=True)
            o, r, term, trunc, info = ev.step(act); d = term or trunc
        if info.get("best_valid"):
            hits += 1
            raw.append([info["best_metrics"][k] for k in OBJ_KEYS])
    raw = np.array(raw)
    hv = 0.0
    if len(raw):
        norm = np.clip((raw - OBJ_LO) / (OBJ_HI - OBJ_LO), 0, 1.2)
        hv = float(HV(ref_point=np.ones(6) * 1.1)(nd(norm)))
    return hits, len(raw), hv, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=50000)
    ap.add_argument("--chunk", type=int, default=2500)
    ap.add_argument("--eval_every", type=int, default=5000)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--eta", type=float, default=0.035)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    P = f"ldo3_sl_s{a.seed}"
    state_p, model_p, buf_p, icm_p, best_p = (f"{P}_state.json", f"{P}_model.zip",
                                              f"{P}_buffer.pkl", f"{P}_icm.pt",
                                              f"{P}_best_model.zip")
    csv_p, npy_p, ev_p = f"ldo3_curve_sl_s{a.seed}.csv", f"ldo3_curve_sl_s{a.seed}.npy", f"{P}_evals.csv"

    base = LDO3MooEnv(horizon=30, seed=a.seed)
    env = NormCuriosityWrapper(base, eta=a.eta)
    if os.path.exists(state_p):
        st = json.load(open(state_p))
        if st.get("stopped"):
            print(f"[stopped] training already early-stopped at step {st['done']}; "
                  f"best HV={st['best_hv']:.4f} @ step {st['best_step']}")
            return
        done = int(st["done"]); best_hv = st["best_hv"]; best_step = st["best_step"]
        no_imp = st["no_improve"]
        model = SAC.load(model_p, env=env)
        model.load_replay_buffer(buf_p)
        ck = torch.load(icm_p)
        env.icm.load_state_dict(ck["icm"]); env.opt.load_state_dict(ck["opt"])
        env.rs.n, env.rs.mean, env.rs.M2 = ck["rs_n"], ck["rs_mean"], ck["rs_M2"]
        existing = np.load(npy_p).tolist() if os.path.exists(npy_p) else []
        print(f"[resume] done={done}/{a.total} best_hv={best_hv:.4f}@{best_step} no_improve={no_imp}")
    else:
        done, best_hv, best_step, no_imp = 0, -1.0, 0, 0
        model = SAC("MlpPolicy", env, verbose=0, seed=a.seed, learning_rate=3e-4,
                    batch_size=256, buffer_size=120000, learning_starts=600,
                    tau=0.005, gamma=0.98, train_freq=1, gradient_steps=1,
                    ent_coef="auto", policy_kwargs=dict(net_arch=[256, 256]))
        existing = []
        with open(ev_p, "w", newline="") as f:
            csv.writer(f).writerow(["step", "hit", "feasible", "hv", "best_hv", "no_improve"])
        print(f"[fresh] total={a.total} eta={a.eta} eval_every={a.eval_every} patience={a.patience}")

    this = min(a.chunk, a.total - done)
    if this > 0:
        lg = Logger(csv_p, npy_p, existing)
        t0 = time.time()
        model.learn(total_timesteps=this, reset_num_timesteps=(done == 0),
                    callback=lg, log_interval=100000)
        model.save(model_p); model.save_replay_buffer(buf_p)
        torch.save({"icm": env.icm.state_dict(), "opt": env.opt.state_dict(),
                    "rs_n": env.rs.n, "rs_mean": env.rs.mean, "rs_M2": env.rs.M2}, icm_p)
        done += this
        rec = np.array(lg.records, float)
        rint = rec[-20:, 3].mean(); rext = rec[-20:, 2].mean()
        print(f"[chunk] ->{done}/{a.total} in {time.time()-t0:.0f}s | recent ep int={rint:.3f} ext={rext:.3f}")

    # evaluate on an eval boundary or at the very end
    did_eval = False
    if done % a.eval_every == 0 or done >= a.total:
        hit, feas, hv, _ = deploy_eval(model)
        did_eval = True
        improved = hv > best_hv + 1e-6
        if improved:
            best_hv, best_step, no_imp = hv, done, 0
            model.save(best_p)
        else:
            no_imp += 1
        with open(ev_p, "a", newline="") as f:
            csv.writer(f).writerow([done, hit, feas, f"{hv:.6f}", f"{best_hv:.6f}", no_imp])
        tag = "NEW BEST" if improved else f"no improvement ({no_imp}/{a.patience})"
        print(f"[eval @ {done}] hit={hit}/32 feasible={feas} HV={hv:.4f} | best={best_hv:.4f}@{best_step} | {tag}")

    stopped = did_eval and no_imp >= a.patience
    if stopped:
        print(f"[EARLY STOP] HV did not improve for {a.patience} evals. "
              f"Best model = step {best_step}, HV={best_hv:.4f} (saved {best_p}).")
    if done >= a.total and not stopped:
        print(f"[DONE] reached {a.total}. Best model = step {best_step}, HV={best_hv:.4f}.")
    json.dump({"done": done, "total": a.total, "best_hv": best_hv,
               "best_step": best_step, "no_improve": no_imp, "stopped": bool(stopped)},
              open(state_p, "w"))


if __name__ == "__main__":
    main()
