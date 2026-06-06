"""26-variable multi-step environment for the 3-stage LDO (high-dimensional
regime). Random sizings are ~0% feasible (3-stage stability is hard), so:
 - episodes start around a validated feasible ANCHOR (Cm1~70p region),
 - the extrinsic reward is a feasibility LADDER: infeasible states get a dense
   gradient toward feasibility (regulation error + unsaturated fraction +
   peaking excess) in [-1,0]; feasible states jump to [1,2] plus weighted-
   objective optimization.
The intrinsic curiosity reward (added by CuriosityWrapper) supplies the
exploration drive across the rugged 26-D space. Horizon is 30 (more variables
to refine than the single-stage env). Goal = weight vector over 6 objectives.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from ldo3_intf import simulate_ldo3, PNAMES

LO = np.array([4,0.3,4,0.3,6,0.3,6,0.3,6,0.3,10,0.3,4,0.3,80,0.3,6,0.3,
               5,50,50,5,0.5,1,0.5,20.], dtype=np.float32)
HI = np.array([40,1.5,40,1.5,60,1.5,60,1.5,60,1.5,120,1.5,60,1.5,600,1.0,40,1.5,
               40,300,300,90,15,25,15,300.], dtype=np.float32)
ANCHOR = np.array([10,0.6,10,0.6,20,0.6,20,0.6,20,0.6,40,0.6,10,0.6,300,0.5,20,0.5,
                   20,100,100,70,12,18,8,200.], dtype=np.float32)
OBJ_LO = np.array([0., 20., 0., 0., -80., -20.], dtype=np.float32)
OBJ_HI = np.array([400., 250., 60., 3., -30., 5.], dtype=np.float32)
OBJ_KEYS = ["dropout_mv", "qpower_uw", "loadreg_mv", "linereg_mv",
            "psrr_lf_db", "psrr_hf_db"]


def _n(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


class LDO3MooEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, horizon=30, fixed_weights=None, seed=None, start_noise=0.25):
        super().__init__()
        self.H = horizon
        self.fixed_weights = fixed_weights
        self.start_noise = start_noise
        self._rng = np.random.default_rng(seed)
        self.action_space = spaces.Box(-1.0, 1.0, (26,), dtype=np.float32)
        self.observation_space = spaces.Box(0.0, 1.0, (39,), dtype=np.float32)
        self.step_size = 0.15

    def _quality(self, m):
        if m["valid"]:
            objn = _n(np.array([m[k] for k in OBJ_KEYS]), OBJ_LO, OBJ_HI)
            s = float(self.w @ objn)
            return 1.0 + (1.0 - s), objn, s
        reg = m.get("reg_err", np.nan)
        reg_t = np.clip(reg / 0.1, 0, 1) if np.isfinite(reg) else 1.0
        unsat = 1.0 - m.get("sat_frac", 0.0)
        pk = m.get("peaking_db", np.nan)
        pk_t = np.clip(max(pk - 6.0, 0.0) / 12.0, 0, 1) if np.isfinite(pk) else 1.0
        return -(reg_t + unsat + pk_t) / 3.0, np.ones(6, np.float32), 2.0

    def _obs(self, objn):
        return np.concatenate([_n(self.p, LO, HI), objn, self.w,
                               [self.t / self.H]]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        super().reset(seed=seed)
        self.t = 0
        if self.fixed_weights is not None:
            self.w = np.asarray(self.fixed_weights, np.float32)
        else:
            we = self._rng.exponential(1.0, 6).astype(np.float32)
            self.w = we / we.sum()
        an = _n(ANCHOR, LO, HI)
        pn = np.clip(an + self._rng.uniform(-self.start_noise, self.start_noise, 26), 0, 1)
        self.p = (LO + pn.astype(np.float32) * (HI - LO))
        m = simulate_ldo3(self.p)
        q, objn, s = self._quality(m)
        self.prev_q = q
        self.best_valid = m["valid"]
        self.best_scalar = s if m["valid"] else 2.0
        self.best_p = self.p.copy(); self.best_metrics = m
        self.n_feasible = int(m["valid"])
        return self._obs(objn), {}

    def step(self, action):
        self.t += 1
        a = np.clip(np.asarray(action, np.float32), -1, 1)
        pn = _n(self.p, LO, HI) + self.step_size * a
        self.p = (LO + np.clip(pn, 0, 1) * (HI - LO)).astype(np.float32)
        m = simulate_ldo3(self.p)
        q, objn, s = self._quality(m)
        r = (q - self.prev_q) - 0.01
        self.prev_q = q
        if m["valid"]:
            self.n_feasible += 1
            if s < self.best_scalar:
                self.best_scalar = s; self.best_p = self.p.copy()
                self.best_metrics = m; self.best_valid = True
        truncated = self.t >= self.H
        if truncated:
            r += q
        info = {"valid": m["valid"], "best_valid": self.best_valid,
                "best_scalar": self.best_scalar, "best_metrics": self.best_metrics,
                "n_feasible": self.n_feasible, "weights": self.w}
        return self._obs(objn), float(r), False, truncated, info
