"""ICM with a normalized intrinsic reward. The raw forward-model prediction
error lives in the ICM feature space and is tiny/arbitrary in scale, so a fixed
eta leaves curiosity at ~2% of the extrinsic signal. Following standard practice
(Burda et al., 'Large-Scale Study of Curiosity'), we normalize the intrinsic
reward by a running standard deviation of the forward error, so the bonus is
scale-stable and eta directly controls its magnitude relative to the extrinsic
reward. Reuses the ICM network from icm.py; only the reward shaping changes.
"""
import numpy as np
import torch
import gymnasium as gym
from icm import _ICM


class _RunStd:
    """Streaming (Welford) mean/variance of a scalar stream."""
    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.M2 = 0.0

    def update(self, x):
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.M2 += d * (x - self.mean)

    @property
    def std(self):
        return (self.M2 / self.n) ** 0.5 if self.n > 1 else 1.0


class NormCuriosityWrapper(gym.Wrapper):
    """ICM intrinsic bonus normalized by a running std of the forward error.
    intrinsic = eta * fwd_err / (running_std(fwd_err) + eps), after a short
    warmup during which only the running stats are accumulated."""

    def __init__(self, env, eta=0.02, lr=1e-3, beta=0.2, warmup=64):
        super().__init__(env)
        od = env.observation_space.shape[0]
        ad = env.action_space.shape[0]
        self.icm = _ICM(od, ad)
        self.opt = torch.optim.Adam(self.icm.parameters(), lr=lr)
        self.eta, self.beta, self.warmup = eta, beta, warmup
        self.rs = _RunStd()
        self.alo = env.action_space.low.astype(np.float32)
        self.ahi = env.action_space.high.astype(np.float32)
        self._last = None

    def reset(self, **kw):
        o, i = self.env.reset(**kw)
        self._last = o
        return o, i

    def step(self, action):
        o2, r, term, trunc, info = self.env.step(action)
        s = torch.as_tensor(self._last, dtype=torch.float32).unsqueeze(0)
        s2 = torch.as_tensor(o2, dtype=torch.float32).unsqueeze(0)
        an = 2.0 * (np.asarray(action, np.float32) - self.alo) / \
            (self.ahi - self.alo + 1e-9) - 1.0
        at = torch.as_tensor(an, dtype=torch.float32).unsqueeze(0)
        f2, pf2, pa = self.icm(s, at, s2)
        fwd_err = ((pf2 - f2.detach()) ** 2).mean()
        inv_err = ((pa - at) ** 2).mean()
        fe = float(fwd_err.detach())
        self.rs.update(fe)
        if self.rs.n <= self.warmup:
            intr = 0.0
        else:
            intr = self.eta * fe / (self.rs.std + 1e-8)
        loss = self.beta * fwd_err + (1.0 - self.beta) * inv_err
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self._last = o2
        info = dict(info)
        info["r_ext"] = float(r)
        info["r_int"] = float(intr)
        return o2, r + float(intr), term, trunc, info
