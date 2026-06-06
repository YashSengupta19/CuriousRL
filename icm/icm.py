"""Intrinsic Curiosity Module (ICM) as a generic Gymnasium wrapper.

Design choice for one-shot sizing: the "next state" is the observation that
carries the *achieved* performance metrics, so the ICM forward model learns to
predict performance from a sizing, and its prediction error rewards sizings
whose outcome the agent cannot yet predict. This drives coverage of the
objective space (better Pareto-front diversity) rather than just novelty for
its own sake. The wrapper is circuit-agnostic: it only sees obs/action
dimensions, so the same code is reused for the OTA and the larger circuit.
"""
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym


class _ICM(nn.Module):
    def __init__(self, obs_dim, act_dim, feat=64, hidden=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, feat))
        self.fwd = nn.Sequential(nn.Linear(feat + act_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, feat))
        self.inv = nn.Sequential(nn.Linear(2 * feat, hidden), nn.ReLU(),
                                 nn.Linear(hidden, act_dim))

    def forward(self, o, a, o2):
        f, f2 = self.enc(o), self.enc(o2)
        pred_f2 = self.fwd(torch.cat([f, a], -1))
        pred_a = self.inv(torch.cat([f, f2], -1))
        return f2, pred_f2, pred_a


class CuriosityWrapper(gym.Wrapper):
    """Adds an ICM intrinsic bonus to the extrinsic reward and trains the ICM
    online. eta scales the bonus; beta balances forward/inverse losses."""

    def __init__(self, env, eta=0.15, lr=1e-3, beta=0.2):
        super().__init__(env)
        od = env.observation_space.shape[0]
        ad = env.action_space.shape[0]
        self.icm = _ICM(od, ad)
        self.opt = torch.optim.Adam(self.icm.parameters(), lr=lr)
        self.eta, self.beta = eta, beta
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
        intr = self.eta * float(fwd_err.detach())
        loss = self.beta * fwd_err + (1.0 - self.beta) * inv_err
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self._last = o2
        info = dict(info); info["r_ext"] = float(r); info["r_int"] = intr
        return o2, r + intr, term, trunc, info
