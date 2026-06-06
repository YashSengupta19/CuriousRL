import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS = [0, 1, 2]
GRID = np.linspace(0, 80000, 400)
SMOOTH = 75  # rolling window in episodes


def load(prefix):
    """Return {metric: (mean, std)} aligned on GRID, averaged over seeds."""
    series = {"ext": [], "int": [], "total": []}
    for s in SEEDS:
        d = np.load(f"ldo3_curve_{prefix}_s{s}.npy")
        df = pd.DataFrame({"step": d[:, 0], "ext": d[:, 2],
                           "int": d[:, 3], "total": d[:, 4]}).sort_values("step")
        for m in series:
            sm = df[m].rolling(SMOOTH, min_periods=1, center=True).mean().values
            series[m].append(np.interp(GRID, df["step"].values, sm))
    return {m: (np.vstack(v).mean(0), np.vstack(v).std(0)) for m, v in series.items()}


icm = load("sl")
nicm = load("ni")

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))

# ---- Panel A: ICM total / extrinsic / intrinsic ----
compA = {"total": ("#1f77b4", "Total"),
         "ext":   ("#2ca02c", "Extrinsic"),
         "int":   ("#ff7f0e", "Intrinsic")}
for m, (c, lab) in compA.items():
    mu, sd = icm[m]
    ax1.fill_between(GRID, mu - sd, mu + sd, color=c, alpha=0.16, linewidth=0)
    ax1.plot(GRID, mu, color=c, lw=2.2, label=lab)
ax1.axhline(0, color="k", lw=0.6, alpha=0.5)
ax1.set_title("ICM reward components\n(mean $\\pm$ 1 std over 3 seeds)")
ax1.set_xlabel("Training steps"); ax1.set_ylabel("Episode return")
ax1.legend(frameon=False); ax1.grid(alpha=0.3)

# ---- Panel B: total reward, ICM vs no-ICM ----
for res, c, lab in [(icm, "#1f77b4", "ICM"), (nicm, "#d62728", "no-ICM")]:
    mu, sd = res["total"]
    ax2.fill_between(GRID, mu - sd, mu + sd, color=c, alpha=0.16, linewidth=0)
    ax2.plot(GRID, mu, color=c, lw=2.2, label=lab)
ax2.axhline(0, color="k", lw=0.6, alpha=0.5)
ax2.set_title("Total reward: ICM vs no-ICM\n(mean $\\pm$ 1 std over 3 seeds)")
ax2.set_xlabel("Training steps"); ax2.set_ylabel("Episode return")
ax2.legend(frameon=False); ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/exp1_reward_curves.pdf")
plt.savefig("/mnt/user-data/outputs/exp1_reward_curves.png", dpi=150)
print("saved pdf+png")
