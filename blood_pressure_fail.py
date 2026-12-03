"""40 µm sweep line plus the three full-tree A-175 points (entered by hand)."""
import glob
import numpy as np
import matplotlib.pyplot as plt

# 40 µm sweep saved by osc_vs_pressure.py
summary = glob.glob("results/osc_vs_pressure/KSABT_D40_*_A175_*/summary.npz")[0]
s = np.load(summary)
share_40 = 100 * s["n_osc"] / s["swing"].shape[1]

# Full tree (D 530 µm, seed 0, A-175, 500 s settle + 1800 s record), from the knowledge doc
full_p = [13.33, 16.9, 21.0]
full_share = [0.9, 9.5, 40.2]

fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.plot(s["p_roots"], share_40, "-o", lw=2, ms=6, color="#257de0",
        label=f"40 µm tree", clip_on=False)
ax.plot(full_p, full_share, "-o", lw=2, ms=6, color="#f47230",
        label="Full tree", clip_on=False)
ax.axvline(16.9, color="#666666", lw=1, ls="--")
ax.text(16.9, 102, "normal rat\nblood pressure", ha="center", va="bottom", fontsize=8, color="#666666")
ax.set_xlabel("Pressure at the root of the tree (kPa)")
ax.set_ylabel("Nephrons oscillating (%)")
ax.set_ylim(0, 100)
ax.set_xlim(8, 21.5)
ax.grid(color="#e6e6e6", lw=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig("figures/osc_vs_pressure_40um_vs_full_A175.png", dpi=200)
print("Saved figures/osc_vs_pressure_40um_vs_full_A175.png")