"""Pipes only: our tree vs Xu's tree, both carrying Xu's flow, by vessel diameter.

Comparison with Xu's model, not validation. Same flow in every afferent
arteriole of both trees (Xu's own value, ~3.85 nL/s, read from Xu's file),
no nephron model, root at 100 mmHg. Any gap between the lines is then due
only to the vessels' resistance. Tree vessels only: arterioles are left
off the plot (as plain pipes they lose ~4 mmHg in both trees).
The open circle at the left is 100 mmHg at the entrance of each root vessel
(at that root's diameter: ours 530 µm, Xu's 621 µm); the other points are
pressures at the far end of the vessels in each diameter bin.
Steady state, takes seconds; no saved run needed.

Run from the folder with xu_pressure_check.py and pressure_vs_diameter.py.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

import network
import xu_pressure_check as xu
from trees import VascularTree
from pressure_vs_diameter import xu_vessels, binned, MMHG


def our_pipes(q_aa):
    """Our tree with flow q_aa [nL/s] in every AA and no nephrons:
    diameter [µm], outlet pressure [mmHg], is-arteriole, per vessel."""
    tree = VascularTree(seed=xu.SEED, model=xu.MODEL, d_initial=xu.D_INITIAL)
    tree.grow_tree()
    aa = np.flatnonzero(tree.is_aa)
    P = xu.tree_pressures(tree, np.full(len(aa), q_aa), xu.RUN["p_root"])
    R = network.vessel_resistance(tree.diameters, tree.lengths)
    P[aa] = P[tree.parent_ids[aa]] - R[aa] * q_aa          # AA as a plain pipe
    return tree.diameters, P * MMHG, tree.is_aa.copy()


def plot(ours, theirs, q_aa, filename):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for (D, P, aa), color, label in [(theirs, "#666666", "Xu's tree"),
                                     (ours, "#257de0", "Our tree")]:
        c, m, lo, hi = binned(D[~aa], P[~aa])
        ax.fill_between(c, lo, hi, color=color, alpha=0.18, lw=0)
        ax.plot(c, m, "-o", lw=2, ms=5, color=color, label=label)
        # Start: 100 mmHg at the entrance of the root vessel (at the root's diameter)
        ax.plot([D.max(), c.max()], [xu.RUN["p_root"] * MMHG, m[np.argmax(c)]],
                "-", lw=2, color=color)
        ax.plot(D.max(), xu.RUN["p_root"] * MMHG, "o", ms=7, mfc="white", mew=2, color=color)
    ax.axhline(0, color="#191919", lw=0.8)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xticks([500, 200, 100, 50, 20])
    ax.set_xticklabels(["500", "200", "100", "50", "20"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Vessel diameter (µm)")
    ax.set_ylabel("Pressure (mmHg)")
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    print(f"Saved {filename}")


if __name__ == "__main__":
    _, q_xu, _ = xu.xu_reference()                         # Xu's AA flow, from their file
    theirs = xu_vessels()
    ours = our_pipes(q_xu)
    for name, (D, P, aa) in [("Xu", theirs), ("Ours", ours)]:
        print(f"{name}: arteriole end median {np.median(P[aa]):.1f} mmHg, "
              f"lowest tree vessel {P[~aa].min():.1f} mmHg")
    os.makedirs("figures", exist_ok=True)
    plot(ours, theirs, q_xu, "figures/pipes_only_ours_vs_xu.png")