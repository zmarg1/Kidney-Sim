"""Where pressure is lost along the tree: ours vs Xu's, by vessel diameter.

Comparison with Xu's model, not validation. Strahler orders don't line up
(our tree has 8, Xu's 10), so here each vessel is placed by its diameter.

Root at 100 mmHg (13.33 kPa) in both.
  Xu:   Xu et al. 2023 equal-flow solution ("pressure_mmhg" in Xu's own tree
        file, the field that reproduces their Fig 3d). Every arteriole is
        given the same flow (~3.85 nL/s); pressures are calculated from that.
  Ours: the saved full-tree run at 13.33 kPa, A-175 (xu_pressure_check.py).
        Tree pressures rebuilt from each nephron's time-mean blood flow.
Each point is the pressure at the downstream end of a vessel. Arterioles
are plotted at the end of the arteriole: Xu's AA outlet, our glomerular
pressure Pg (our AA resistance sits inside the nephron model).
Vessels are grouped into diameter bins (log-spaced); line = median, band =
25th-75th percentile.

Run from the folder with xu_pressure_check.py (needs the saved run and
Xu's tree file, as that script does).
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

import network
import xu_pressure_check as xu      # sets the nephron settings and RUN explicitly
from trees import VascularTree

MMHG = 1 / network.KPA_PER_MMHG
BINS = np.geomspace(14, 700, 16)     # µm, diameter bin edges


def xu_vessels(path=xu.XU_TREE):
    """Xu's tree: diameter [µm], outlet pressure [mmHg], is-arteriole, per vessel."""
    import pyvista as pv
    m = pv.read(path)
    P = np.asarray(m.point_data["pressure_mmhg"])
    order = np.asarray(m.point_data["HS"]) - 1               # AAs = 0
    edges = m.lines.reshape(-1, 3)[:, 1:]                    # (parent point, child point)
    D = 2 * np.asarray(m.cell_data["radius"])
    outlet = edges[:, 1]
    return D, P[outlet], order[outlet] == 0


def our_vessels(Q, Pg):
    """Our tree: diameter [µm], outlet pressure [mmHg], is-arteriole, per vessel.
    Q, Pg: time-mean nephron blood flow [nL/s] and glomerular pressure [kPa]."""
    tree = VascularTree(seed=xu.SEED, model=xu.MODEL, d_initial=xu.D_INITIAL)
    tree.grow_tree()
    P = xu.tree_pressures(tree, Q, xu.RUN["p_root"])
    P[np.flatnonzero(tree.is_aa)] = Pg                       # AA outlet = glomerulus
    return tree.diameters, P * MMHG, tree.is_aa.copy()


def binned(D, P):
    """Median and 25-75% of P in each diameter bin (bins with < 3 vessels dropped)."""
    centre, med, lo, hi = [], [], [], []
    for a, b in zip(BINS[:-1], BINS[1:]):
        sel = (D >= a) & (D < b)
        if sel.sum() < 3:
            continue
        centre.append(np.sqrt(a * b))
        q25, q50, q75 = np.percentile(P[sel], [25, 50, 75])
        med.append(q50); lo.append(q25); hi.append(q75)
    return map(np.array, (centre, med, lo, hi))


def plot(ours, theirs, filename):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for (D, P, aa), color, label in [(theirs, "#666666", "Xu 2023 (equal flow, 3.85 nL/s)"),
                                     (ours, "#257de0", "Our tree (nephron model)")]:
        c, m, lo, hi = binned(D[~aa], P[~aa])
        ax.fill_between(c, lo, hi, color=color, alpha=0.18, lw=0)
        ax.plot(c, m, "-o", lw=2, ms=5, color=color, label=label)
        # End of the arteriole: one point at the arterioles' median diameter
        q25, q50, q75 = np.percentile(P[aa], [25, 50, 75])
        d_aa = np.median(D[aa])
        ax.errorbar(d_aa, q50, yerr=[[q50 - q25], [q75 - q50]], fmt="D", ms=7,
                    color=color, capsize=3)
        ax.plot([d_aa, c.min()], [q50, m[np.argmin(c)]], ":", lw=1.5, color=color)
    ax.set_xscale("log")
    ax.invert_xaxis()                                        # root on the left
    ax.set_xticks([500, 200, 100, 50, 20])
    ax.set_xticklabels(["500", "200", "100", "50", "20"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Vessel diameter (µm)   root → arteriole")
    ax.set_ylabel("Pressure (mmHg)")
    ax.set_ylim(0, 105)
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("Root 100 mmHg. Diamond = end of the afferent arteriole", fontsize=9)
    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    print(f"Saved {filename}")


if __name__ == "__main__":
    theirs = xu_vessels()

    out_dir = network.run_full_kidney(**xu.RUN)              # already finished: just returns the folder
    Q, Pg = xu.mean_nephron_quantities(network.load_run(out_dir))
    ours = our_vessels(Q, Pg)

    for name, (D, P, aa) in [("Xu", theirs), ("Ours", ours)]:
        print(f"{name}: root {D.max():.0f} µm, {aa.sum()} arterioles, "
              f"arteriole end median {np.median(P[aa]):.1f} mmHg")

    os.makedirs("figures", exist_ok=True)
    plot(ours, theirs, "figures/pressure_vs_diameter_ours_vs_xu.png")