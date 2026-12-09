"""Pipes only: pressure along our tree vs Xu et al.'s tree, by vessel diameter
(paper figures fig_xu_comp*).
 
Comparison with Xu et al.'s model, not validation. Both trees carry the same flow
in every afferent arteriole (Xu's own value, ~3.85 nL/s, read from their file), with
no nephron model and the root at 100 mmHg, so any gap between the curves comes only
from the vessels' resistance. Our tree: KSABT seed 0, 530 µm root. Lines: median
pressure at the far end of the vessels in each diameter bin, shading 25-75 %;
arterioles left out. Open circle: 100 mmHg at the entrance of each root vessel
(at that root's diameter: ours 530 µm, Xu's 621 µm).
 
Xu's tree and pressures come from their file (equal-flow solution, root 100 mmHg):
github.com/Paddy-Xu/RenalFullSimu, data/"kirchhoff_p_in = 100.vtk". Clone that
repository inside this folder, or set the XU_TREE environment variable to the file.
 
Usage
-----
python fig_xu_comp.py      (seconds; needs pyvista)
 
Output
------
figures/fig_xu_comp_submission.png        Xu vs our tree, original lengths ("element")
figures/fig_xu_comp_fixed_submission.png  Xu vs our tree, original and corrected lengths ("piece")
 
Reference
---------
Xu P, Holstein-Rathlou N-H, Søgaard SB, Gundlach C, Sørensen CM, Erleben K,
Sosnovtseva O, Darkner S (2023) Sci Rep 13:7569.
"""
 
import os
 
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter
 
import network
import trees
from analysis import tree_pressures
from trees import VascularTree
 
XU_TREE = os.environ.get("XU_TREE", "RenalFullSimu/data/kirchhoff_p_in = 100.vtk")
P_ROOT = round(100 * network.KPA_PER_MMHG, 2)   # 100 mmHg, as in Xu's file [kPa]
MMHG = 1 / network.KPA_PER_MMHG                 # kPa -> mmHg
BINS = np.geomspace(14, 700, 16)                # diameter bin edges [µm]
 
 
def xu_vessels(path=XU_TREE):
    """Xu's tree, per vessel.
 
    Returns
    -------
    D : ndarray
        Diameter [µm].
    P : ndarray
        Pressure at the vessel's outlet [mmHg].
    is_aa : ndarray of bool
        Afferent arterioles (Strahler order 0; Xu's "HS" field is order + 1).
    q_aa : float
        Xu's flow into each afferent arteriole [nL/s] (mean; equal for all).
    """
    import pyvista as pv
    m = pv.read(path)
    P = np.asarray(m.point_data["pressure_mmhg"])
    order = np.asarray(m.point_data["HS"]) - 1
    edges = m.lines.reshape(-1, 3)[:, 1:]              # (parent point, child point)
    outlet = edges[:, 1]
    is_aa = order[outlet] == 0
    q_aa = float(np.asarray(m.cell_data["flow"])[is_aa].mean()) * 1e-6   # µm^3/s -> nL/s
    return 2 * np.asarray(m.cell_data["radius"]), P[outlet], is_aa, q_aa
 
 
def our_vessels(q_aa, rule):
    """Our tree (length rule `rule`) with flow q_aa [nL/s] in every arteriole, as plain pipes.
 
    Returns diameter [µm], outlet pressure [mmHg] and is-arteriole, per vessel.
    """
    trees.LENGTH_RULE = rule
    tree = VascularTree(seed=0, model="KSABT", d_initial=530)
    tree.grow_tree()
    aa = np.flatnonzero(tree.is_aa)
    P = tree_pressures(tree, np.full(len(aa), q_aa), P_ROOT)
    R = network.vessel_resistance(tree.diameters, tree.lengths)
    P[aa] = P[tree.parent_ids[aa]] - R[aa] * q_aa          # arteriole as a plain pipe
    return tree.diameters, P * MMHG, tree.is_aa.copy()
 
 
def binned(D, P):
    """Bin centre, median and 25-75 % of P per diameter bin (bins with < 3 vessels dropped)."""
    centre, med, lo, hi = [], [], [], []
    for a, b in zip(BINS[:-1], BINS[1:]):
        sel = (D >= a) & (D < b)
        if sel.sum() < 3:
            continue
        centre.append(np.sqrt(a * b))
        q25, q50, q75 = np.percentile(P[sel], [25, 50, 75])
        med.append(q50); lo.append(q25); hi.append(q75)
    return map(np.array, (centre, med, lo, hi))
 
 
def plot(series, filename):
    """Pressure vs diameter; series: list of ((D, P, is_aa), color, label, linestyle)."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for (D, P, aa), color, label, ls in series:
        c, m, lo, hi = binned(D[~aa], P[~aa])
        ax.fill_between(c, lo, hi, color=color, alpha=0.18, lw=0)
        ax.plot(c, m, ls, marker="o", lw=2, ms=5, color=color, label=label)
        # Start: root pressure at the entrance of the root vessel
        ax.plot([D.max(), c.max()], [P_ROOT * MMHG, m[np.argmax(c)]], ls, lw=2, color=color)
        ax.plot(D.max(), P_ROOT * MMHG, "o", ms=7, mfc="white", mew=2, color=color)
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
    ax.legend(frameon=False, loc="lower left", handlelength=4)
    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.close(fig)
    print(f"Saved {filename}")
 
 
if __name__ == "__main__":
    *theirs, q_xu = xu_vessels()
    ours_old = our_vessels(q_xu, "element")
    ours_new = our_vessels(q_xu, "piece")
    print(f"Xu's arteriole flow: {q_xu:.2f} nL/s")
    for name, (D, P, aa) in [("Xu", theirs), ("Ours, original lengths", ours_old),
                             ("Ours, corrected lengths", ours_new)]:
        print(f"{name}: arteriole end median {np.median(P[aa]):.1f} mmHg, "
              f"lowest tree vessel {P[~aa].min():.1f} mmHg")
 
    os.makedirs("figures", exist_ok=True)
    plot([(theirs, "#666666", "Xu et al. (2023)", "-"),
          (ours_old, "#257de0", "This study", "-")],
         "figures/fig_xu_comp_submission.png")
    plot([(theirs, "#666666", "Xu et al. (2023)", "-"),
          (ours_old, "#257de0", "This study, original lengths", "--"),
          (ours_new, "#257de0", "This study, corrected lengths", "-")],
         "figures/fig_xu_comp_fixed_submission.png")
 