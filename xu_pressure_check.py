"""Third check (comparison with Xu's model, not validation): pressure along the tree vs Xu et al. 2023, Sci Rep 13:7569, Fig 3d.
 
Xu's tree, 100 mmHg at the root: mean pressure at the outlet of each vessel, by
Strahler order, from ~55 mmHg at the end of the afferent arterioles (order 0)
to ~100 mmHg at the root (order 10). Values computed from Xu's own tree file
(see XU_TREE); the bars are mean +/- SD, as in Fig 3d.
 
What we compare (all time-means over the recording):
  order 0  = glomerular pressure Pg (the end of the afferent arteriole)
  order >= 1 = pressure at the downstream end of each tree vessel of that order
Strahler ordering as Xu (Methods, "Strahler ordering"): AAs are 0; a parent
takes j + 1 if two or more daughters have the highest order j, otherwise j.
 
Tree pressures are rebuilt from each nephron's mean blood flow: the tree is
linear, so mean pressure = root pressure minus R * mean flow along the path.
(Vessel compliance only moves blood back and forth, so it averages out.)
Code check: rebuilt pressure at each AA's branch point must match the saved
mean Pa within 0.01 kPa.
"""
import os, json
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
 
import nephron
import network
from trees import VascularTree
 
# --- Settings, set explicitly (never rely on file defaults) ---
nephron.MYO_STRENGTH = 0.0       # paper nephron, myogenic off
nephron.MYO_SENSE = "inlet"
nephron.MYO_COMBINE = "add"
nephron.ARTERIAL_SHARE = 0.0
SEED, D_INITIAL, MODEL = 0, 530, "KSABT"
P_ROOT = 100 * network.KPA_PER_MMHG     # 13.33 kPa, Xu's 100 mmHg
RUN = dict(model=MODEL, seed=SEED, d_initial=D_INITIAL, p_root=round(P_ROOT, 2),
           coupled=True, g_cell=network.G_CELL_A175, scale=1.0,       # A-175, frozen 1 Dec
           coupling_form="deviation", gamma_cutoff=1e-4, T_spread=0.1,
           t_settle=500.0, t_record=1800.0, chunk=300.0, dt_save=1.0)
TIME_STEP = 10          # use every 10th saved second for Pg and flows (as analyse_run)
 
# Xu 2023 Fig 3d, computed from Xu's own tree file (not read by eye):
# github.com/Paddy-Xu/RenalFullSimu, data/"kirchhoff_p_in = 100.vtk" (the tree of
# Xu 2023, root at 100 mmHg). Point array "pressure_mmhg" = Xu 2023's equal-flow
# solution (min ~32 mmHg, as their Fig 3c); "HS" = Strahler order + 1 (AAs = 1).
# Bars in Fig 3d are mean +/- SD; this reproduces them (order 0: 53.9 +/- 6.2).
XU_TREE = os.environ.get("XU_TREE", "RenalFullSimu/data/kirchhoff_p_in = 100.vtk")   # RenalFullSimu cloned inside Kidney-Sim
 
 
def xu_reference(path=XU_TREE):
    """Xu 2023 pressure by Strahler order, {order: (mean, mean - SD, mean + SD)} [mmHg],
    Xu's flow into each afferent arteriole [nL/s] (equal for all, ~3.85),
    and Xu's number of AAs."""
    import pyvista as pv
    m = pv.read(path)
    P = np.asarray(m.point_data["pressure_mmhg"])
    order = np.asarray(m.point_data["HS"]) - 1
    ref = {int(k): (P[order == k].mean(), P[order == k].mean() - P[order == k].std(),
                    P[order == k].mean() + P[order == k].std()) for k in np.unique(order)}
    # Each edge is a line (parent point, child point); AA edges end in an order-0 point
    edges = m.lines.reshape(-1, 3)[:, 1:]
    aa_edge = order[edges[:, 1]] == 0
    q_aa = float(np.asarray(m.cell_data["flow"])[aa_edge].mean()) * 1e-6   # µm^3/s -> nL/s
    return ref, q_aa, int(aa_edge.sum())
 
 
def strahler(tree):
    """Strahler order per vessel (Xu 2023 Methods). Parents have lower IDs than
    their daughters (trees.py assigns IDs on creation), so go from the end."""
    n = len(tree.diameters)
    kids = [[] for _ in range(n)]
    for v in range(1, n):
        kids[tree.parent_ids[v]].append(v)
    order = np.zeros(n, dtype=int)
    for v in range(n - 1, -1, -1):
        if tree.is_aa[v] or not kids[v]:
            continue
        o = [order[c] for c in kids[v]]
        j = max(o)
        order[v] = j + 1 if o.count(j) >= 2 else j
    return order
 
 
def mean_nephron_quantities(run):
    """Time-mean blood flow into each nephron, (Pa - Pg) / Ra, and mean Pg."""
    idx = np.arange(0, len(run["t"]), TIME_STEP)
    Q = np.zeros(run["Pa"].shape[1]); Pg_sum = np.zeros_like(Q)
    for i in tqdm(idx, desc="nephron flows"):
        Pa, Pt, r = (run[k][i].astype(float) for k in ("Pa", "Pt", "r"))
        Ra = nephron.afferent_resistance(r)
        Pg = nephron.glomerular_pressure(nephron.efferent_protein(Pt, Ra, Pa), Pt)
        Q += (Pa - Pg) / Ra
        Pg_sum += Pg
    return Q / len(idx), Pg_sum / len(idx)
 
 
def tree_pressures(tree, Q_nephron, p_root):
    """Mean pressure at the downstream end of every non-AA vessel."""
    n = len(tree.diameters)
    flow = np.zeros(n)
    flow[np.flatnonzero(tree.is_aa)] = Q_nephron       # nephrons in AA-ID order (as NephronNetwork)
    for v in range(n - 1, 0, -1):                      # add each vessel's flow to its parent
        flow[tree.parent_ids[v]] += flow[v]
    R = network.vessel_resistance(tree.diameters, tree.lengths)
    P = np.full(n, np.nan)
    for v in range(n):
        if tree.is_aa[v]:
            continue                                   # AA resistance is inside the nephron (Ra)
        upstream = p_root if tree.parent_ids[v] == -1 else P[tree.parent_ids[v]]
        P[v] = upstream - R[v] * flow[v]
    return P
 
 
def equal_flow_by_order(tree, order, q_aa, p_root):
    """Pipes-only comparison: our tree with Xu's equal flow q_aa in every AA and no
    nephron model (Xu 2023's own setup). Here the AA is a plain pipe like Xu's, so
    order 0 = pressure at its end after its own Poiseuille resistance.
    Returns {order: pressures [mmHg]}. Steady state, takes seconds."""
    aa = np.flatnonzero(tree.is_aa)
    P = tree_pressures(tree, np.full(len(aa), q_aa), p_root)
    R = network.vessel_resistance(tree.diameters, tree.lengths)
    P[aa] = P[tree.parent_ids[aa]] - R[aa] * q_aa
    mmHg = 1 / network.KPA_PER_MMHG
    return {k: P[order == k] * mmHg for k in range(order.max() + 1)}
 
 
if __name__ == "__main__":
    XU, Q_XU, N_AA_XU = xu_reference()
    mmHg = 1 / network.KPA_PER_MMHG
 
    # 0. Pipes only (seconds): our tree, Xu's equal AA flow, no nephrons
    tree = VascularTree(seed=SEED, model=MODEL, d_initial=D_INITIAL); tree.grow_tree()
    order = strahler(tree)
    pipes = equal_flow_by_order(tree, order, Q_XU, RUN["p_root"])
    print(f"0. Pipes only: our tree with Xu's {Q_XU:.2f} nL/s in every arteriole, no nephron model")
    # Median, not mean: a few very narrow AAs in our tree give huge drops at fixed flow
    print("order   n       ours median [5-95%]       Xu mean [bar]")
    for k in sorted(pipes):
        xm, lo, hi = XU[k]
        p5, p50, p95 = np.percentile(pipes[k], [5, 50, 95])
        print(f"{k:>5} {len(pipes[k]):>6}   {p50:6.1f} [{p5:6.1f} to {p95:6.1f}]   "
              f"{xm:5.1f} [{lo:.1f}-{hi:.1f}]")
    print("   (Below 0 = our pipes would need more than 100 mmHg to carry Xu's flow there.)")
    print(f"   Total flow: ours {Q_XU * tree.is_aa.sum() * network.NL_PER_S_TO_ML_PER_MIN:.2f} ml/min "
          f"({tree.is_aa.sum()} AAs), Xu {Q_XU * N_AA_XU * network.NL_PER_S_TO_ML_PER_MIN:.2f} ml/min ({N_AA_XU} AAs)\n")
 
    # 1. The run (resumable; folder name carries every setting)
    out_dir = network.run_full_kidney(**RUN)
    run = network.load_run(out_dir)
 
    # 2. Rebuild mean pressures
    Q, Pg = mean_nephron_quantities(run)
    P = tree_pressures(tree, Q, RUN["p_root"])
    aa = np.flatnonzero(tree.is_aa)
 
    # 3. Code check: rebuilt branch-point pressure vs saved mean Pa
    err = np.abs(P[tree.parent_ids[aa]] - run["Pa"].mean(axis=0)).max()
    print(f"Code check: max |rebuilt - saved Pa| = {err:.4f} kPa -> {'OK' if err < 0.01 else 'FAILED'}")
 
    # 4. Mean and SD per order [mmHg]
    ours = {0: Pg * mmHg}
    for k in range(1, order.max() + 1):
        sel = (~tree.is_aa) & (order == k)
        ours[k] = P[sel] * mmHg
    print(f"\nOur tree: highest Strahler order {order.max()} (Xu: 10)")
    print("order   n       ours mean (SD)   Xu mean [bar]    inside bar?")
    results = {}
    for k in sorted(ours):
        m, s = ours[k].mean(), ours[k].std()
        xm, lo, hi = XU[k]
        inside = bool(lo <= m <= hi)
        results[k] = dict(n=int(len(ours[k])), mean=float(m), sd=float(s), xu=[float(x) for x in XU[k]], inside=inside)
        print(f"{k:>5} {len(ours[k]):>6}   {m:6.1f} ({s:4.1f})      {xm:5.1f} [{lo:.1f}-{hi:.1f}]    {inside}")
    print(f"Mean Pa (arteriole start): {run['Pa'].mean() * mmHg:.1f} mmHg")
 
    # 5. Expectations, written before the run (comparison, not pass/fail)
    #    A: mean pressure at the end of the arteriole inside Xu's 47.7-60.1 mmHg? Expected: no (~40 or below).
    #    B: shape: how much pressure is lost at each order step, ours vs Xu's.
    print(f"\nA. End of arteriole inside Xu's mean +/- SD (47.7-60.1 mmHg): {'yes' if results[0]['inside'] else 'no'}")
    print("B. Drop per order step (mmHg):  step    ours    Xu")
    for k in sorted(results)[1:]:
        ours_drop = results[k]["mean"] - results[k - 1]["mean"]
        xu_drop = XU[k][0] - XU[k - 1][0]
        print(f"                                {k - 1}->{k}  {ours_drop:6.1f}  {xu_drop:5.1f}")
    print(f"   Root to top order: ours {RUN['p_root'] * mmHg - results[max(results)]['mean']:.1f} mmHg")
 
    # 6. Figure and saved numbers
    fig, ax = plt.subplots(figsize=(6, 4))
    xk = sorted(XU)
    ax.errorbar(xk, [XU[k][0] for k in xk],
                yerr=[[XU[k][0] - XU[k][1] for k in xk], [XU[k][2] - XU[k][0] for k in xk]],
                fmt="o", color="black", capsize=3, label="Xu 2023 Fig 3d")
    ok = sorted(results)
    ax.errorbar(np.array(ok) + 0.15, [results[k]["mean"] for k in ok], yerr=[results[k]["sd"] for k in ok],
                fmt="s", color="tab:blue", capsize=3, label="Our tree (mean ± SD)")
    ax.set_xlabel("Strahler order (0 = end of afferent arteriole)")
    ax.set_ylabel("Pressure (mmHg)")
    ax.set_title("Root 100 mmHg, A-175")
    ax.legend()
    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/xu2023_pressure_by_order.png", dpi=200)
    with open(os.path.join(out_dir, "xu2023_pressure_check.json"), "w") as f:
        json.dump({str(k): v for k, v in results.items()} | {"code_check_kPa": float(err)}, f, indent=2)
    plt.show()
 