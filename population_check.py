"""Population-level autoregulation check (re-centred myogenic run).
Pools all nephrons' (inlet pressure, flow) snapshots from each pressure's saved
end state, takes the median flow per inlet-pressure bin, and fits the
regulation index. Single snapshots are noisy for oscillating nephrons; binning
across ~28,000 nephrons averages that out.

Pre-registered target 4: index <= 0.35 over the re-centred plateau
(55-125 mmHg inlet)."""

import numpy as np
from trees import VascularTree
from network import NephronNetwork, nephron_outputs, KPA_PER_MMHG

out_dir = "results/autoregulation_myo_inlet080_art053"
pressures = [60, 80, 100, 120, 140, 160, 180]
BAND = (55, 125)                                       # mmHg at the nephron inlet


def index(x, y):
    """Slope of ln(y) vs ln(x): 0 = perfect regulation, 1 = none."""
    return np.polyfit(np.log(x), np.log(y), 1)[0]


# --- Whole kidney against root pressure ---
rows = [np.load(f"{out_dir}/P{m}.npz") for m in pressures]
p = np.array(pressures, dtype=float)
rbf = np.array([float(r["rbf"]) for r in rows])
for lo, hi in ((100, 160), (110, 160)):
    m = (p >= lo) & (p <= hi)
    print(f"Root-pressure index {lo}-{hi} mmHg ({m.sum()} points): {index(p[m], rbf[m]):.2f}")

# --- Population against each nephron's own inlet pressure ---
tree = VascularTree(seed=0, model="KSABT", d_initial=530)
tree.grow_tree()
net = NephronNetwork(tree, gamma=None, seed=0, T_spread=0.1)

inlet, flow = [], []
for r in rows:
    Pt, rr, Pa, F_filt, F_eff = nephron_outputs(net, r["y_end"])
    inlet.append(Pa / KPA_PER_MMHG)
    flow.append((F_eff + F_filt) * 60)                 # nL/min
inlet, flow = np.concatenate(inlet), np.concatenate(flow)

edges = np.arange(20, 171, 5)
centres, medians = [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (inlet >= lo) & (inlet < hi)
    if m.sum() >= 50:
        centres.append((lo + hi) / 2)
        medians.append(np.median(flow[m]))
centres, medians = np.array(centres), np.array(medians)

band = (centres >= BAND[0]) & (centres <= BAND[1])
print(f"Population index vs inlet pressure ({BAND[0]}-{BAND[1]} mmHg, {band.sum()} bins): "
      f"{index(centres[band], medians[band]):.2f} (target <= 0.35; isolated nephron 0.16-0.20)")
print("Median flow by inlet pressure:",
      ", ".join(f"{c:.0f}: {q:.0f}" for c, q in zip(centres, medians)), "nL/min")