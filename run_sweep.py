"""Coupling sweep, CALIBRATION (rule set 1 Dec, before running; see knowledge doc).
Length constants 175, 200, 250 µm, deviation form (A), full kidney at 21 kPa,
otherwise identical to the A-150 21 kPa run.
Change from Postnov 2016: g_cell (leak conductance) is set from a measured-range
length constant, not the paper's G_CELL; same conversion as A-150
(g_cell_for_length_constant, averaged over the five 100 µm pooled-sweep trees,
seeds 0-4). Source for the range: 150 µm Steinhausen 1997, 325 µm Wagner 1997.
Resumable: rerun the script and each run continues from its checkpoint."""
import json, os
import matplotlib
matplotlib.use("Agg")                      # no plot windows blocking the run
import numpy as np
from tqdm import tqdm
import nephron
import network
from network import run_full_kidney, g_cell_for_length_constant, G_CELL_A150
from trees import VascularTree

# --- Model settings, set explicitly (paper nephron) ---
nephron.MYO_STRENGTH = 0.0
nephron.ARTERIAL_SHARE = 0.0

TARGETS = (175.0, 200.0, 250.0)            # µm, pre-set
P_ROOT_SENS = 21.0                          # kPa, same as the sensitivity run
SEEDS, D_SMALL = range(5), 100              # pooled-sweep trees used for A-150
G_FILE = "results/sweep_g_cells.json"


def g_cells_for_targets():
    """Average g_cell over the five small trees for 150 µm (sanity check) and each target."""
    if os.path.exists(G_FILE):
        with open(G_FILE) as f:
            return {float(k): v for k, v in json.load(f).items()}
    per_target = {lam: [] for lam in (150.0,) + TARGETS}
    for seed in tqdm(SEEDS, desc="g_cell on small trees"):
        tree = VascularTree(seed=seed, model="KSABT", d_initial=D_SMALL)
        tree.grow_tree()
        for lam in per_target:
            g, cable, table = g_cell_for_length_constant(tree, lam)
            apparent = [a for _, a in table]
            if not min(apparent) <= lam <= max(apparent):
                raise RuntimeError(f"seed {seed}: {lam} µm outside fitted range {apparent}")
            per_target[lam].append(g)
    g_cells = {lam: float(np.mean(v)) for lam, v in per_target.items()}
    for lam, v in per_target.items():
        print(f"{lam:5.0f} µm: g_cell {g_cells[lam]:.4f} (range {min(v):.4f}-{max(v):.4f})")
    # Sanity check: 150 µm must reproduce the frozen A-150 value
    if abs(g_cells[150.0] - G_CELL_A150) > 0.0005:
        raise RuntimeError(f"150 µm gives {g_cells[150.0]:.4f}, not {G_CELL_A150}: conversion changed")
    os.makedirs("results", exist_ok=True)
    with open(G_FILE, "w") as f:
        json.dump(g_cells, f, indent=2)
    return g_cells


if __name__ == "__main__":
    g_cells = g_cells_for_targets()
    for lam in tqdm(TARGETS, desc="sweep runs"):
        g = round(g_cells[lam], 4)
        tqdm.write(f"\n=== {lam:.0f} µm: g_cell {g} ===")
        folder = run_full_kidney(model="KSABT", seed=0, d_initial=530, p_root=P_ROOT_SENS,
                                 coupled=True, T_spread=0.1, g_cell=g, scale=1.0,
                                 coupling_form="deviation", gamma_cutoff=1e-4)
        tqdm.write(f"done: {folder}")