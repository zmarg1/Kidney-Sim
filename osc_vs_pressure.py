"""Share of nephrons oscillating vs pressure at the root of the tree.

Clearer version of Postnov et al. 2016, Fig 11 (middle right). They show each
nephron's tubular pressure range at each root pressure; here we count how many
nephrons oscillate and draw one line per coupling setting.

Paper setup: one KSABT tree, D_initial 40 µm, D_stop 22 µm, root pressure
~8-16.5 kPa in ~0.5 kPa steps. Not stated in the paper (our choices, below):
seed, settle time, recording length, sampling, coupling.

Oscillation rule (project rule, as in network.oscillation_stats /
analyse_run): a nephron oscillates if its tubular pressure Pt swings by more
than THRESHOLD = 0.05 kPa (max - min) over the recording.

Each (pressure, coupling) run goes through network.run_full_kidney, so it is
saved in chunks and resumes after an interruption. All settings are in the
folder name, and a folder made with different settings is refused.

Run:  python osc_vs_pressure.py      (from the folder with trees.py, network.py, nephron.py)
"""

import os
import json
import time

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import trees
import nephron
import network

# ---------------------------------------------------------------------------
# Settings: all set here, explicitly, so the model never changes silently.
# ---------------------------------------------------------------------------
MODEL = "KSABT"
D_INITIAL = 40          # µm. Paper: 40. Full tree: 530.
D_STOP = 22             # µm. Paper: 22 (also our trees.py default).
SEED = 0                # not stated in the paper
P_ROOTS = np.round(np.arange(8.0, 16.51, 0.5), 2)   # kPa, paper's range and step
COUPLINGS = ["A175"]    # one line per entry: "uncoupled" and/or "A175"

T_SPREAD = 0.1          # relative SD of each nephron's TGF delay (project default)
T_SETTLE = 1000.0       # s discarded before recording (not stated in the paper)
T_RECORD = 600.0        # s recorded (~16 TGF cycles of ~36 s)
DT_SAVE = 1.0           # s between saved samples
CHUNK = 300.0           # s per saved chunk
THRESHOLD = 0.05        # kPa, oscillation rule (see above)

# Nephron: the paper's (no myogenic response, no arterial share).
MYO_STRENGTH = 0.0
ARTERIAL_SHARE = 0.0
# Vessels: our correction to the paper (network.py: Pries formula is relative
# viscosity, times rat plasma 1.33 cP, Viscor et al. 2003). Paper = 1.0.
PLASMA_VISCOSITY = 1.33

# Coupling settings (network.py). A175: AA length constant 175 µm, calibrated
# to Holstein-Rathlou 1987 on 1 Dec 2026 (change from the paper's G_CELL).
COUPLING_SETTINGS = {
    "uncoupled": dict(coupled=False),
    "A175": dict(coupled=True, g_cell=network.G_CELL_A175, scale=1.0,
                 coupling_form="deviation", gamma_cutoff=1e-4),
}

# Apply the settings to the model modules
nephron.MYO_STRENGTH = MYO_STRENGTH
nephron.ARTERIAL_SHARE = ARTERIAL_SHARE
network.PLASMA_VISCOSITY = PLASMA_VISCOSITY
trees.D_STOP = D_STOP
# run_full_kidney caches the coupling matrix under a name without D_STOP or
# viscosity, so only allow the values that cache was built with.
if D_STOP != 22:
    raise ValueError("The coupling cache name in network.py does not include D_STOP; "
                     "add it there before changing D_STOP.")

OUT_ROOT = os.path.join("results", "osc_vs_pressure")


def settings_dict(coupling):
    """Everything that changes the answer, for the folder name and the check file."""
    return {"model": MODEL, "d_initial": D_INITIAL, "d_stop": D_STOP, "seed": SEED,
            "coupling": coupling, "T_spread": T_SPREAD, "t_settle": T_SETTLE,
            "t_record": T_RECORD, "dt_save": DT_SAVE, "myo": MYO_STRENGTH,
            "art": ARTERIAL_SHARE, "visc": PLASMA_VISCOSITY}


def sweep_folder(coupling):
    """Folder for one line; refuses to reuse a folder made with other settings."""
    s = settings_dict(coupling)
    name = (f"{s['model']}_D{s['d_initial']:g}_Dstop{s['d_stop']:g}_seed{s['seed']}_"
            f"{coupling}_visc{s['visc']:g}_myo{s['myo']:g}_art{s['art']:g}_"
            f"Tspread{s['T_spread']:g}_settle{s['t_settle']:g}_rec{s['t_record']:g}")
    folder = os.path.join(OUT_ROOT, name)
    os.makedirs(folder, exist_ok=True)
    check = os.path.join(folder, "settings.json")
    if os.path.exists(check):
        with open(check) as f:
            saved = json.load(f)
        if saved != s:
            raise RuntimeError(f"{folder} was made with {saved}, not {s}")
    else:
        with open(check, "w") as f:
            json.dump(s, f, indent=2)
    return folder


def run_line(coupling):
    """Run every root pressure for one coupling setting. Returns a dict with,
    per pressure: number of nephrons oscillating, and per nephron: Pt swing
    and mean arterial pressure Pa."""
    folder = sweep_folder(coupling)
    summary_file = os.path.join(folder, "summary.npz")
    swings, pa_means = [], []

    for p_root in tqdm(P_ROOTS, desc=coupling, unit="pressure"):
        out_dir = os.path.join(folder, f"P{p_root:.2f}")
        network.run_full_kidney(model=MODEL, seed=SEED, d_initial=D_INITIAL, p_root=p_root,
                                T_spread=T_SPREAD, t_settle=T_SETTLE, t_record=T_RECORD,
                                chunk=CHUNK, dt_save=DT_SAVE, out_dir=out_dir,
                                **COUPLING_SETTINGS[coupling])
        run = network.load_run(out_dir)
        swing, _, _ = network.oscillation_stats(run, threshold=THRESHOLD)
        swings.append(swing)
        pa_means.append(run["Pa"].mean(axis=0))

    swings, pa_means = np.array(swings), np.array(pa_means)
    n_osc = (swings > THRESHOLD).sum(axis=1)
    np.savez(summary_file, p_roots=P_ROOTS, swing=swings, pa_mean=pa_means, n_osc=n_osc)
    return {"swing": swings, "pa_mean": pa_means, "n_osc": n_osc, "n": swings.shape[1]}


LINE_STYLE = {   # fixed colour per coupling, so a colour never changes meaning
    "A175": dict(color="#257de0", label="Coupled (A-175)"),
    "uncoupled": dict(color="#f47230", label="Uncoupled"),
}


def plot(results, filename):
    """One line per coupling: % of nephrons oscillating vs root pressure."""
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for coupling, res in results.items():
        share = 100 * res["n_osc"] / res["n"]
        style = LINE_STYLE[coupling]
        ax.plot(P_ROOTS, share, "-o", lw=2, ms=6, color=style["color"],
                label=style["label"], clip_on=False)
    n = next(iter(results.values()))["n"]
    ax.set_xlabel("Pressure at the root of the tree (kPa)")
    ax.set_ylabel(f"Nephrons oscillating (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(P_ROOTS[0], P_ROOTS[-1])
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    #ax.set_title(f"{MODEL} tree, {D_INITIAL:g} µm root, {n} nephrons", fontsize=10,
    #             color="#191919")
    if len(results) > 1:
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    print(f"Saved {filename}")


if __name__ == "__main__":
    start = time.time()
    results = {c: run_line(c) for c in COUPLINGS}

    for coupling, res in results.items():
        print(f"\n{coupling}: {res['n']} nephrons")
        print(" P_root  mean Pa   oscillating")
        for p, pa, k in zip(P_ROOTS, res["pa_mean"].mean(axis=1), res["n_osc"]):
            print(f"  {p:5.1f}   {pa:6.2f}   {k:3d} / {res['n']}")

    os.makedirs("figures", exist_ok=True)
    tag = "+".join(COUPLINGS)
    plot(results, f"figures/osc_vs_pressure_{MODEL}_D{D_INITIAL:g}_seed{SEED}_{tag}.png")
    print(f"Total time {time.time() - start:.0f} s")