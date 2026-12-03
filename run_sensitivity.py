"""Sensitivity run: root pressure well above normal rat blood pressure (21 kPa).
Uncoupled, then A-150; otherwise identical to the 16.9 kPa runs.
Expect about 1.5-2 hours in total; figures are saved, no windows open."""
import matplotlib
matplotlib.use("Agg")   # no plot windows: figures are saved to file only

import nephron
from network import run_full_kidney, load_run, analyse_run, G_CELL_A150

# Settings set explicitly: the published nephron
nephron.MYO_STRENGTH = 0.0
nephron.ARTERIAL_SHARE = 0.0
P_ROOT_SENS = 21.0

for label, kwargs in (("uncoupled", dict(coupled=False)),
                      ("A-150", dict(coupled=True, g_cell=G_CELL_A150, scale=1.0,
                                     coupling_form="deviation", gamma_cutoff=1e-4))):
    out_dir = run_full_kidney(model="KSABT", seed=0, d_initial=530, p_root=P_ROOT_SENS,
                              T_spread=0.1, **kwargs)
    print(out_dir)
    analyse_run(load_run(out_dir),
                title=f"SENSITIVITY: KSABT full kidney, P_root {P_ROOT_SENS} kPa, {label}, T spread 10%",
                filename=f"figures/full_kidney_summary_P{P_ROOT_SENS:g}_{label}.png")