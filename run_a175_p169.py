"""A-175 full-kidney run at normal blood pressure (16.9 kPa), 1 Dec 2026.
All settings are set here explicitly (project rule 17), not taken from defaults.
Pass/fail rules: knowledge doc, "A-175 at 16.9 kPa, set before running".
Progress prints after each 300 s chunk; a checkpoint is saved after each chunk,
so rerunning this script resumes. Resuming with other settings is refused."""
import nephron
nephron.MYO_STRENGTH = 0.0     # paper nephron: myogenic response off (decision 30 Nov)
nephron.ARTERIAL_SHARE = 0.0   # paper nephron: no re-centring (decision 30 Nov)
assert nephron.OSC_WINDOW == (11.6, 13.0) and nephron.BETA == 0.67

from network import run_full_kidney, G_CELL_A175

assert G_CELL_A175 == 0.0085   # A-175, chosen by the 1 Dec sweep
EXPECTED = "KSABT_seed0_D530_P16.9_coupled-deviation-g0.0085-s1-c0.0001_Tspread0.1"
print(f"Output folder: results/{EXPECTED}")

out_dir = run_full_kidney(
    model="KSABT", seed=0, d_initial=530,
    p_root=16.9,                  # Källskog 1976, 127 mmHg (knowledge doc)
    coupled=True, g_cell=G_CELL_A175, scale=1.0,
    coupling_form="deviation", gamma_cutoff=1e-4,
    T_spread=0.1, jacobian="exact", jac_cutoff=0.0,
    t_settle=500.0, t_record=1800.0, chunk=300.0, dt_save=1.0)

assert out_dir.replace("\\", "/").endswith(EXPECTED), out_dir
print("Done:", out_dir)