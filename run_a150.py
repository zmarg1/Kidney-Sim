"""Full kidney, A-150 coupling, 10% delay spread (seed 0, P_root 16.9 kPa)."""
import nephron
from network import (run_full_kidney, load_run, analyse_run, G_CELL_A150)

# Settings set explicitly: the published nephron
nephron.MYO_STRENGTH = 0.0
nephron.ARTERIAL_SHARE = 0.0

out_dir = run_full_kidney(model="KSABT", seed=0, d_initial=530, p_root=16.9,
                          coupled=True, T_spread=0.1, g_cell=G_CELL_A150,
                          scale=1.0, coupling_form="deviation", gamma_cutoff=1e-4)
print(out_dir)
run = load_run(out_dir)
analyse_run(run, title="KSABT full kidney, seed 0, P_root 16.9 kPa, A-150, T spread 10%",
            filename="figures/full_kidney_summary_A150_Tspread0.1.png")