import nephron
from network import run_full_kidney, load_run, analyse_run

assert nephron.MYO_STRENGTH == 0 and nephron.ARTERIAL_SHARE == 0, "not the paper nephron"
out_dir = run_full_kidney(coupled=False, T_spread=0.1)
run = load_run(out_dir)
analyse_run(run, title="KSABT full kidney, seed 0, P_root 16.9 kPa, uncoupled, T spread 10%",
            filename="figures/full_kidney_summary_KSABT_uncoupled_Tspread0.1.png")