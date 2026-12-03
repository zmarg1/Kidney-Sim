"""Pre-set checks on the paper-coupling (E) full-kidney run, same rules as A-150."""
from network import load_run
from trees import VascularTree
from pooled_sweep import full_kidney_pairs
from checks import UNCOUPLED, phase_group_size, group_size_k, recruitment, report

E = "results/KSABT_seed0_D530_P16.9_coupled_Tspread0.1"

run_e = load_run(E)
run_u = load_run(UNCOUPLED)
print("E (paper coupling)")
report("  timing  k_phase", *phase_group_size(run_e), rule=True)
report("  flow    k      ", *group_size_k(run_e), rule=False)
recruitment(run_u, run_e, "E")
print()

tree = VascularTree(seed=0, model="KSABT", d_initial=530)
tree.grow_tree()
u = full_kidney_pairs(run_u, tree, label="uncoupled")
print()
c = full_kidney_pairs(run_e, tree, label="E")
ratio = c["sd_close"] / c["sd_far"]
lock_ok = c["locked_close"][1] > u["locked_close"][2]
print(f"\nClose-pair test: locking {'PASS' if lock_ok else 'FAIL'}, "
      f"close/far {ratio:.2f} -> {'PASS' if ratio < 0.7 else 'FAIL'}; "
      f"overall {'PASS' if lock_ok and ratio < 0.7 else 'FAIL'}")