"""Pre-set checks, sensitivity run (21 kPa, root pressure well above normal rat
blood pressure). Same rules as the 16.9 kPa runs: timing measure above its own
95th-percentile chance level; close-pair locking intervals not overlapping
(A-150 vs uncoupled); sister locking vs Holstein-Rathlou (73-95%) only if
there are at least about 30 oscillating sister pairs, otherwise a count."""
from network import load_run
from trees import VascularTree
from pooled_sweep import full_kidney_pairs, wilson
from checks import phase_group_size, group_size_k, recruitment, report

U = "results/KSABT_seed0_D530_P21_uncoupled_Tspread0.1"
C = "results/KSABT_seed0_D530_P21_coupled-deviation-g0.0163-s1-c0.0001_Tspread0.1"

run_u, run_c = load_run(U), load_run(C)
for label, run in (("Uncoupled 21 kPa", run_u), ("A-150 21 kPa", run_c)):
    print(label)
    report("  timing  k_phase", *phase_group_size(run), rule=(label.startswith("A-150")))
    report("  flow    k      ", *group_size_k(run), rule=False)
recruitment(run_u, run_c, "A-150 21 kPa")
print()

tree = VascularTree(seed=0, model="KSABT", d_initial=530)
tree.grow_tree()
u = full_kidney_pairs(run_u, tree, label="uncoupled 21 kPa")
print()
c = full_kidney_pairs(run_c, tree, label="A-150 21 kPa")

print("\nClose-pair locking: "
      f"{'PASS' if c['locked_close'][1] > u['locked_close'][2] else 'FAIL'} (intervals must not overlap)")
hr = wilson(29, 33)
for label, s in (("uncoupled", u), ("A-150", c)):
    n, lk = s["n_sister"], s["locked_sister"]
    if n >= 30:
        overlap = lk[1] <= hr[2] and lk[2] >= hr[1]
        print(f"Sisters, {label}: n={n}, {lk[0]:.1f}% [{lk[1]:.1f}-{lk[2]:.1f}] vs HR [{hr[1]:.1f}-{hr[2]:.1f}] "
              f"-> {'overlaps' if overlap else 'no overlap'}; sister/far {s['sd_sister'] / s['sd_far']:.2f} (HR 0.31)")
    else:
        print(f"Sisters, {label}: n={n}, too few to test (count only)")