"""Pair checks for the full-kidney runs (close pairs = primary pair test,
set 30 Nov before A-150 finished). Pass for A-150: close-pair locking 95%
interval entirely above the uncoupled one, and close/far ratio < 0.7.
Sisters: count only (too few pairs)."""
from network import load_run
from trees import VascularTree
from pooled_sweep import full_kidney_pairs

RUNS = {"uncoupled": "results/KSABT_seed0_D530_P16.9_uncoupled_Tspread0.1",
        "A-150": "results/KSABT_seed0_D530_P16.9_coupled-deviation-g0.0163-s1-c0.0001_Tspread0.1"}

tree = VascularTree(seed=0, model="KSABT", d_initial=530)
tree.grow_tree()

out = {}
for label, folder in RUNS.items():
    out[label] = full_kidney_pairs(load_run(folder), tree, label=label)
    print()

u, c = out["uncoupled"], out["A-150"]
ratio = c["sd_close"] / c["sd_far"]
lock_ok = c["locked_close"][1] > u["locked_close"][2]
ratio_ok = ratio < 0.7
print("Close-pair test (primary, pre-set):")
print(f"  locking: A-150 {c['locked_close'][0]:.1f}% [{c['locked_close'][1]:.1f}-{c['locked_close'][2]:.1f}] "
      f"vs uncoupled {u['locked_close'][0]:.1f}% [{u['locked_close'][1]:.1f}-{u['locked_close'][2]:.1f}] "
      f"-> {'PASS' if lock_ok else 'FAIL'} (intervals must not overlap)")
print(f"  close/far ratio: A-150 {ratio:.2f} vs uncoupled {u['sd_close'] / u['sd_far']:.2f} "
      f"-> {'PASS' if ratio_ok else 'FAIL'} (needs < 0.7)")
print(f"  overall: {'PASS' if lock_ok and ratio_ok else 'FAIL'}")
print(f"Sister pairs (count only): uncoupled {u['n_sister']}, A-150 {c['n_sister']}")