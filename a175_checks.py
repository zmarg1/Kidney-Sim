"""Checks for the A-175 full-kidney run at normal blood pressure (16.9 kPa).
Rules set 1 Dec 2026, before the run (knowledge doc, "A-175 at 16.9 kPa, set
before running"). Kind: consistency check of the A-175 calibration, not validation.
Uses the same functions as the A-150 checks (checks.py, pooled_sweep.py), so
the numbers are directly comparable. Reads saved results only, no simulation.
Memory: about 2 GB (two full runs loaded at once). Time: a few minutes."""
import numpy as np

from trees import VascularTree
from network import load_run, oscillation_stats, TGF_BAND, NL_PER_S_TO_ML_PER_MIN
from pooled_sweep import full_kidney_pairs
from checks import (UNCOUPLED, group_size_k, phase_group_size, recruitment,
                    finished, report)

A175 = "results/KSABT_seed0_D530_P16.9_coupled-deviation-g0.0085-s1-c0.0001_Tspread0.1"
# 21 kPa runs (sensitivity run and coupling sweep), for the flow comparison
UNCOUPLED_21 = "results/KSABT_seed0_D530_P21_uncoupled_Tspread0.1"
A175_21 = "results/KSABT_seed0_D530_P21_coupled-deviation-g0.0085-s1-c0.0001_Tspread0.1"


def mean_rbf(run):
    """Mean whole-kidney blood flow (efferent + filtration), mL/min."""
    return np.mean(run["total_F_eff"] + run["total_F_filt"]) * NL_PER_S_TO_ML_PER_MIN


def swing_and_frequency(run, label, threshold=0.05):
    """The two reports added to every run (30 Nov)."""
    amp, osc, f = oscillation_stats(run, threshold)
    off = (f[osc] < TGF_BAND[0]) | (f[osc] > TGF_BAND[1])
    print(f"{label}: swing < 0.3 kPa: {(amp[osc] < 0.3).sum()} of {osc.sum()} oscillating; "
          f"peak outside TGF band: {off.sum()}")


if __name__ == "__main__":
    for folder in (UNCOUPLED, A175, UNCOUPLED_21, A175_21):
        if not finished(folder):
            raise SystemExit(f"Not finished (or folder name wrong): {folder}")

    tree = VascularTree(seed=0, model="KSABT", d_initial=530)
    tree.grow_tree()

    run_u = load_run(UNCOUPLED)
    run_a = load_run(A175)

    # --- 1. Timing (pass rule) and flow k (reported only) ---
    print("\n=== Whole-kidney synchrony ===")
    report("A-175 timing k_phase", *phase_group_size(run_a), rule=True)
    report("A-175 flow   k      ", *group_size_k(run_a), rule=False)

    # --- 2. Close pairs (pass rule), sisters (count only below 30 pairs) ---
    print("\n=== Pairs ===")
    pu = full_kidney_pairs(run_u, tree, label="Uncoupled")
    pa = full_kidney_pairs(run_a, tree, label="A-175")
    locking = pa["locked_close"][1] > pu["locked_close"][2]
    ratio = pa["sd_close"] / pa["sd_far"]
    print(f"Close locking A-175 {pa['locked_close'][0]:.1f}% [{pa['locked_close'][1]:.1f}-"
          f"{pa['locked_close'][2]:.1f}] vs uncoupled [{pu['locked_close'][1]:.1f}-"
          f"{pu['locked_close'][2]:.1f}]: {'PASS' if locking else 'FAIL'} (intervals must not overlap)")
    print(f"Close/far ratio {ratio:.2f}: {'PASS' if ratio < 0.7 else 'FAIL'} (needs < 0.7)")
    print(f"Close-pair test overall: {'PASS' if locking and ratio < 0.7 else 'FAIL'}")
    if pa["n_sister"] >= 30:
        ls = pa["locked_sister"]
        print(f"Sisters: {pa['n_sister']} pairs, {ls[0]:.0f}% locked [{ls[1]:.0f}-{ls[2]:.0f}] "
              f"vs Holstein-Rathlou 73-95%")

    # --- 3. Recruitment and reports (reported only) ---
    print("\n=== Recruitment (reported only) ===")
    recruitment(run_u, run_a, "A-175")
    swing_and_frequency(run_u, "Uncoupled")
    swing_and_frequency(run_a, "A-175")

    # --- 4. Mean blood flow, 16.9 vs 21 kPa (reported only; no autoregulation expected) ---
    print("\n=== Mean renal blood flow, 16.9 -> 21 kPa (pressure +24.3%; reported only) ===")
    dp = (21.0 - 16.9) / 16.9
    flows = {"Uncoupled": (mean_rbf(run_u), UNCOUPLED_21), "A-175": (mean_rbf(run_a), A175_21)}
    del run_u, run_a
    for label, (f17, folder) in flows.items():
        f21 = mean_rbf(load_run(folder))
        ai = ((f21 - f17) / f17) / dp
        print(f"{label:9s}: {f17:.3f} -> {f21:.3f} mL/min ({100 * (f21 / f17 - 1):+.1f}%), "
              f"AI = {ai:.2f} (0 = flat flow, 1 = rises in step with pressure)")