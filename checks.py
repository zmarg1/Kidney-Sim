"""Pre-set checks for the full-kidney runs (set 30 Nov, before A-150 finished):
whole-kidney synchrony and recruited/suppressed nephrons.
Synchrony pass rule (timing-only measure, k_phase = N * mean R^2):
A-150 k_phase >= 1.5 AND above its own 95th-percentile chance level.
Flow measure k: reported only ("does total flow pulse together"), no pass rule,
because passive flow sharing between neighbours lowers it.
Reads saved results only, no simulation."""
import os
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
from tqdm import tqdm
from network import load_run, oscillation_stats, TGF_BAND

UNCOUPLED = "results/KSABT_seed0_D530_P16.9_uncoupled_Tspread0.1"
A150 = "results/KSABT_seed0_D530_P16.9_coupled-deviation-g0.0163-s1-c0.0001_Tspread0.1"


def group_size_k(run, threshold=0.05, batch=500, n_null=200, seed=0):
    """Effective group size k = variance of the summed signal / sum of the
    individual variances, using each oscillating nephron's filtration band-passed
    to the TGF band. 1 = random timing (any swing sizes); k = in-step groups of k.
    Opposite-phase locking lowers k, so report it beside pair locking (PLV)."""
    t, F = run["t"], run["F_filt"]
    _, osc, _ = oscillation_stats(run, threshold)
    cols = np.flatnonzero(osc)
    sos = butter(2, TGF_BAND, btype="band", fs=1 / (t[1] - t[0]), output="sos")
    x = np.empty((len(t), len(cols)), dtype=np.float32)
    for s in range(0, len(cols), batch):
        y = F[:, cols[s:s + batch]].astype(float)
        x[:, s:s + batch] = sosfiltfilt(sos, y - y.mean(axis=0), axis=0)
    sum_var = x.astype(float).var(axis=0).sum()
    k = x.sum(axis=1, dtype=float).var() / sum_var

    # Chance level for THIS run: shift each nephron's signal by its own random
    # time offset (keeps each rhythm, destroys timing between nephrons).
    rng = np.random.default_rng(seed)
    rows = np.arange(len(t))[:, None]
    null = np.empty(n_null)
    for i in tqdm(range(n_null), desc="Chance level", leave=False):
        shift = rng.integers(0, len(t), len(cols))
        null[i] = x[(rows + shift) % len(t), np.arange(len(cols))].sum(axis=1, dtype=float).var() / sum_var
    return k, len(cols), null


def phase_group_size(run, threshold=0.05, batch=500, n_null=200, seed=0):
    """Timing-only whole-kidney synchrony (Kuramoto order parameter).
    Each oscillating nephron's tubular pressure, band-passed to the TGF band,
    gives a phase (Hilbert), as in full_kidney_pairs. R(t) = |mean of
    exp(i*phase)| over nephrons. Reported as k_phase = N * mean(R^2):
    1 for random timing, about g for in-step groups of g, N for full lock-step.
    Unaffected by swing size and by passive flow sharing between neighbours.
    Chance level: each nephron's phase shifted by its own random time offset."""
    t, Pt = run["t"], run["Pt"]
    _, osc, _ = oscillation_stats(run, threshold)
    cols = np.flatnonzero(osc)
    sos = butter(2, TGF_BAND, btype="band", fs=1 / (t[1] - t[0]), output="sos")
    z = np.empty((len(t), len(cols)), dtype=np.complex64)
    for s in range(0, len(cols), batch):
        y = Pt[:, cols[s:s + batch]].astype(float)
        filtered = sosfiltfilt(sos, y - y.mean(axis=0), axis=0)
        z[:, s:s + batch] = np.exp(1j * np.angle(hilbert(filtered, axis=0)))
    n = len(cols)
    k_phase = n * np.mean(np.abs(z.mean(axis=1)) ** 2)

    rng = np.random.default_rng(seed)
    rows = np.arange(len(t))[:, None]
    null = np.empty(n_null)
    for i in tqdm(range(n_null), desc="Chance level (phase)", leave=False):
        shift = rng.integers(0, len(t), n)
        null[i] = n * np.mean(np.abs(z[(rows + shift) % len(t), np.arange(n)].mean(axis=1)) ** 2)
    return k_phase, n, null


def recruitment(run_u, run_c, label="coupled", threshold=0.05):
    """Nephron-by-nephron comparison (same tree, delays and starting states):
    recruited = oscillates only with coupling; suppressed = only without.
    Also each switching nephron's change in its own mean Pa (coupling shifts
    tree pressures slightly). label: name of the coupled run, for printing."""
    _, osc_u, _ = oscillation_stats(run_u, threshold)
    _, osc_c, _ = oscillation_stats(run_c, threshold)
    pa_u = run_u["Pa"].mean(axis=0)
    dpa = run_c["Pa"].mean(axis=0) - pa_u
    recruited, suppressed = osc_c & ~osc_u, osc_u & ~osc_c
    print(f"Oscillating: uncoupled {osc_u.sum()} ({100 * osc_u.mean():.1f}%), "
          f"{label} {osc_c.sum()} ({100 * osc_c.mean():.1f}%)")
    print(f"  recruited by coupling: {recruited.sum()}, suppressed: {suppressed.sum()}, "
          f"oscillating in both: {(osc_u & osc_c).sum()}")
    print(f"  mean Pa change, all nephrons: {dpa.mean():+.3f} kPa "
          f"(5-95%: {np.percentile(dpa, 5):+.3f} to {np.percentile(dpa, 95):+.3f})")
    for name, m in (("recruited", recruited), ("suppressed", suppressed)):
        if m.any():
            print(f"  {name}: uncoupled Pa median {np.median(pa_u[m]):.2f} kPa, "
                  f"Pa change median {np.median(dpa[m]):+.3f} kPa, "
                  f"max |change| {np.abs(dpa[m]).max():.3f} kPa")


def finished(out_dir, t_end=2300.0):
    path = os.path.join(out_dir, "checkpoint.npz")
    return os.path.exists(path) and float(np.load(path)["t"]) >= t_end - 1e-6


def report(name, value, n, null, rule):
    """Print a measure with its chance level; rule=True applies the pass rule."""
    p95 = np.percentile(null, 95)
    line = (f"{name} = {value:.2f} from {n} oscillating nephrons; chance level "
            f"{null.mean():.2f} (5-95%: {np.percentile(null, 5):.2f}-{p95:.2f}); "
            f"share of chance runs below: {100 * np.mean(null < value):.1f}%")
    if rule:
        ok = value >= 1.5 and value > p95
        line += f" -> {'PASS' if ok else 'FAIL'} (needs >= 1.5 and above the 95th percentile)"
    print(line)


if __name__ == "__main__":
    for label, folder in (("Uncoupled", UNCOUPLED), ("A-150", A150)):
        if not finished(folder):
            print(f"{label} not finished yet: skipped.")
            continue
        run = load_run(folder)
        print(label)
        report("  timing  k_phase", *phase_group_size(run), rule=(label == "A-150"))
        report("  flow    k      ", *group_size_k(run), rule=False)
        if label == "A-150":
            recruitment(load_run(UNCOUPLED), run, label)