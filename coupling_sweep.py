"""Coupling variants vs Holstein-Rathlou (1987, Pflugers Arch 408:438).

E: the paper's coupling (cell length constant 82 µm, scale 0.25, Psi added).
A: length constant set to the measured AA-to-neighbour value (Wagner et al.
   1997), deviation coupling. Run at scale 1 (purely physical) and 0.25.

Pairs are grouped by distance along the vessels between arteriole origins:
  sisters: AAs arising from the same node (distance 0); Marsh et al. (2023)
           read Holstein-Rathlou's 'common artery' pairs as such sisters
  close:   distance <= 300 µm
  far:     distance >= 1000 µm (the 'unrelated' control)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert

from trees import VascularTree
from network import (NephronNetwork, electrical_coupling, steady_state_pressures,
                     oscillation_stats, vascular_distance_setup, path_length, TGF_BAND,
                     G_CELL, effective_length_constant, g_cell_for_length_constant,
                     LENGTH_CONSTANT_MEASURED, LENGTH_CONSTANT_UPSTREAM)

# Holstein-Rathlou 1987: SD of the frequency difference within a pair [cycles/min]
HR_SD_COMMON = 0.063      # group A: arterioles from a common artery
HR_SD_UNRELATED = 0.202   # group B: unrelated nephrons
HR_LOCKED = 29 / 33       # group A pairs oscillating in phase

# Marsh et al. 2017 vascular cast (via Marsh et al. 2023): AAs arising as paired terminal branches
CAST_SISTER_FRACTION = 0.53


def p_root_for_mean_pa(tree, target=12.3):
    """Root pressure [kPa] that gives a mean nephron Pa of `target`.
    Steady-state pressures are linear in p_root, so two solves are enough."""
    _, pa_low = steady_state_pressures(tree, p_root=10.0)
    _, pa_high = steady_state_pressures(tree, p_root=20.0)
    slope = (pa_high.mean() - pa_low.mean()) / 10.0
    return 10.0 + (target - pa_low.mean()) / slope


def sister_fraction(tree):
    """Fraction of AAs that share their origin node with at least one other AA."""
    origin = tree.parent_ids[tree.is_aa]
    _, counts = np.unique(origin, return_counts=True)
    return counts[counts >= 2].sum() / len(origin)


def sister_gamma(tree, gamma):
    """Median coupling (stronger direction) over all sister pairs in the tree."""
    origin = tree.parent_ids[tree.is_aa]
    g = gamma.tocsr()
    values = []
    for node in np.unique(origin):
        members = np.flatnonzero(origin == node)
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                j, k = members[a], members[b]
                values.append(max(g[j, k], g[k, j]))
    return float(np.median(values)) if values else np.nan


def pair_metrics(t, Pt, tree, close=300.0, far=1000.0, threshold=0.05):
    """Synchrony and frequency differences of oscillating nephron pairs.

    t: times (s); Pt: tubular pressure, shape (n_times, n_nephrons).
    close / far: vessel-distance limits [µm] for the 'common artery' and
    'unrelated' groups. Returns a dictionary of summary numbers."""
    _, oscillating, _ = oscillation_stats({"t": t, "Pt": Pt}, threshold)
    osc = np.flatnonzero(oscillating)
    result = {"pct_osc": 100 * oscillating.mean()}
    if len(osc) < 2:
        return result | {"n_sister": 0, "locked_sister": np.nan,
                         "n_close": 0, "locked_close": np.nan, "sd_close": np.nan,
                         "n_far": 0, "sd_far": np.nan}

    # TGF-band signal of each oscillating nephron
    dt = t[1] - t[0]
    sos = butter(2, TGF_BAND, btype="band", fs=1 / dt, output="sos")
    filtered = sosfiltfilt(sos, Pt[:, osc] - Pt[:, osc].mean(axis=0), axis=0)

    # Phase (Hilbert) and dominant frequency (zero-padded FFT for a finer peak)
    phase = np.angle(hilbert(filtered, axis=0))
    n_fft = 8 * len(t)
    spectrum = np.abs(np.fft.rfft(filtered, n=n_fft, axis=0)) ** 2
    freq = np.fft.rfftfreq(n_fft, dt)[np.argmax(spectrum, axis=0)]

    # All pairs: phase locking, frequency difference, distance along vessels
    i, j = np.triu_indices(len(osc), 1)
    plv = np.abs(np.mean(np.exp(1j * (phase[:, i] - phase[:, j])), axis=0))
    dfreq = (freq[i] - freq[j]) * 60                       # cycles per minute
    origin = tree.parent_ids[np.flatnonzero(tree.is_aa)][osc]
    dist, depth = vascular_distance_setup(tree)
    d = np.array([path_length(origin[a], origin[b], tree.parent_ids, dist, depth)
                  for a, b in zip(i, j)])

    is_sister = d == 0                     # AAs arising from the same node
    is_close, is_far = d <= close, d >= far
    locked = lambda mask: 100 * np.mean(plv[mask] > 0.9) if mask.any() else np.nan
    rms = lambda mask: np.sqrt(np.mean(dfreq[mask] ** 2)) if mask.any() else np.nan

    return result | {
        "n_sister": int(is_sister.sum()),
        "locked_sister": locked(is_sister),
        "n_close": int(is_close.sum()),
        "locked_close": locked(is_close),
        "sd_close": rms(is_close),
        "n_far": int(is_far.sum()),
        "sd_far": rms(is_far),
    }


def coupling_sweep(d_initial=150, seed=0, T_spread=0.1, t_settle=600.0, t_record=1800.0,
                   cutoff=1e-4, filename="figures/coupling_variants_150um.png"):
    """Run the same tree, delays and starting phases with each coupling variant
    and compare pair statistics with Holstein-Rathlou (1987).

    Variants (all A runs at scale 1, the purely physical value):
      Uncoupled, E (paper), A-150 µm (Steinhausen upstream), A-325 µm (Wagner).
    cutoff: smallest coupling kept in γ. 1e-4 was tested for the paper's
            coupling (< 0.003 kPa effect); A gives a much denser γ, so the
            number of stored couplings is printed for each variant."""
    import time

    tree = VascularTree(seed=seed, model="KSABT", d_initial=d_initial)
    tree.grow_tree()
    p_root = p_root_for_mean_pa(tree)
    t_eval = np.arange(t_settle, t_settle + t_record, 1.0)

    print(f"{tree.is_aa.sum()} nephrons, p_root = {p_root:.2f} kPa")
    print(f"AAs in sister groups: {100 * sister_fraction(tree):.0f}% "
          f"(rat cast, Marsh et al. 2017: {100 * CAST_SISTER_FRACTION:.0f}%)")

    # --- Leak conductances giving the measured length constants in this tree ---
    print(f"Paper parameters: apparent AA length constant "
          f"{effective_length_constant(tree, G_CELL):.0f} µm (cable 82 µm)")
    g_measured, cable, table = g_cell_for_length_constant(tree, LENGTH_CONSTANT_MEASURED)
    print("cable λ -> apparent λ (µm): " + ", ".join(f"{c}->{a:.0f}" for c, a in table))
    print(f"Target {LENGTH_CONSTANT_MEASURED:.0f} µm: cable λ {cable:.0f} µm, "
          f"g_cell {g_measured:.4f} (paper {G_CELL:.4f})")
    g_upstream, cable_up, _ = g_cell_for_length_constant(tree, LENGTH_CONSTANT_UPSTREAM)
    print(f"Target {LENGTH_CONSTANT_UPSTREAM:.0f} µm: cable λ {cable_up:.0f} µm, "
          f"g_cell {g_upstream:.4f}")

    # (label, g_cell, scale, coupling form); g_cell None = uncoupled
    variants = [
        ("Uncoupled",          None,       0.0,  "paper"),
        ("E: paper",           G_CELL,     0.25, "paper"),
        ("A: 150 µm, scale 1", g_upstream, 1.0,  "deviation"),
        ("A: 325 µm, scale 1", g_measured, 1.0,  "deviation"),
    ]

    results = []
    for label, g_cell, scale, form in variants:
        start = time.time()
        gamma = None
        if g_cell is not None:
            gamma = electrical_coupling(tree, scale=scale, cutoff=cutoff, g_cell=g_cell)
            print(f"{label}: {gamma.nnz} couplings stored "
                  f"({100 * gamma.nnz / gamma.shape[0] ** 2:.1f}% of all pairs)")
        net = NephronNetwork(tree, p_root=p_root, gamma=gamma, seed=seed,
                             T_spread=T_spread, coupling_form=form)
        sol = net.simulate(t_settle + t_record, t_eval=t_eval)
        Pt = sol.y[net.n_nodes:net.n_nodes + net.n_nephrons].T      # (times, nephrons)
        m = pair_metrics(sol.t, Pt, tree)
        m["sister_gamma"] = sister_gamma(tree, gamma) if gamma is not None else 0.0
        results.append(m)
        print(f"{label:<20}: sister γ {m['sister_gamma']:.1e} | {m['pct_osc']:5.1f}% osc | "
              f"sisters (n={m['n_sister']}): {m['locked_sister']:5.1f}% locked | "
              f"close (n={m['n_close']}): {m['locked_close']:5.1f}% locked, "
              f"SD Δf {m['sd_close']:.3f} | far (n={m['n_far']}): SD Δf {m['sd_far']:.3f} "
              f"| {(time.time() - start) / 60:.1f} min")

    # --- Figure: one panel per measure, one point per variant ---
    x = np.arange(len(variants))
    labels = [v[0] for v in variants]
    get = lambda key: [r[key] for r in results]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))

    ax[0].plot(x, get("locked_sister"), "o-", color="tab:purple", label="Sister pairs (same node)")
    ax[0].plot(x, get("locked_close"), "o-", color="black", label="Close pairs (≤ 300 µm)")
    ax[0].axhline(100 * HR_LOCKED, color="red", ls="--", label="Holstein-Rathlou 1987, group A")
    ax[0].set(ylabel="% of pairs locked (PLV > 0.9)", ylim=(0, 100),
              title="Phase locking of neighbours")

    ax[1].plot(x, get("sd_close"), "o-", color="tab:blue", label="Close pairs (≤ 300 µm)")
    ax[1].plot(x, get("sd_far"), "o-", color="tab:orange", label="Far pairs (≥ 1000 µm)")
    ax[1].axhline(HR_SD_COMMON, color="tab:blue", ls="--", label="Group A (common artery)")
    ax[1].axhline(HR_SD_UNRELATED, color="tab:orange", ls="--", label="Group B (unrelated)")
    ax[1].set(ylabel="SD of frequency difference (cycles/min)", ylim=(0, None),
              title="Frequency spread within pairs")

    ax[2].plot(x, get("pct_osc"), "o-", color="tab:green")
    ax[2].set(ylabel="% nephrons oscillating", ylim=(0, 100), title="Oscillating nephrons")

    for a in ax:
        a.set_xticks(x, labels, rotation=30, ha="right")
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    fig.suptitle(f"KSABT {d_initial} µm tree, T spread {T_spread:.0%}, mean Pa 12.3 kPa")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.show()
    return results


if __name__ == "__main__":
    coupling_sweep()