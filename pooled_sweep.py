"""Pooled coupling comparison over several 100 µm KSABT trees.

Variants: Uncoupled, E (paper coupling), A-150 µm and A-325 µm (measured
length constants, deviation coupling, scale 1). For each seed a new tree is
grown; all nephron pairs are pooled across seeds, so the sister-pair sample
is large enough to compare with Holstein-Rathlou (1987).

Each (seed, variant) run is saved to out_dir as it finishes; rerunning skips
finished runs. Expected time: ~45-75 min for 5 seeds (A-325 is the slow one).
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert
from tqdm import tqdm

from trees import VascularTree
from network import (NephronNetwork, electrical_coupling, oscillation_stats,
                     vascular_distance_setup, path_length, TGF_BAND, G_CELL,
                     g_cell_for_length_constant, LENGTH_CONSTANT_MEASURED,
                     LENGTH_CONSTANT_UPSTREAM)
from coupling_sweep import (p_root_for_mean_pa, sister_fraction, sister_gamma,
                            HR_SD_COMMON, HR_SD_UNRELATED, HR_LOCKED, CAST_SISTER_FRACTION)

# (label, target apparent length constant [µm] or "paper" / None, scale, coupling form)
VARIANTS = [
    ("Uncoupled", None,                     0.0,  "paper"),
    ("E: paper",  "paper",                  0.25, "paper"),
    ("A: 150 µm", LENGTH_CONSTANT_UPSTREAM, 1.0,  "deviation"),
    ("A: 325 µm", LENGTH_CONSTANT_MEASURED, 1.0,  "deviation"),
]

CLOSE = 300.0    # µm, 'close' pairs
FAR = 1000.0     # µm, 'far' pairs (unrelated control)


def file_name(label):
    """Safe file name for a variant label."""
    return label.replace(": ", "_").replace(" ", "").replace("µ", "u")


def pair_data(t, Pt, tree, threshold=0.05):
    """Pair-level data for all oscillating nephron pairs: phase locking (PLV),
    frequency difference (cycles/min) and distance along the vessels (µm).
    Returned as arrays so pairs can be pooled across trees."""
    _, oscillating, _ = oscillation_stats({"t": t, "Pt": Pt}, threshold)
    osc = np.flatnonzero(oscillating)
    out = {"pct_osc": 100 * oscillating.mean(),
           "plv": np.array([]), "dfreq": np.array([]), "d": np.array([])}
    if len(osc) < 2:
        return out

    # TGF-band signal, phase (Hilbert) and dominant frequency (zero-padded FFT)
    dt = t[1] - t[0]
    sos = butter(2, TGF_BAND, btype="band", fs=1 / dt, output="sos")
    filtered = sosfiltfilt(sos, Pt[:, osc] - Pt[:, osc].mean(axis=0), axis=0)
    phase = np.angle(hilbert(filtered, axis=0))
    n_fft = 8 * len(t)
    spectrum = np.abs(np.fft.rfft(filtered, n=n_fft, axis=0)) ** 2
    freq = np.fft.rfftfreq(n_fft, dt)[np.argmax(spectrum, axis=0)]

    # All pairs
    i, j = np.triu_indices(len(osc), 1)
    origin = tree.parent_ids[np.flatnonzero(tree.is_aa)][osc]
    dist, depth = vascular_distance_setup(tree)
    out["plv"] = np.abs(np.mean(np.exp(1j * (phase[:, i] - phase[:, j])), axis=0))
    out["dfreq"] = (freq[i] - freq[j]) * 60
    out["d"] = np.array([path_length(origin[a], origin[b], tree.parent_ids, dist, depth)
                         for a, b in zip(i, j)])
    return out


def setup_tree(seed, d_initial):
    """Grow one tree; find its root pressure (mean Pa 12.3 kPa) and the leak
    conductances giving each target length constant in this tree."""
    tree = VascularTree(seed=seed, model="KSABT", d_initial=d_initial)
    tree.grow_tree()
    p_root = p_root_for_mean_pa(tree)
    g_cells = {"paper": G_CELL}
    for target in (LENGTH_CONSTANT_UPSTREAM, LENGTH_CONSTANT_MEASURED):
        g_cells[target] = g_cell_for_length_constant(tree, target)[0]
    tqdm.write(f"Seed {seed}: {tree.is_aa.sum()} nephrons, p_root {p_root:.2f} kPa, "
               f"sisters {100 * sister_fraction(tree):.0f}% of AAs, g_cell "
               f"150 µm: {g_cells[LENGTH_CONSTANT_UPSTREAM]:.4f}, "
               f"325 µm: {g_cells[LENGTH_CONSTANT_MEASURED]:.4f}")
    return tree, p_root, g_cells


def wilson(k, n, z=1.96):
    """Percentage k/n with its 95% Wilson confidence interval (good for small n)."""
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return 100 * p, 100 * (centre - half), 100 * (centre + half)


def summarize(runs):
    """Pool pair data from several runs (one variant) into summary numbers."""
    plv = np.concatenate([r["plv"] for r in runs])
    dfreq = np.concatenate([r["dfreq"] for r in runs])
    d = np.concatenate([r["d"] for r in runs])
    s = {"pct_osc": np.mean([float(r["pct_osc"]) for r in runs]),
         "sister_gamma": np.median([float(r["sister_gamma"]) for r in runs])}
    for name, mask in (("sister", d == 0), ("close", d <= CLOSE), ("far", d >= FAR)):
        s[f"n_{name}"] = int(mask.sum())
        s[f"locked_{name}"] = wilson(int((plv[mask] > 0.9).sum()), int(mask.sum()))
        s[f"sd_{name}"] = np.sqrt(np.mean(dfreq[mask] ** 2)) if mask.any() else np.nan
    return s


def pooled_sweep(seeds=range(5), d_initial=100, T_spread=0.1, t_settle=600.0,
                 t_record=1800.0, cutoff=1e-4, out_dir="results/pooled_sweep",
                 filename="figures/coupling_pooled.png"):
    """Run every variant on every seed's tree (saving each run), then pool
    and compare with Holstein-Rathlou (1987)."""
    os.makedirs(out_dir, exist_ok=True)
    t_eval = np.arange(t_settle, t_settle + t_record, 1.0)

    with tqdm(total=len(seeds) * len(VARIANTS), desc="Runs", unit="run") as bar:
        for seed in seeds:
            setup = None                      # grow the tree only if a run is missing
            for label, target, scale, form in VARIANTS:
                path = os.path.join(out_dir, f"{file_name(label)}_seed{seed}.npz")
                if os.path.exists(path):
                    bar.update(1)
                    continue
                if setup is None:
                    setup = setup_tree(seed, d_initial)
                tree, p_root, g_cells = setup

                start = time.time()
                gamma = None
                if target is not None:
                    gamma = electrical_coupling(tree, scale=scale, cutoff=cutoff,
                                                g_cell=g_cells[target])
                net = NephronNetwork(tree, p_root=p_root, gamma=gamma, seed=seed,
                                     T_spread=T_spread, coupling_form=form)
                sol = net.simulate(t_settle + t_record, t_eval=t_eval, jacobian="exact")
                if not sol.success:
                    tqdm.write(f"WARNING seed {seed}, {label}: {sol.message}")
                Pt = sol.y[net.n_nodes:net.n_nodes + net.n_nephrons].T   # (times, nephrons)

                data = pair_data(sol.t, Pt, tree)
                data["sister_gamma"] = sister_gamma(tree, gamma) if gamma is not None else 0.0
                np.savez(path, **data)
                tqdm.write(f"  seed {seed}, {label:<10}: {data['pct_osc']:.0f}% osc, "
                           f"{(time.time() - start) / 60:.1f} min")
                bar.update(1)

    # --- Pool across seeds and print ---
    summaries = []
    print(f"\nPooled over {len(seeds)} seeds, KSABT {d_initial} µm trees, T spread {T_spread:.0%}")
    for label, *_ in VARIANTS:
        runs = [np.load(os.path.join(out_dir, f"{file_name(label)}_seed{s}.npz")) for s in seeds]
        s = summarize(runs)
        summaries.append(s)
        ls, lc = s["locked_sister"], s["locked_close"]
        print(f"{label:<10}: sister γ {s['sister_gamma']:.1e} | {s['pct_osc']:4.1f}% osc | "
              f"sisters (n={s['n_sister']}): {ls[0]:5.1f}% locked [{ls[1]:.0f}-{ls[2]:.0f}] | "
              f"close (n={s['n_close']}): {lc[0]:5.1f}% [{lc[1]:.0f}-{lc[2]:.0f}], "
              f"SD Δf {s['sd_close']:.3f} | far (n={s['n_far']}): SD Δf {s['sd_far']:.3f}")

    # --- Figure: as coupling_sweep, with 95% intervals on locking ---
    x = np.arange(len(VARIANTS))
    labels = [v[0] for v in VARIANTS]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))

    for key, color, name in (("locked_sister", "tab:purple", "Sister pairs (same node)"),
                             ("locked_close", "black", f"Close pairs (≤ {CLOSE:.0f} µm)")):
        vals = np.array([s[key] for s in summaries])      # (variant, [p, low, high])
        ax[0].errorbar(x, vals[:, 0], yerr=[vals[:, 0] - vals[:, 1], vals[:, 2] - vals[:, 0]],
                       fmt="o-", color=color, capsize=3, label=name)
    ax[0].axhline(100 * HR_LOCKED, color="red", ls="--", label="Holstein-Rathlou 1987, group A")
    ax[0].set(ylabel="% of pairs locked (PLV > 0.9), 95% CI", ylim=(0, 100),
              title="Phase locking of neighbours")

    ax[1].plot(x, [s["sd_close"] for s in summaries], "o-", color="tab:blue",
               label=f"Close pairs (≤ {CLOSE:.0f} µm)")
    ax[1].plot(x, [s["sd_far"] for s in summaries], "o-", color="tab:orange",
               label=f"Far pairs (≥ {FAR:.0f} µm)")
    ax[1].axhline(HR_SD_COMMON, color="tab:blue", ls="--", label="Group A (common artery)")
    ax[1].axhline(HR_SD_UNRELATED, color="tab:orange", ls="--", label="Group B (unrelated)")
    ax[1].set(ylabel="SD of frequency difference (cycles/min)", ylim=(0, None),
              title="Frequency spread within pairs")

    ax[2].plot(x, [s["pct_osc"] for s in summaries], "o-", color="tab:green")
    ax[2].set(ylabel="% nephrons oscillating (mean over seeds)", ylim=(0, 100),
              title="Oscillating nephrons")

    for a in ax:
        a.set_xticks(x, labels, rotation=30, ha="right")
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    fig.suptitle(f"Pooled over {len(seeds)} KSABT {d_initial} µm trees, T spread {T_spread:.0%}, "
                 f"mean Pa 12.3 kPa (sisters in cast: {100 * CAST_SISTER_FRACTION:.0f}% of AAs)")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.show()
    return summaries

def full_kidney_pairs(run, tree, n_far=20000, seed=0, threshold=0.05, batch=500,
                      pair_batch=2000, label=""):
    """Pair synchrony for a full-kidney run. Same method and definitions as the
    pooled sweep (only oscillating nephrons; TGF band-pass + Hilbert phase;
    PLV > 0.9 = locked). Sister and close pairs: all, from the tree; far pairs:
    n_far random pairs, kept if d >= FAR.
    Primary pair test (set 30 Nov, before A-150 finished): close pairs, compared
    with the uncoupled run; applied in check_sisters.py, since it needs both runs.
    Sisters: count only at full scale (too few oscillating pairs)."""
    t, Pt = run["t"], run["Pt"]
    dt = t[1] - t[0]
    _, oscillating, _ = oscillation_stats({"t": t, "Pt": Pt}, threshold)
    osc = np.flatnonzero(oscillating)
    n_neph = Pt.shape[1]
    print(f"{label}: {len(osc)} of {n_neph} nephrons oscillate "
          f"({100 * len(osc) / n_neph:.1f}%)")

    # Phase and dominant frequency of each oscillating nephron, in batches
    sos = butter(2, TGF_BAND, btype="band", fs=1 / dt, output="sos")
    n_fft = 8 * len(t)
    fft_freqs = np.fft.rfftfreq(n_fft, dt)
    phase = np.empty((len(t), len(osc)), dtype=np.float32)
    freq = np.empty(len(osc))
    for s in tqdm(range(0, len(osc), batch), desc="Phases"):
        cols = osc[s:s + batch]
        x = Pt[:, cols].astype(float)
        filtered = sosfiltfilt(sos, x - x.mean(axis=0), axis=0)
        phase[:, s:s + batch] = np.angle(hilbert(filtered, axis=0))
        spectrum = np.abs(np.fft.rfft(filtered, n=n_fft, axis=0)) ** 2
        freq[s:s + batch] = fft_freqs[np.argmax(spectrum, axis=0)]

    # Arteriole origins and vessel distances
    origin = tree.parent_ids[np.flatnonzero(tree.is_aa)][osc]
    dist, depth = vascular_distance_setup(tree)

    # All pairs with d <= CLOSE (sisters included), found by walking up the tree
    buckets = {}
    for k, v in enumerate(origin):
        x, h = v, 0.0
        while x >= 0 and h <= CLOSE:
            buckets.setdefault(x, []).append((k, h))
            h += tree.lengths[x]
            x = tree.parent_ids[x]
    pair_d = {}
    for members in buckets.values():
        for a in range(len(members)):
            ka, ha = members[a]
            for b in range(a + 1, len(members)):
                kb, hb = members[b]
                d = ha + hb
                if d <= CLOSE:
                    key = (min(ka, kb), max(ka, kb))
                    if d < pair_d.get(key, np.inf):
                        pair_d[key] = d
    near_i = np.array([p[0] for p in pair_d], dtype=int)
    near_j = np.array([p[1] for p in pair_d], dtype=int)
    near_d = np.array(list(pair_d.values()))

    # Far pairs: random sample, kept if d >= FAR
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(osc), n_far)
    j = rng.integers(0, len(osc), n_far)
    keep = i != j
    i, j = i[keep], j[keep]
    d = np.array([path_length(origin[a], origin[b], tree.parent_ids, dist, depth)
                  for a, b in zip(i, j)])
    far_i, far_j = i[d >= FAR], j[d >= FAR]

    # PLV and frequency difference (cycles/min) per pair
    def plv_of(i, j):
        out = np.empty(len(i))
        for s in range(0, len(i), pair_batch):
            a, b = i[s:s + pair_batch], j[s:s + pair_batch]
            diff = phase[:, a].astype(float) - phase[:, b]
            out[s:s + pair_batch] = np.abs(np.mean(np.exp(1j * diff), axis=0))
        return out

    rms = lambda x: np.sqrt(np.mean(x ** 2)) if len(x) else np.nan
    is_sister = near_d == 0
    groups = {"sister": (near_i[is_sister], near_j[is_sister]),
              "close": (near_i, near_j),
              "far": (far_i, far_j)}
    s = {"pct_osc": 100 * len(osc) / n_neph}
    for name, (a, b) in groups.items():
        plv = plv_of(a, b)
        s[f"n_{name}"] = len(a)
        s[f"locked_{name}"] = wilson(int((plv > 0.9).sum()), len(a))
        s[f"sd_{name}"] = rms((freq[a] - freq[b]) * 60)

    # Report (no pass/fail here: see check_sisters.py)
    lc, lk = s["locked_close"], s["locked_sister"]
    print(f"Pairs: sister {s['n_sister']}, close (<= {CLOSE:g} µm) {s['n_close']}, "
          f"far (>= {FAR:g} µm) {s['n_far']} of {len(i)} sampled")
    print(f"Close locking:  {lc[0]:.1f}% [{lc[1]:.1f}-{lc[2]:.1f}]")
    print(f"Freq-difference SD (cycles/min): close {s['sd_close']:.3f}, "
          f"far {s['sd_far']:.3f}; close/far {s['sd_close'] / s['sd_far']:.2f}")
    print(f"Sisters (count only, too few for a test): {s['n_sister']} pairs, "
          f"{lk[0]:.0f}% locked")
    return s

if __name__ == "__main__":
    pooled_sweep()