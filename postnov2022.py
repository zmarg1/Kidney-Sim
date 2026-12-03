"""Postnov 2022 comparison (independent validation; pass/fail set 2 Dec, before running).

Copies the measurement of Postnov et al. (2022) eLife 11:e75284, Methods
"Synchronization analysis", on ~40-nephron patches of our full-kidney runs.

Changes from the paper (each with its reason):
- Signal: blood flow into each nephron, (Pa - Pg) / Ra, from the saved Pt, r, Pa.
  The paper measures blood flow in surface microvessels (laser speckle); our
  model has no surface, and per-nephron vessel flow is the closest quantity.
- Wavelet: complex Morlet (w0 = 6), written with numpy. The paper uses MATLAB's
  Morse wavelet; the Morlet is the usual close stand-in (both analytic,
  similar time-frequency shape). Settings not given in the paper.
- 18 frequencies log-spaced over 0.015-0.05 Hz. The paper says the band "is
  split into 18 fixed values" but not how; log spacing is MATLAB cwt's default.
- Weak rhythms: the paper drops vessels whose activity peak has < 10%
  prominence. Prominence is not defined there; we use scipy's peak prominence
  on the time-averaged wavelet power, relative to the peak height. Nephrons must
  also pass our usual oscillating rule (Pt swing > 0.05 kPa), because the model
  has no noise and even a decaying ripple can give a clean peak.
- Edges: the first and last 130 s (about two slowest periods) are dropped,
  where the wavelet runs off the recording. Not in the paper.
- Patch: the paper images a 1.5 x 1.5 mm surface patch, ~95 vessels, which they
  estimate is ~40 nephrons fed by several arteries (Discussion). The model has no
  surface, so a patch = one random oscillating nephron plus its 39 nearest
  oscillating nephrons by distance along the vessels.
- Distance: along the vessels (the paper's is straight-line in the image), so
  only the direction of the distance trend is compared.
- Chance level: the uncoupled run (same tree and nephrons, no coupling). Shuffled
  timing was planned, but a fake-data test showed it leaves a steady rhythm's
  frequency unchanged, so it can't act as chance. The paper's random-frequency
  level is reported only.
"""
import numpy as np
from scipy.signal import peak_prominences
from tqdm import tqdm

import nephron
from network import vascular_distance_setup, path_length

BAND = (0.015, 0.05)      # Hz, Postnov 2022 Methods
N_FREQ = 18               # Postnov 2022 Methods
PROMINENCE = 0.10         # Postnov 2022 Methods
SWING = 0.05              # kPa, our usual oscillating rule
EDGE = 130                # s dropped at each end
PATCH = 40                # nephrons, Postnov 2022 Discussion
FREQS = np.geomspace(*BAND, N_FREQ)


def nephron_blood_flow(run, cols):
    """Blood flow into the chosen nephrons [nL/s], (Pa - Pg) / Ra, shape (n_times, len(cols))."""
    Pt, r, Pa = (run[k][:, cols].astype(float) for k in ("Pt", "r", "Pa"))
    Ra = nephron.afferent_resistance(r)
    Pg, _ = nephron.glomerular_state(Pt, r, Pa)
    return (Pa - Pg) / Ra


def morlet_power(x, dt, freqs=FREQS, w0=6.0):
    """Wavelet power |W|^2, shape (n_freqs, n_times, n_signals). x: (n_times, n_signals)."""
    n = x.shape[0]
    X = np.fft.fft(x - x.mean(axis=0), axis=0)
    omega = 2 * np.pi * np.fft.fftfreq(n, dt)
    power = np.empty((len(freqs), n, x.shape[1]))
    for i, f in enumerate(freqs):
        s = w0 / (2 * np.pi * f)                                   # scale for frequency f
        psi = np.pi**-0.25 * np.exp(-0.5 * (s * omega - w0) ** 2) * (omega > 0)
        W = np.fft.ifft(X * psi[:, None] * np.sqrt(2 * np.pi * s / dt), axis=0)
        power[i] = np.abs(W) ** 2 / s                              # scale-normalised
    return power


def dominant_bins(flow, dt):
    """Per time and nephron: index (0-17) of the dominant frequency, edges dropped.
    Also returns which nephrons pass the 10% prominence rule."""
    power = morlet_power(flow, dt)[:, EDGE:-EDGE]                  # (18, T, n)
    mean_power = power.mean(axis=1)                                # (18, n)
    keep = np.zeros(flow.shape[1], dtype=bool)
    for j in range(flow.shape[1]):
        spectrum = np.concatenate([[0.0], mean_power[:, j], [0.0]])  # lets an edge peak count
        peak = np.argmax(spectrum)
        prom = peak_prominences(spectrum, [peak])[0][0]
        keep[j] = prom >= PROMINENCE * spectrum[peak]
    return np.argmax(power, axis=0), keep                         # (T, n), (n,)


def sync_degree(bins):
    """Postnov 2022 Eq 1: S(t) = sqrt(L / (N (N - 1))), L = number of
    frequency-matching ordered pairs. bins: (T, N)."""
    N = bins.shape[1]
    counts = np.stack([(bins == b).sum(axis=1) for b in range(N_FREQ)], axis=1)
    L = (counts * (counts - 1)).sum(axis=1)                        # ordered pairs
    return np.sqrt(L / (N * (N - 1)))


def make_patches(tree, candidates, n_patches, seed):
    """Patches of PATCH nephrons: a random centre plus its nearest candidates
    along the vessels. Returns patch index arrays and their pair distances."""
    rng = np.random.default_rng(seed)
    aa = np.flatnonzero(tree.is_aa)
    origin = tree.parent_ids[aa]
    dist, depth = vascular_distance_setup(tree)
    patches, dists = [], []
    for centre in rng.choice(candidates, n_patches, replace=False):
        d = np.array([path_length(origin[centre], origin[c], tree.parent_ids, dist, depth)
                      for c in candidates])
        members = candidates[np.argsort(d, kind="stable")[:PATCH]]
        D = np.array([[path_length(origin[a], origin[b], tree.parent_ids, dist, depth)
                       for b in members] for a in members])
        patches.append(members)
        dists.append(D)
    return patches, dists


def patch_stats(run, tree, n_patches=20, seed=0, label=""):
    """Per-patch numbers for one run: mean S, share of time with a
    most-of-patch group (>= 21 of 40), share of time with a 2-3 group, and
    close-minus-far frequency-matching share."""
    t = run["t"]
    dt = t[1] - t[0]
    swing = run["Pt"].max(axis=0) - run["Pt"].min(axis=0)
    osc = np.flatnonzero(swing > SWING)

    # Dominant frequency per nephron over time, 200 nephrons at a time (memory)
    bins = np.empty((len(t) - 2 * EDGE, len(osc)), dtype=np.int8)
    keep = np.empty(len(osc), dtype=bool)
    for a in tqdm(range(0, len(osc), 200), desc=f"{label} wavelets"):
        cols = osc[a:a + 200]
        bins[:, a:a + 200], keep[a:a + 200] = dominant_bins(nephron_blood_flow(run, cols), dt)
    candidates = osc[keep]
    bins = bins[:, keep]
    col = {n: i for i, n in enumerate(candidates)}
    print(f"{label}: {len(osc)} oscillating, {len(candidates)} pass the 10% prominence rule")

    patches, dists = make_patches(tree, candidates, n_patches, seed)
    out = {k: [] for k in ("S", "big", "small", "close_minus_far", "spread")}
    i, j = np.triu_indices(PATCH, 1)
    for members, D in tqdm(list(zip(patches, dists)), desc=f"{label} patches"):
        b = bins[:, [col[m] for m in members]].astype(int)
        counts = np.stack([(b == k).sum(axis=1) for k in range(N_FREQ)], axis=1)
        out["S"].append(sync_degree(b).mean())
        out["big"].append(np.mean(counts.max(axis=1) >= PATCH // 2 + 1))
        out["small"].append(np.mean(((counts >= 2) & (counts <= 3)).any(axis=1)))
        matched = (b[:, i] == b[:, j]).mean(axis=0)        # share of time each pair matches
        d = D[i, j]
        close = d <= np.median(d)
        out["close_minus_far"].append(matched[close].mean() - matched[~close].mean())
        out["spread"].append(D.max())
    return {k: np.array(v) for k, v in out.items()}


def boot_ci(x, rng, n=5000):
    """95% bootstrap interval of the mean over patches."""
    return np.percentile(rng.choice(x, (n, len(x))).mean(axis=1), [2.5, 97.5])


def diff_ci(x, y, rng, n=5000):
    """95% bootstrap interval of mean(x) - mean(y), patches resampled in each run."""
    bx = rng.choice(x, (n, len(x))).mean(axis=1)
    by = rng.choice(y, (n, len(y))).mean(axis=1)
    return np.percentile(bx - by, [2.5, 97.5])


def random_S(n=PATCH, reps=2000, seed=0):
    """S when every nephron has a random one of the 18 frequencies (the paper's
    chance level, Methods)."""
    rng = np.random.default_rng(seed)
    return np.mean([sync_degree(rng.integers(0, N_FREQ, (1, n)))[0] for _ in range(reps)])


def postnov_check(coupled, uncoupled, seed=0):
    """The three pre-set tests (2 Dec). coupled / uncoupled: outputs of patch_stats.
    P1 more than chance: mean S higher with coupling than without (95% interval of
       the difference above 0).
    P2 drops with distance: with coupling, close pairs (closer half along the
       vessels) match frequency more often than far pairs (95% interval above 0).
    P3 group sizes: with coupling, most-of-patch groups (21+ of 40) are present
       at least 5% of the time and more often than without coupling (95% interval
       of the difference above 0), and 2-3 nephron groups are present at least 5%
       of the time."""
    rng = np.random.default_rng(seed)
    c, u = coupled, uncoupled
    ci1 = diff_ci(c["S"], u["S"], rng)
    ci2 = boot_ci(c["close_minus_far"], rng)
    ci3 = diff_ci(c["big"], u["big"], rng)
    P1 = ci1[0] > 0
    P2 = ci2[0] > 0
    P3 = c["big"].mean() >= 0.05 and ci3[0] > 0 and c["small"].mean() >= 0.05
    f = lambda ok: "PASS" if ok else "FAIL"
    print(f"P1 more than chance: S coupled {c['S'].mean():.3f} vs uncoupled {u['S'].mean():.3f}, "
          f"difference [{ci1[0]:.3f}, {ci1[1]:.3f}] -> {f(P1)}")
    print(f"P2 drops with distance: close - far {c['close_minus_far'].mean():.3f} "
          f"[{ci2[0]:.3f}, {ci2[1]:.3f}] (uncoupled {u['close_minus_far'].mean():.3f}) -> {f(P2)}")
    print(f"P3 group sizes: 21+ groups {100*c['big'].mean():.1f}% of time vs uncoupled "
          f"{100*u['big'].mean():.1f}%, difference [{100*ci3[0]:.1f}, {100*ci3[1]:.1f}]; "
          f"2-3 groups {100*c['small'].mean():.1f}% -> {f(P3)}")
    print(f"Reported only: Postnov's random-frequency level for 40 nephrons is S about "
          f"{random_S():.2f}; patch spread median {np.median(c['spread']):.0f} µm along vessels")
    return dict(P1=P1, P2=P2, P3=P3)


if __name__ == "__main__":
    from trees import VascularTree
    from network import load_run

    # Settings written out explicitly (rule: test scripts set their own settings)
    base = "results/KSABT_seed0_D530_P16.9_"
    runs = {"coupled": base + "coupled-deviation-g0.0085-s1-c0.0001_Tspread0.1",   # A-175
            "uncoupled": base + "uncoupled_Tspread0.1"}
    tree = VascularTree(seed=0, model="KSABT", d_initial=530)
    tree.grow_tree()
    stats = {}
    for name, folder in runs.items():
        run = load_run(folder)
        stats[name] = patch_stats(run, tree, n_patches=20, seed=0, label=name)
        np.savez(f"results/postnov2022_{name}_A175_P16.9.npz", **stats[name])
        del run
    postnov_check(stats["coupled"], stats["uncoupled"])