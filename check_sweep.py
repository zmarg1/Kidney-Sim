"""Coupling sweep check, CALIBRATION (rule set 1 Dec, before the sweep ran; see knowledge doc).
Main measure: Holstein-Rathlou (1987) "synchronised" = frequencies within 0.05 cycles/min
AND in phase (|mean phase difference| <= 45 deg, our choice; they judged phase by eye).
Pass: (1) sister Wilson interval overlaps HR 29/33 [72.7-95.2%];
      (2) far in-phase interval overlaps HR group B 1/23 [0.8-21.0%].
Smallest passing value wins; if none passes, A-150 is frozen.
Also reported (robustness, pre-set): +/-30 deg, +/-90 deg, frequency alone.
Note: at +/-90 deg half of random offsets count as in phase, so the far rule matters most there."""
import json, os
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
from network import (load_run, oscillation_stats, TGF_BAND,
                     vascular_distance_setup, path_length)
from trees import VascularTree
from pooled_sweep import wilson, FAR

DF_MAX = 0.05                                   # cycles/min (HR 1987)
TOLERANCES = {"+/-30": 30, "+/-45 (rule)": 45, "+/-90": 90, "freq only": None}
HR_SISTER = wilson(29, 33)                       # 87.9 [72.7-95.2]
HR_FAR = wilson(1, 23)                           # 4.3 [0.8-21.0], in phase
FOLDER = "results/KSABT_seed0_D530_P21_coupled-deviation-g{g:.3g}-s1-c0.0001_Tspread0.1"

with open("results/sweep_g_cells.json") as f:
    g_cells = {float(k): v for k, v in json.load(f).items()}
RUNS = {150.0: FOLDER.format(g=0.0163)}          # existing A-150 21 kPa run
RUNS.update({lam: FOLDER.format(g=round(g_cells[lam], 4)) for lam in (175.0, 200.0, 250.0)})


def phases_and_freqs(run, threshold=0.05, batch=500):
    """Phase and dominant frequency (cycles/min) of each oscillating nephron (as check_hr_definition)."""
    t, Pt = run["t"], run["Pt"]
    dt = t[1] - t[0]
    _, osc, _ = oscillation_stats(run, threshold)
    osc = np.flatnonzero(osc)
    sos = butter(2, TGF_BAND, btype="band", fs=1 / dt, output="sos")
    n_fft = 8 * len(t)
    fft_freqs = np.fft.rfftfreq(n_fft, dt)
    phase = np.empty((len(t), len(osc)), dtype=np.float32)
    freq = np.empty(len(osc))
    for s in range(0, len(osc), batch):
        x = Pt[:, osc[s:s + batch]].astype(float)
        filtered = sosfiltfilt(sos, x - x.mean(axis=0), axis=0)
        phase[:, s:s + batch] = np.angle(hilbert(filtered, axis=0))
        spectrum = np.abs(np.fft.rfft(filtered, n=n_fft, axis=0)) ** 2
        freq[s:s + batch] = fft_freqs[np.argmax(spectrum, axis=0)] * 60
    return osc, phase, freq, len(run["Pt"][0])


def pair_stats(i, j, phase, freq):
    """Per tolerance: (count synchronised, n)."""
    df_ok = np.abs(freq[i] - freq[j]) <= DF_MAX
    diff = np.abs(np.degrees(np.angle(np.mean(
        np.exp(1j * (phase[:, i].astype(float) - phase[:, j])), axis=0))))
    return {name: int((df_ok if tol is None else df_ok & (diff <= tol)).sum())
            for name, tol in TOLERANCES.items()}, len(i)


def overlaps(p, ref):
    return p[1] <= ref[2] and p[2] >= ref[1]


tree = VascularTree(seed=0, model="KSABT", d_initial=530)
tree.grow_tree()
dist, depth = vascular_distance_setup(tree)
all_origin = tree.parent_ids[np.flatnonzero(tree.is_aa)]

print(__doc__.splitlines()[0])
passed = {name: [] for name in TOLERANCES}
for lam, folder in RUNS.items():
    ckpt = os.path.join(folder, "checkpoint.npz")
    if not os.path.exists(ckpt) or float(np.load(ckpt)["t"]) < 2300 - 1e-6:
        print(f"\n{lam:.0f} µm: not finished, skipped ({folder})")
        continue
    osc, phase, freq, n_neph = phases_and_freqs(load_run(folder))
    origin = all_origin[osc]

    order = np.argsort(origin, kind="stable")       # sisters: same origin vessel
    si, sj = [], []
    for g in np.split(order, np.flatnonzero(np.diff(origin[order])) + 1):
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                si.append(g[a]); sj.append(g[b])
    si, sj = np.array(si, dtype=int), np.array(sj, dtype=int)

    rng = np.random.default_rng(0)                  # far: random sample, d >= FAR
    i, j = rng.integers(0, len(osc), 20000), rng.integers(0, len(osc), 20000)
    i, j = i[i != j], j[i != j]
    d = np.array([path_length(origin[a], origin[b], tree.parent_ids, dist, depth)
                  for a, b in zip(i, j)])
    fi, fj = i[d >= FAR], j[d >= FAR]

    sis, n_s = pair_stats(si, sj, phase, freq)
    far, n_f = pair_stats(fi, fj, phase, freq)
    print(f"\n{lam:.0f} µm  ({len(osc)} oscillating, {100 * len(osc) / n_neph:.1f}%; "
          f"sisters n={n_s}, far n={n_f})")
    for name in TOLERANCES:
        ps, pf = wilson(sis[name], n_s), wilson(far[name], n_f)
        far_ref = HR_FAR if TOLERANCES[name] is not None else wilson(3, 23)
        ok = overlaps(ps, HR_SISTER) and overlaps(pf, far_ref)
        if ok:
            passed[name].append(lam)
        print(f"  {name:13s} sisters {ps[0]:5.1f}% [{ps[1]:.1f}-{ps[2]:.1f}]  "
              f"far {pf[0]:5.1f}% [{pf[1]:.1f}-{pf[2]:.1f}]  {'PASS' if ok else 'fail'}")

print("\nWinner (smallest passing value) by tolerance:")
for name, lams in passed.items():
    print(f"  {name:13s} {f'{min(lams):.0f} µm' if lams else 'none passes'}")