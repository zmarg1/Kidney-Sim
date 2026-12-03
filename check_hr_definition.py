"""POST-HOC check, added 30 Nov AFTER seeing the 21 kPa sister result (60%, FAIL).
Applies Holstein-Rathlou's (1987) own definition of "synchronised" to our pairs:
frequencies differ by <= 0.05 cycles/min AND oscillations in phase.
HR 1987: 29 of 33 group A pairs (88%); 3 of 23 group B pairs (13%) within 0.05.
"In phase" (our operational choice, set before running this): mean phase
difference within +/-45 degrees. HR judged phase from traces by eye.
Our frequency resolution: 1/1800 s = 0.033 cycles/min (zero-padded FFT), finer than 0.05.
This changes the MEASUREMENT, not the model. The pre-set result (60%, FAIL) stands."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
from network import (load_run, oscillation_stats, TGF_BAND,
                     vascular_distance_setup, path_length)
from trees import VascularTree
from pooled_sweep import wilson, FAR

RUNS = {"uncoupled 21 kPa": "results/KSABT_seed0_D530_P21_uncoupled_Tspread0.1",
        "A-150 21 kPa": "results/KSABT_seed0_D530_P21_coupled-deviation-g0.0163-s1-c0.0001_Tspread0.1"}
DF_MAX = 0.05                 # cycles/min (HR 1987)
PHASE_MAX = np.pi / 4         # in phase: |mean phase difference| <= 45 degrees

def phases_and_freqs(run, threshold=0.05, batch=500):
    """Phase and dominant frequency (cycles/min) of each oscillating nephron,
    same method as full_kidney_pairs."""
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
    return osc, phase, freq

def hr_synchronised(i, j, phase, freq):
    """Per pair: True if |df| <= DF_MAX and |mean phase difference| <= PHASE_MAX."""
    df_ok = np.abs(freq[i] - freq[j]) <= DF_MAX
    mean_diff = np.angle(np.mean(np.exp(1j * (phase[:, i].astype(float) - phase[:, j])), axis=0))
    return df_ok, df_ok & (np.abs(mean_diff) <= PHASE_MAX)

tree = VascularTree(seed=0, model="KSABT", d_initial=530)
tree.grow_tree()
dist, depth = vascular_distance_setup(tree)
all_origin = tree.parent_ids[np.flatnonzero(tree.is_aa)]

print(__doc__.splitlines()[0])
for label, folder in RUNS.items():
    osc, phase, freq = phases_and_freqs(load_run(folder))
    origin = all_origin[osc]

    # Sister pairs: same origin vessel, both oscillating
    order = np.argsort(origin, kind="stable")
    si, sj = [], []
    groups = np.split(order, np.flatnonzero(np.diff(origin[order])) + 1)
    for g in groups:
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                si.append(g[a]); sj.append(g[b])
    si, sj = np.array(si, dtype=int), np.array(sj, dtype=int)

    # Far pairs: random sample, kept if d >= FAR
    rng = np.random.default_rng(0)
    i = rng.integers(0, len(osc), 20000)
    j = rng.integers(0, len(osc), 20000)
    keep = i != j
    i, j = i[keep], j[keep]
    d = np.array([path_length(origin[a], origin[b], tree.parent_ids, dist, depth)
                  for a, b in zip(i, j)])
    fi, fj = i[d >= FAR], j[d >= FAR]

    print(f"\n{label}")
    for name, (a, b), hr_ref in (("sisters", (si, sj), "HR group A: 29/33 = 88% [73-95]"),
                                 ("far", (fi, fj), "HR group B: 3/23 = 13% within 0.05")):
        df_ok, sync = hr_synchronised(a, b, phase, freq)
        p1, p2 = wilson(int(df_ok.sum()), len(a)), wilson(int(sync.sum()), len(a))
        print(f"  {name:8s} n={len(a):5d} | within 0.05 c/min: {p1[0]:5.1f}% [{p1[1]:.1f}-{p1[2]:.1f}] "
              f"| and in phase: {p2[0]:5.1f}% [{p2[1]:.1f}-{p2[2]:.1f}]   ({hr_ref})")