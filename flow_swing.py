"""Whole-kidney blood flow swing vs Holstein-Rathlou 1991 (validation).
Reads finished runs only. Copies each run folder's nephron_settings.json into
the nephron module before recomputing per-nephron flow, so flows match the run.
TGF band 0.015-0.05 Hz (same as analyse_run).
  swing   = SD of band-passed total blood flow, % of mean
  p2p     = 2*sqrt(2)*SD, sine-equivalent peak-to-peak (what an eye sees)
  ceiling = sum of each nephron's own band SD = every nephron exactly in step
            (strict upper bound, triangle inequality)
  chance  = sqrt(sum of band variances) = random timing
Per-nephron blood flow = efferent flow + filtration from saved Pt, r, Pa
(same equations as nephron_outputs). Their sum must match the saved total.
"""
import os, json
import numpy as np
from scipy.signal import butter, sosfiltfilt
from tqdm import tqdm
import nephron
import network

RUNS = {
    "uncoupled": "results/KSABT_seed0_D530_P16.9_uncoupled_Tspread0.1",
    "A-175":     "results/KSABT_seed0_D530_P16.9_coupled-deviation-g0.0085-s1-c0.0001_Tspread0.1",
}
BAND = (0.015, 0.05)   # Hz, pre-set TGF band
TRIM = 100             # s cut from each end after filtering (edge effects)
BLOCK = 2000           # nephrons per block (memory)
HR_LIMIT = 1.0         # % of mean, peak-to-peak; H-R 1991 Fig 1 right, by eye


def use_run_settings(folder):
    with open(os.path.join(folder, "nephron_settings.json")) as f:
        s = json.load(f)
    for k, v in s.items():
        setattr(nephron, k, v)
    print("  nephron settings from folder:", s)


def band(x, fs):
    sos = butter(4, BAND, btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=0)[TRIM:-TRIM]


def analyse(name, folder):
    print(f"\n{name}: {folder}")
    use_run_settings(folder)
    run = network.load_run(folder)
    t = run["t"]
    fs = 1 / (t[1] - t[0])
    n = run["Pt"].shape[1]

    total_saved = (run["total_F_eff"] + run["total_F_filt"]).astype(float)
    mean = total_saved.mean()
    total_new = np.zeros(len(t))
    sd_i = np.zeros(n)
    amp = run["Pt"].max(axis=0) - run["Pt"].min(axis=0)

    for a in tqdm(range(0, n, BLOCK), desc="  nephron blocks"):
        b = slice(a, min(a + BLOCK, n))
        Pt = run["Pt"][:, b].astype(float)
        r = run["r"][:, b].astype(float)
        Pa = run["Pa"][:, b].astype(float)
        Ra = nephron.afferent_resistance(r)
        Ce = nephron.efferent_protein(Pt, Ra, Pa)
        Pg = nephron.glomerular_pressure(Ce, Pt)
        q = nephron.efferent_flow(Pg) + nephron.filtration(Ce, Pa, Pg, Ra)
        total_new += q.sum(axis=1)
        sd_i[b] = band(q - q.mean(axis=0), fs).std(axis=0)

    sd_saved = band(total_saved - mean, fs).std()
    sd_new = band(total_new - total_new.mean(), fs).std()
    osc = amp > 0.05
    res = {
        "swing_sd_pct": 100 * sd_saved / mean,
        "p2p_pct": 100 * 2 * np.sqrt(2) * sd_saved / mean,
        "chance_sd_pct": 100 * np.sqrt((sd_i ** 2).sum()) / mean,
        "ceiling_sd_pct": 100 * sd_i.sum() / mean,
        "ceiling_p2p_pct": 100 * 2 * np.sqrt(2) * sd_i.sum() / mean,
        "ceiling_osc_only_p2p_pct": 100 * 2 * np.sqrt(2) * sd_i[osc].sum() / mean,
        "n_osc": int(osc.sum()), "n": n,
    }
    mean_err = abs(total_new.mean() - mean) / mean
    sd_err = abs(sd_new - sd_saved) / sd_saved
    print(f"  sanity: mean flow differs by {100*mean_err:.4f}%, band SD by {100*sd_err:.1f}%"
          f"  -> {'OK' if mean_err < 1e-3 and sd_err < 0.05 else 'MISMATCH, do not use'}")
    print(f"  mean blood flow {mean * network.NL_PER_S_TO_ML_PER_MIN:.2f} mL/min; "
          f"oscillating {res['n_osc']} of {n}")
    for k, v in res.items():
        if k.endswith("pct"):
            print(f"  {k:26s} {v:.4f}")
    return res


if __name__ == "__main__":
    out = {name: analyse(name, folder) for name, folder in RUNS.items()}
    lo, mid = out["uncoupled"]["p2p_pct"], out["A-175"]["p2p_pct"]
    hi = out["A-175"]["ceiling_p2p_pct"]
    print("\n=== Result (peak-to-peak, % of mean) ===")
    print(f"floor (uncoupled) {lo:.3f} | A-175 {mid:.3f} | ceiling (all in step) {hi:.3f} | H-R limit {HR_LIMIT}")
    print(f"Test can tell (ceiling > limit): {'YES' if hi > HR_LIMIT else 'NO, uninformative'}")
    print(f"A-175 under H-R limit: {'PASS' if mid < HR_LIMIT else 'FAIL'}")
    print(f"Position floor->ceiling, log scale (report only): "
          f"{np.log(mid / lo) / np.log(hi / lo):.2f}")
    with open("results/flow_swing_HR1991.json", "w") as f:
        json.dump(out, f, indent=2)