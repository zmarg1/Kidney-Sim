"""Uncoupled full-kidney control: swing, frequency and TGF-peak reports.
Reads saved results only, no simulation."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from network import load_run, oscillation_stats, TGF_BAND, NL_PER_S_TO_ML_PER_MIN

OUT = "results/KSABT_seed0_D530_P16.9_uncoupled_Tspread0.1"
run = load_run(OUT)
t = run["t"]
fs = 1 / (t[1] - t[0])

# Swing and frequency reports
amp, osc, f = oscillation_stats(run)
mean_Pa = run["Pa"].mean(axis=0)
n = osc.sum()
small = osc & (amp < 0.3)
out_band = osc & ((f < TGF_BAND[0]) | (f > TGF_BAND[1]))
print(f"Oscillating: {n}")
print(f"  swing < 0.3 kPa: {small.sum()} ({100 * small.sum() / n:.0f}%)")
print(f"  peak outside TGF band: {out_band.sum()} ({100 * out_band.sum() / n:.0f}%)")
print("  mean Pa of oscillating, 5/50/95%: "
      + ", ".join(f"{p:.2f}" for p in np.percentile(mean_Pa[osc], [5, 50, 95])) + " kPa")
print(f"  mean radius r below 11.6 kPa: {run['r'][:, mean_Pa < 11.6].mean():.2f}")

# Whole-kidney TGF peak
rbf = (run["total_F_eff"] + run["total_F_filt"]) * NL_PER_S_TO_ML_PER_MIN
sos = butter(2, TGF_BAND, btype="band", fs=fs, output="sos")
band = sosfiltfilt(sos, rbf - rbf.mean())
print(f"Band SD (primary): {100 * band.std() / rbf.mean():.4f}% of mean flow")
fw, psd = welch(rbf - rbf.mean(), fs=fs, nperseg=256)
tgf = (fw >= TGF_BAND[0]) & (fw <= TGF_BAND[1])
bg = ((fw >= 0.005) & (fw < TGF_BAND[0])) | ((fw > TGF_BAND[1]) & (fw <= 0.08))
print(f"Peak-to-background (secondary): {psd[tgf].max() / np.median(psd[bg]):.2f}")