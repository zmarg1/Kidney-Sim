"""Myogenic response OFF vs ON in the full tree (paper figure fig_autoregulation_submission).
 
Full KSABT tree (530 µm root, corrected lengths), seed 0, root 16.9 kPa (127 mmHg),
no coupling. Two runs:
  OFF: the published nephron. Settle 300 s, record 300 s. The same run (same folder)
       as the 16.9 kPa full-tree point of fig_pressure_osc.py; reused if already done.
  ON:  myogenic response on (see nephron.py): strength 0.8, sensing the mean
       arteriole pressure, added to the TGF activation. Settle 1000 s, record 300 s.
       Longer settle because with the myogenic response a nephron's rhythm can fade
       slowly (single nephron at Pa 12.0 kPa: swing 0.065 kPa at 300-600 s, ~0 after
       2000 s), so 300 s would count fading nephrons as oscillating.
 
Figure (paper): every nephron's oscillation amplitude (peak-to-peak tubular pressure) vs
its own mean Pa, OFF and ON. Grey band: measured amplitude, 0.3-0.6 kPa peak-to-peak
(Holstein-Rathlou 1987, Fig 3); a size reference only, not measured across pressures.
 
Optional figure (commented out at the end): tubular pressure of one nephron, OFF and ON,
over each 300 s recording. The nephron shown is the one with the largest swing with the
myogenic response ON (its best case in the tree). Grey strips: where peaks and troughs
of a measured swing land, centred on each trace.
 
Checks
------
1. ON run has no NaN in Pa, Pt or r.
2. OFF run matches fig_pressure_osc.py at 16.9 kPa: 39.2 % oscillating (within 0.1 point).
Also printed, OFF vs ON (no pass rule): % oscillating (swing > 0.05 kPa), % swinging
>= 0.3 kPa, % of oscillating nephrons still fading (swing in the last 100 s more than
10 % below the first 100 s), mean Pa, mean blood flow per nephron, mean Pg.
 
Usage
-----
python fig_autoreg.py
Time: OFF ~13 min (skipped if fig_pressure_osc.py has run), ON ~30-45 min. Rerunning
resumes unfinished runs and skips finished ones.
 
Output
------
figures/fig_autoregulation_submission.png   (scatter)
figures/fig_autoregulation_trace.png        (trace; only if uncommented)
 
Reference
---------
Holstein-Rathlou N-H (1987) Pflügers Arch 408:438-443. Fig 3: swings of ~2-5 mmHg
(~0.3-0.7 kPa) peak-to-peak, read by eye from the traces.
"""
 
import os
 
import matplotlib.pyplot as plt
import numpy as np
 
import nephron
import network
import trees
from analysis import mean_nephron_quantities
 
P_ROOT = 16.9          # root pressure [kPa]
D_ROOT = 530           # root diameter [µm], full tree
T_RECORD = 300.0       # recording time, both runs [s]
T_SETTLE_OFF = 300.0   # settling time [s]
T_SETTLE_ON = 1000.0   # settling time [s], see docstring
SWING_OSC = 0.05       # smallest swing counted as oscillating [kPa]
SWING_REAL = (0.3, 0.6)   # measured swing, peak-to-peak (Holstein-Rathlou 1987, Fig 3) [kPa]
OFF_PCT = 39.2         # % oscillating at 16.9 kPa in fig_pressure_osc.py
MMHG = 1 / network.KPA_PER_MMHG
 
OFF_DIR = (f"results/oscvsP_KSABT-lenpiece_seed0_D{D_ROOT}_P{P_ROOT:g}"
           f"_uncoupled_share0_settle{T_SETTLE_OFF:g}_rec{T_RECORD:g}")
ON_DIR = (f"results/oscvsP_KSABT-lenpiece_seed0_D{D_ROOT}_P{P_ROOT:g}"
          f"_uncoupled_myo0.8mean_share0_settle{T_SETTLE_ON:g}_rec{T_RECORD:g}")
 
 
def run(myo, sense, t_settle, out_dir):
    """Run (or reload) the full tree with the given myogenic settings; returns the saved run."""
    trees.LENGTH_RULE = "piece"
    nephron.MYO_STRENGTH = myo
    nephron.MYO_SENSE = sense
    nephron.MYO_COMBINE = "add"
    out = network.run_full_kidney(model="KSABT", seed=0, d_initial=D_ROOT, p_root=P_ROOT,
                                  T_spread=0.1, t_settle=t_settle, t_record=T_RECORD,
                                  chunk=100.0, dt_save=1.0, out_dir=out_dir)
    return network.load_run(out)
 
 
def summary(run):
    """Numbers reported for one run (see docstring)."""
    amp, osc, _ = network.oscillation_stats(run, threshold=SWING_OSC)
    Q, Pg = mean_nephron_quantities(run)
    t = run["t"] - run["t"][0]
    swing_first = np.ptp(run["Pt"][t < 100], axis=0)
    swing_last = np.ptp(run["Pt"][t >= t[-1] - 100], axis=0)
    fading = osc & (swing_last < 0.9 * swing_first)
    return dict(osc_pct=100 * osc.mean(), real_pct=100 * (amp >= SWING_REAL[0]).mean(),
                fading_pct=100 * fading.sum() / max(osc.sum(), 1),
                Pa_mmHg=run["Pa"].mean() * MMHG, flow=Q.mean(), Pg_mmHg=Pg.mean() * MMHG,
                no_nan=all(np.isfinite(run[k]).all() for k in ("Pa", "Pt", "r")))
 
 
# --- Runs ---
off = run(0.0, "inlet", T_SETTLE_OFF, OFF_DIR)    # published nephron (sense has no effect)
on = run(0.8, "mean", T_SETTLE_ON, ON_DIR)
s_off, s_on = summary(off), summary(on)
 
# --- Checks and numbers ---
print(f"\n=== Myogenic OFF vs ON, full tree, root {P_ROOT} kPa ===")
print(f"1. ON run, no NaN: {'PASS' if s_on['no_nan'] else 'FAIL'}")
ok = abs(s_off["osc_pct"] - OFF_PCT) <= 0.1
print(f"2. OFF oscillating {s_off['osc_pct']:.1f}% (expected {OFF_PCT}%): {'PASS' if ok else 'FAIL'}")
print(f"\n{'':36s}{'OFF':>9s}{'ON':>9s}")
for label, key, fmt in (("Oscillating, swing > 0.05 kPa (%)", "osc_pct", "{:9.1f}"),
                        ("Swing >= 0.3 kPa (%)", "real_pct", "{:9.1f}"),
                        ("Still fading (% of oscillating)", "fading_pct", "{:9.1f}"),
                        ("Mean nephron Pa (mmHg)", "Pa_mmHg", "{:9.1f}"),
                        ("Mean blood flow per nephron (nL/s)", "flow", "{:9.2f}"),
                        ("Mean Pg (mmHg)", "Pg_mmHg", "{:9.1f}")):
    print(f"{label:36s}" + fmt.format(s_off[key]) + fmt.format(s_on[key]))
 
# --- Figure (paper): every nephron's oscillation amplitude vs its own Pa, OFF and ON ---
os.makedirs("figures", exist_ok=True)
fig, ax = plt.subplots(figsize=(7, 4))
ax.axhspan(*SWING_REAL, color="0.88", zorder=0,
           label="Experimental amplitude range")  # Holstein-Rathlou 1987, Fig 3
for r, key, color in ((off, "OFF", "tab:blue"), (on, "ON", "tab:red")):
    ax.scatter(r["Pa"].mean(axis=0), np.ptp(r["Pt"], axis=0), s=2, alpha=0.25,
               color=color, lw=0, rasterized=True)
    ax.scatter([], [], s=15, color=color, label=f"Myogenic {key}")
ax.set(xlabel="Pa (kPa)", ylabel="Oscillation amplitude, peak-to-peak (kPa)", ylim=(0, None))
ax.legend(loc="upper right", fontsize=9, frameon=False)
fig.tight_layout()
fig.savefig("figures/fig_autoregulation_submission.png", dpi=200)
print("Saved figures/fig_autoregulation_submission.png")
 
# --- Optional figure: one nephron, OFF and ON (not run; uncomment to make it) ---
# swing_on = np.ptp(on["Pt"], axis=0)
# k = int(np.argmax(swing_on))                       # largest swing with myogenic ON
# print(f"\nNephron shown: {k}; mean Pa OFF {off['Pa'][:, k].mean():.2f} kPa, "
#       f"ON {on['Pa'][:, k].mean():.2f} kPa; swing OFF {np.ptp(off['Pt'][:, k]):.3f}, "
#       f"ON {swing_on[k]:.3f} kPa")
#
# fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, sharey=True)
# for ax, (r, key, color) in zip(axes, ((off, "OFF", "tab:blue"), (on, "ON", "tab:red"))):
#     t = (r["t"] - r["t"][0]) / 60
#     Pt = r["Pt"][:, k].astype(float)
#     mid = 0.5 * (Pt.max() + Pt.min())
#     for sign in (1, -1):
#         ax.axhspan(mid + sign * SWING_REAL[0] / 2, mid + sign * SWING_REAL[1] / 2,
#                    color="0.85", zorder=0)
#     ax.plot(t, Pt, color=color, lw=2)
#     ax.set_ylabel("Tubular pressure (kPa)")
#     ax.set_title(f"Myogenic {key}", loc="left", fontsize=11)
# axes[1].set_xlabel("Time (min)")
# axes[1].set_xlim(0, 5)
# fig.tight_layout(rect=(0, 0.05, 1, 1))
# fig.savefig("figures/fig_autoregulation_trace.png", dpi=200)
# print("Saved figures/fig_autoregulation_trace.png")
 