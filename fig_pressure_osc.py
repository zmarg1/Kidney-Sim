"""Share of nephrons oscillating vs root pressure (paper figures fig_pressure_osc*).
 
Runs the tree with its nephrons (no myogenic response, no coupling) over a range of
root pressures, for two tree sizes and two vessel-length rules:
  40 µm tree (~11 nephrons), root 8.0-16.5 kPa in 0.5 kPa steps
  full tree (530 µm, ~27,600 nephrons), root 13.3-21 kPa (P_FULL)
  lengths "element" (original Postnov rule) and "piece" (corrected; see trees.py)
Each run: KSABT seed 0, settle 300 s, record 300 s. A nephron counts as oscillating
if its tubular pressure swings > 0.05 kPa over the recording (network.oscillation_stats).
 
Checks
------
1. No NaN in Pa, Pt or r in any run.
2. Full tree, corrected lengths, 15.47 kPa: mean Pg 40-49 mmHg and flow 2.1-3.7 nL/s
   (Myers et al. 1975 range; the same run as myers_check_uncoupled.py).
 
Usage
-----
python fig_pressure_osc.py
Time: 40 µm runs take a few minutes in total; the 14 full-tree runs ~13 min each (~3 h).
Each run has its own folder in results/; rerunning skips finished runs and resumes
unfinished ones.
 
Output
------
results/fig_pressure_osc.csv               one row per run
figures/fig_pressure_osc_submission.png        original lengths
figures/fig_pressure_osc_fixed_submission.png  original and corrected lengths
"""
 
import csv
import os
 
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
 
import nephron
import network
import trees
from analysis import mean_nephron_quantities
 
# Model settings, set explicitly: the published nephron, no myogenic response
nephron.MYO_STRENGTH = 0.0
nephron.MYO_SENSE = "inlet"
nephron.MYO_COMBINE = "add"
 
P_40 = [round(p, 2) for p in np.arange(8.0, 16.51, 0.5)]   # root pressures, 40 µm tree [kPa]
P_FULL = [13.3, 14.0, 15.47, 16.9, 18.0, 19.5, 21.0]       # root pressures, full tree [kPa]
RUNS = ([(rule, 40, p) for rule in ("element", "piece") for p in P_40] +
        [(rule, 530, p) for rule in ("piece", "element") for p in P_FULL])
CSV = "results/fig_pressure_osc.csv"
MMHG = 1 / network.KPA_PER_MMHG    # kPa -> mmHg
BP_RANGE = (116, 127)              # rat blood pressure range shaded in the figure [mmHg]
 
 
def folder(rule, d, p):
    """Output folder of one run."""
    return f"results/oscvsP_KSABT-len{rule}_seed0_D{d}_P{p:g}_uncoupled_share0_settle300_rec300"
 
 
# --- Runs ---
os.makedirs("results", exist_ok=True)
rows = []
for rule, d, p in tqdm(RUNS, desc="runs"):
    trees.LENGTH_RULE = rule
    out = network.run_full_kidney(model="KSABT", seed=0, d_initial=d, p_root=p, T_spread=0.1,
                                  t_settle=300.0, t_record=300.0, chunk=100.0, dt_save=1.0,
                                  out_dir=folder(rule, d, p))
    run = network.load_run(out)
    no_nan = all(np.isfinite(run[k]).all() for k in ("Pa", "Pt", "r"))
    _, oscillating, _ = network.oscillation_stats(run)
    Q, Pg = mean_nephron_quantities(run)
    rows.append(dict(lengths="old" if rule == "element" else "new", D_root=d, p_root_kPa=p,
                     oscillating_pct=round(100 * oscillating.mean(), 2),
                     n_nephrons=len(oscillating),
                     mean_Pa_mmHg=round(run["Pa"].mean() * MMHG, 2),
                     mean_Pg_mmHg=round(Pg.mean() * MMHG, 2), mean_flow_nLs=round(Q.mean(), 3),
                     no_nan="PASS" if no_nan else "FAIL"))
    tqdm.write(f"{rule:7s} D{d} {p:5.2f} kPa: oscillating {rows[-1]['oscillating_pct']}%  "
               f"Pg {rows[-1]['mean_Pg_mmHg']} mmHg  flow {rows[-1]['mean_flow_nLs']} nL/s")
    with open(CSV, "w", newline="") as f:      # saved after every run
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
 
# --- Checks ---
print(f"\n1. No NaN in all {len(rows)} runs: "
      f"{'PASS' if all(r['no_nan'] == 'PASS' for r in rows) else 'FAIL'}")
m = next(r for r in rows if r["lengths"] == "new" and r["D_root"] == 530
         and r["p_root_kPa"] == 15.47)
ok = 40 <= m["mean_Pg_mmHg"] <= 49 and 2.1 <= m["mean_flow_nLs"] <= 3.7
print(f"2. Full tree, 15.47 kPa: Pg {m['mean_Pg_mmHg']} mmHg, flow {m['mean_flow_nLs']} nL/s: "
      f"{'PASS' if ok else 'FAIL'}")
 
# --- Figures ---
os.makedirs("figures", exist_ok=True)
style = {(40, "new"): ("tab:blue", "-", "40 µm tree, corrected lengths"),
         (40, "old"): ("tab:blue", "--", "40 µm tree, original lengths"),
         (530, "new"): ("tab:orange", "-", "Full tree, corrected lengths"),
         (530, "old"): ("tab:orange", "--", "Full tree, original lengths")}
for which, fname in ((("old",), "fig_pressure_osc_submission.png"),
                     (("old", "new"), "fig_pressure_osc_fixed_submission.png")):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.axvspan(BP_RANGE[0] * network.KPA_PER_MMHG, BP_RANGE[1] * network.KPA_PER_MMHG,
               color="0.9", zorder=0, label="Experimental rat BP range")
    for (d, lengths), (color, ls, label) in style.items():
        if lengths not in which:
            continue
        points = sorted((r["p_root_kPa"], r["oscillating_pct"]) for r in rows
                        if r["D_root"] == d and r["lengths"] == lengths)
        if len(which) == 1:      # one length rule: solid lines, no rule in the label
            ls, label = "-", label.split(",")[0]
        ax.plot(*zip(*points), ls, color=color, marker="o", ms=4, label=label)
    ax.set_xlabel("Tree root pressure (kPa)")
    ax.set_ylabel("Nephrons oscillating (%)")
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20))
    ax.legend(frameon=False, fontsize=8, handlelength=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join("figures", fname), dpi=200)
    plt.close(fig)
    print("Saved figures/" + fname)
 