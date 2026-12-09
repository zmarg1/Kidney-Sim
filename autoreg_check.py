"""Quick check: does the full tree (corrected lengths, myogenic off) autoregulate?
Reads the Fig 1 table; no new runs. AI = % change in mean flow / % change in root pressure
(0 = flat, regulated; 1 = flow follows pressure). Kind: comparison with data.
Pass/fail, written before: regulates if AI < 0.5 from 116 to 158 mmHg (15.47 -> 21 kPa),
inside the rat range 90-180 mmHg (Holstein-Rathlou 1991, p. F53). Prediction: AI ~0.8-1.
"""
import csv, os

path = next(p for p in ("results/fig_pressure_osc.csv", "../results_archive/fig1_uncoupled.csv")
            if os.path.exists(p))
rows = [r for r in csv.DictReader(open(path)) if r["lengths"] == "new" and r["D_root"] == "530"]
pts = sorted((float(r["p_root_kPa"]), float(r["mean_flow_nLs"])) for r in rows)
ai = lambda a, b: ((b[1] - a[1]) / a[1]) / ((b[0] - a[0]) / a[0])

print(f"{path}\n{'root (mmHg)':>18s} {'flow (nL/s)':>12s} {'AI':>6s}")
for a, b in zip(pts, pts[1:]):
    print(f"{a[0]*7.5:7.0f} -> {b[0]*7.5:4.0f} {a[1]:6.2f} -> {b[1]:4.2f} {ai(a, b):6.2f}")
lo, hi = dict(pts)[15.47], dict(pts)[21.0]
overall = ai((15.47, lo), (21.0, hi))
print(f"\n116 -> 158 mmHg: AI {overall:.2f}  ->  {'regulates' if overall < 0.5 else 'does NOT regulate'}")