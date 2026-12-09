"""Validation of the full-kidney model against rat measurements.
 
Full KSABT tree (530 µm root, corrected lengths "piece"), seeds 0-4, steady state
with nephrons at rest (no time simulation). Nothing in the model is fitted to
these data.
 
myers_check    : mean glomerular pressure and nephron blood flow vs Myers et al. (1975)
kallskog_check : low end of nephron arterial pressure vs Källskog et al. (1976)
 
Usage: python validation.py   (both checks; ~20 s)
 
References
----------
Myers BD, Deen WM, Robertson CR, Brenner BM (1975) Circ Res 36:425-435.
Källskog Ö, Lindbom LO, Ulfendahl HR, Wolgast M (1976) Pflügers Arch 363:205-210.
"""
 
import numpy as np
 
import nephron
import network
import trees
from analysis import steady_state_flows
from trees import VascularTree
 
SEEDS = range(5)
MMHG = 1 / network.KPA_PER_MMHG     # kPa -> mmHg
 
 
def set_model():
    """Model settings used here, set explicitly: corrected lengths, published nephron."""
    trees.LENGTH_RULE = "piece"
    nephron.MYO_STRENGTH = 0.0
 
 
def full_tree(seed):
    """Grown full KSABT tree (530 µm root)."""
    tree = VascularTree(seed=seed, model="KSABT", d_initial=530)
    tree.grow_tree()
    return tree
 
 
def myers_check(seeds=SEEDS, p_root=116 * network.KPA_PER_MMHG):
    """Glomerular pressure and nephron blood flow vs Myers et al. (1975).
 
    Root pressure 116 mmHg (Myers' mean arterial pressure). A seed passes if mean
    glomerular pressure Pg is 40-49 mmHg AND mean blood flow per nephron is
    2.1-3.7 nL/s (Myers' measured ranges; means 43.7 mmHg and 2.75 nL/s).
    Overall pass if at least 4 of 5 seeds pass. Prints per-seed values and
    mean ± SD over seeds (sample SD).
 
    Returns
    -------
    passed : bool
    """
    set_model()
    print(f"=== Myers 1975: Pg 40-49 mmHg and flow 2.1-3.7 nL/s, root {p_root * MMHG:.0f} mmHg ===")
    counts, pg_means, flow_means, n_pass = [], [], [], 0
    for seed in seeds:
        Q, Pa, Pg, n_iter = steady_state_flows(full_tree(seed), p_root)
        pg, q = Pg.mean() * MMHG, Q.mean()
        ok = 40 <= pg <= 49 and 2.1 <= q <= 3.7
        n_pass += ok
        counts.append(len(Q)); pg_means.append(pg); flow_means.append(q)
        print(f"seed {seed}: nephrons {len(Q)}  Pg {pg:.1f} mmHg  flow {q:.2f} nL/s  "
              f"Pa {Pa.mean() * MMHG:.1f} mmHg (5%: {np.percentile(Pa, 5) * MMHG:.1f})  "
              f"total {Q.sum() * network.NL_PER_S_TO_ML_PER_MIN:.2f} ml/min  "
              f"{'PASS' if ok else 'FAIL'}  [iterations {n_iter}]")
    print(f"Mean ± SD: nephrons {np.mean(counts):.0f} ± {np.std(counts, ddof=1):.0f}, "
          f"Pg {np.mean(pg_means):.1f} ± {np.std(pg_means, ddof=1):.1f} mmHg, "
          f"flow {np.mean(flow_means):.2f} ± {np.std(flow_means, ddof=1):.2f} nL/s")
    passed = n_pass >= 4
    print(f"OVERALL: {n_pass} of {len(seeds)} pass -> {'PASS' if passed else 'FAIL'}\n")
    return passed
 
 
def kallskog_check(seeds=SEEDS, p_root=16.9):
    """Low end of nephron arterial pressure vs Källskog et al. (1976).
 
    Källskog et al. measured 85 mmHg at the last branch point of the interlobular
    artery, where arterioles leave for the most superficial glomeruli (p. 206),
    with systemic pressure 125-130 mmHg (p. 208); deeper glomeruli get higher
    pressure. So 85 mmHg is compared with the low end (5th percentile) of the
    nephron arterial pressure Pa, not the mean. Root 127 mmHg (16.9 kPa).
    Nephrons are fixed resistances (network.steady_state_pressures defaults).
    A seed passes if the 5th percentile of Pa is 75-95 mmHg. Prints per-seed
    values and mean ± SD of the low end (sample SD).
    """
    set_model()
    Ra = float(nephron.afferent_resistance(1.0))
    Pg = 6.7                         # same as steady_state_pressures' default [kPa]
    print(f"=== Källskog 1976: 5th percentile of Pa 75-95 mmHg, root {p_root * MMHG:.0f} mmHg ===")
    lows = []
    for seed in seeds:
        _, Pa = network.steady_state_pressures(full_tree(seed), p_root=p_root)
        pa = Pa * MMHG
        Q = (Pa - Pg) / Ra
        low = np.percentile(pa, 5)
        lows.append(low)
        print(f"seed {seed}: low end (5%) {low:5.1f} mmHg, mean Pa {pa.mean():5.1f} mmHg "
              f"[95%: {np.percentile(pa, 95):.0f}]  nephron flow {Q.mean():.2f} nL/s  "
              f"total {Q.sum() * network.NL_PER_S_TO_ML_PER_MIN:.1f} ml/min  "
              f"{'PASS' if 75 <= low <= 95 else 'FAIL'}")
    print(f"Mean ± SD of low end: {np.mean(lows):.1f} ± {np.std(lows, ddof=1):.1f} mmHg\n")
 
 
if __name__ == "__main__":
    myers_check()
    kallskog_check()
 