"""Does nephron-to-nephron variation in oscillation frequency match
Holstein-Rathlou (1987)? Target: within-kidney SD of TGF frequency = 6.9% of the mean.

1. period_vs_delay: sensitivity S = d ln(period) / d ln(T) of one uncoupled
   nephron at one pressure (as in the original calibration).
2. kidney_sample: a random sample of nephrons from the full KSABT kidney, each
   uncoupled, with its own inlet pressure and its own TGF delay. Pressures come
   from the end state of the full-kidney autoregulation run at the same root
   pressure (same tree, seed and delays), not from the quick steady-state
   estimate, which treats all nephrons as relaxed and misses the low-pressure tail.
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
from tqdm import tqdm

import nephron
from nephron import nephron_rhs, INITIAL_STATE, T_DELAY
from trees import VascularTree
from network import NephronNetwork, KPA_PER_MMHG

TARGET = 0.069          # within-kidney frequency SD, relative (Holstein-Rathlou 1987)
MEASURED_PERIOD = 60 / 2.03
AUTOREG_DIR = "results/autoregulation_myo_inlet080_art053"


def oscillation_period(Pa, T, t_settle=600, t_record=600):
    """Mean period [s] of one uncoupled nephron at inlet pressure Pa [kPa] and
    TGF delay T [s]; NaN if it does not oscillate or the solver fails."""
    sol = solve_ivp(nephron_rhs, (0, t_settle + t_record), INITIAL_STATE,
                    args=(Pa, None, T), method="Radau",
                    t_eval=np.arange(t_settle, t_settle + t_record, 0.1),
                    rtol=1e-8, atol=1e-10)
    if not sol.success:
        return np.nan
    peaks, _ = find_peaks(sol.y[0], prominence=0.01)     # tubular pressure maxima
    if len(peaks) < 3:
        return np.nan
    return float(np.mean(np.diff(sol.t[peaks])))


def period_vs_delay(Pa, rel_changes=np.linspace(-0.2, 0.2, 9),
                    filename="figures/period_vs_T_new_nephron.png"):
    """Sensitivity S = d ln(period) / d ln(T) at one pressure Pa [kPa]."""
    T_values = T_DELAY * (1 + rel_changes)
    periods = np.array([oscillation_period(Pa, T) for T in tqdm(T_values, desc="Delay sweep")])
    ok = ~np.isnan(periods)
    S = np.polyfit(np.log(T_values[ok]), np.log(periods[ok]), 1)[0]

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(T_values, periods, "o-", label=f"model (S = {S:.2f})")
    ax.axhline(MEASURED_PERIOD, color="grey", ls="--",
               label="measured mean (Holstein-Rathlou 1987)")
    ax.set(xlabel="TGF delay T (s)", ylabel="Oscillation period (s)",
           title=f"Period vs T, Pa = {Pa:.2f} kPa ({Pa / KPA_PER_MMHG:.0f} mmHg)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.show()

    print(f"1. Sensitivity at Pa = {Pa:.2f} kPa: S = {S:.2f} "
          f"({ok.sum()}/{len(ok)} delays oscillating)")
    print(f"   Delay alone, T spread 10%: frequency SD ~ {S * 0.1:.1%} "
          f"(T spread needed for {TARGET:.1%}: {TARGET / S:.3f})")
    return S


def kidney_sample(p_root_mmHg=140, n_sample=60, seed=0, T_spread=0.1,
                  filename="figures/period_spread_kidney_sample.png"):
    """Periods of a random sample of nephrons from the full kidney, each with
    its own inlet pressure (from the autoregulation run) and TGF delay."""
    start = time.time()
    tree = VascularTree(seed=seed, model="KSABT", d_initial=530)
    tree.grow_tree()
    p_root = p_root_mmHg * KPA_PER_MMHG
    net = NephronNetwork(tree, p_root=p_root, gamma=None, seed=seed, T_spread=T_spread)
    print(f"Tree built: {net.n_nephrons} nephrons ({(time.time() - start) / 60:.1f} min)",
          flush=True)

    # Each nephron's inlet pressure at the end of the full-kidney run at this root pressure
    y_end = np.load(os.path.join(AUTOREG_DIR, f"P{p_root_mmHg}.npz"))["y_end"]
    P, _ = net.split(y_end)
    Pa_all = P[net.nephron_node]
    Pa_med = np.median(Pa_all)
    print(f"Inlet Pa at root {p_root_mmHg} mmHg (full-kidney run): median "
          f"{Pa_med / KPA_PER_MMHG:.0f} mmHg ({Pa_med:.2f} kPa), mean "
          f"{Pa_all.mean() / KPA_PER_MMHG:.0f}, 5-95% "
          f"{np.percentile(Pa_all, 5) / KPA_PER_MMHG:.0f}-"
          f"{np.percentile(Pa_all, 95) / KPA_PER_MMHG:.0f} mmHg", flush=True)

    rng = np.random.default_rng(seed)
    idx = rng.choice(net.n_nephrons, n_sample, replace=False)
    Pa, T = Pa_all[idx], net.T[idx]
    periods = np.array([oscillation_period(p, t)
                        for p, t in tqdm(list(zip(Pa, T)), desc="Own pressure + delay")])

    ok = ~np.isnan(periods)
    freq = 1 / periods[ok]
    rel_sd = freq.std(ddof=1) / freq.mean()

    # Same sample with every nephron at the median pressure: delay effect alone
    periods_T = np.array([oscillation_period(Pa_med, t)
                          for t in tqdm(T, desc="Median pressure, own delay")])
    okT = ~np.isnan(periods_T)
    freq_T = 1 / periods_T[okT]
    rel_sd_T = freq_T.std(ddof=1) / freq_T.mean()

    print(f"\n2. Kidney sample, root {p_root_mmHg} mmHg: {n_sample} nephrons")
    print(f"   Oscillating: {ok.sum()}/{n_sample}; mean period {periods[ok].mean():.1f} s "
          f"(measured {MEASURED_PERIOD:.1f} s)")
    print(f"   Frequency SD, own pressure + own delay: {rel_sd:.1%}   (target {TARGET:.1%})")
    print(f"   Frequency SD, delay only (median pressure): {rel_sd_T:.1%} "
          f"({okT.sum()}/{n_sample} oscillating)")

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(Pa[~ok] / KPA_PER_MMHG, np.full((~ok).sum(), MEASURED_PERIOD), marker="x",
               color="red", label="not oscillating (plotted at measured mean)")
    sc = ax.scatter(Pa[ok] / KPA_PER_MMHG, periods[ok], c=T[ok], cmap="viridis")
    fig.colorbar(sc, label="TGF delay T (s)")
    ax.axhline(MEASURED_PERIOD, color="grey", ls="--", label="measured mean")
    ax.set(xlabel="Inlet pressure Pa (mmHg)", ylabel="Oscillation period (s)",
           title=f"Kidney sample, root {p_root_mmHg} mmHg: frequency SD {rel_sd:.1%}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.show()
    return Pa_med


if __name__ == "__main__":
    print(f"Nephron settings: myogenic {nephron.MYO_STRENGTH} ({nephron.MYO_SENSE}), "
          f"arterial share {nephron.ARTERIAL_SHARE}", flush=True)
    Pa_med = kidney_sample()
    period_vs_delay(Pa_med)