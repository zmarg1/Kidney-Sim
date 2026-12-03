"""Fig 7 (Postnov 2016) with the myogenic response off and on.
EXPLORATION, not the main model. Settings are set explicitly here.
Myogenic ON = our first attempt: Feldberg 1995 linear activation,
strength 0.8, sensing MEAN arteriole pressure, added to TGF, no arterial share."""
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import nephron as nph

PRESSURES = np.arange(8, 15.01, 0.1)   # kPa, same range as the paper
T_SETTLE = 1000.0                      # s, discard transients
T_AVG = 500.0                          # s, average over this window

RUNS = {
    "off": dict(MYO_STRENGTH=0.0, MYO_SENSE="mean", MYO_COMBINE="add", ARTERIAL_SHARE=0.0),
    "on":  dict(MYO_STRENGTH=0.8, MYO_SENSE="mean", MYO_COMBINE="add", ARTERIAL_SHARE=0.0),
}


def run_fig7(settings):
    for name, value in settings.items():
        setattr(nph, name, value)
    mean_r, mean_flow, pt_min, pt_max = [], [], [], []
    for Pa in tqdm(PRESSURES, desc=f"myo={settings['MYO_STRENGTH']}"):
        sol = nph.simulate(Pa, t_end=T_SETTLE + T_AVG)
        keep = sol.t > T_SETTLE
        Pt, r = sol.y[0][keep], sol.y[1][keep]
        flows = [nph.efferent_flow(nph.glomerular_state(p, rr, Pa)[0]) for p, rr in zip(Pt, r)]
        mean_r.append(np.mean(r))
        mean_flow.append(np.mean(flows))
        pt_min.append(Pt.min())
        pt_max.append(Pt.max())
    return dict(P=PRESSURES, r=np.array(mean_r), F_eff=np.array(mean_flow),
                Pt_min=np.array(pt_min), Pt_max=np.array(pt_max))


def plot_fig7(d, title, filename):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(d["P"], d["r"], color="black")
    ax1.set(xlabel="Pa (kPa)", ylabel="r (relative radius)", xlim=(8, 15), ylim=(0.9, 1.4))
    ax2.plot(d["P"], d["F_eff"], color="black")
    ax2.set(xlabel="Pa (kPa)", ylabel="efferent flow (nL/s)", xlim=(8, 15), ylim=(1.5, 3.5))
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(filename, dpi=200)


if __name__ == "__main__":
    for key, settings in RUNS.items():
        data = run_fig7(settings)
        np.savez(f"fig7_myo_{key}.npz", **data)
        plot_fig7(data, f"Myogenic {key.upper()}", f"fig7_myo_{key}.png")
    plt.show()