"""Oscillation amplitude (peak-to-peak) of tubular pressure vs arterial pressure,
myogenic off vs on. EXPLORATION. Reads fig7_myo_off.npz / fig7_myo_on.npz."""
import numpy as np
import matplotlib.pyplot as plt

off = np.load("fig7_myo_off.npz")
on = np.load("fig7_myo_on.npz")

fig, ax = plt.subplots(figsize=(7, 4))
# Measured: Holstein-Rathlou 1987, Fig 3 traces, ~0.3-0.6 kPa peak-to-peak,
# rats at normal blood pressure. Not measured across pressures: size reference only.
ax.axhspan(0.3, 0.6, color="0.88", zorder=0, label="Expected range")
ax.plot(off["P"], off["Pt_max"] - off["Pt_min"], color="tab:blue", lw=2, label="Myogenic OFF")
ax.plot(on["P"], on["Pt_max"] - on["Pt_min"], color="tab:red", lw=2, label="Myogenic ON")

ax.set_xlim(11, 14)   # zoom on where the rhythm lives
ax.set_ylim(0, 0.7)
ax.set(xlabel="Pa (kPa)", ylabel="Oscillation amplitude,\npeak-to-peak (kPa)")
ax.legend(loc="upper right", fontsize=9)
fig.tight_layout()
fig.savefig("swing_vs_pressure_myo_on_off.png", dpi=200)
plt.show()