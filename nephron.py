"""Single-nephron model from Postnov et al. (2016), Methods: "Description of
nephron model".
"""

from __future__ import annotations

# Standard libraries

# Third-party imports
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from scipy.special import expit

# Local imports


# --- Parameters: Postnov et al. 2016, Table 2 ---
# Pressures [kPa]
P_V = 1.3          # efferent arterial pressure
P_D = 0.6          # distal tubular hydrostatic pressure

# Flows [nL/s]
F_HEN0 = 0.2       # Henle's loop equilibrium flow
F_REAB = 0.3       # proximal tubular reabsorption rate

# Resistances [kPa*s/nL]
R_HEN = 5.3        # hydrodynamic resistance of the loop of Henle
R_A0 = 2.4         # afferent arteriolar equilibrium resistance
R_E = 1.9          # efferent arteriolar resistance

# Compliance [nL/kPa]
C_TUB = 3.0        # compliance of the proximal tubule

# Blood
H_A = 0.5          # arterial hematocrit
C_A = 54.0         # afferent plasma protein concentration [g/L]
A_PROT = 21.7e-3   # protein concentration parameter a [kPa*L/g]
B_PROT = 0.39e-3   # protein concentration parameter b [kPa*L^2/g^2]

# Afferent arteriole mechanics (damped oscillator)
OMEGA = 20.0       # frequency coefficient [kPa*s^2]
K_DAMP = 0.04      # damping coefficient [1/s]
BETA = 0.67        # non-variable fraction of afferent arteriolar resistance

# Arterial share of the fixed resistance. Barfred et al. (1996) and Postnov et
# al. (2016) feed the nephron with ARTERIAL pressure (P_A = 13.3 kPa), so the
# fixed part of its afferent resistance (BETA * R_A0) effectively stands in for
# all vessels upstream, arteries included. In the network the tree provides
# those arteries explicitly, so keeping them in the nephron counts them twice:
# the nephron's regulating range (inlet ~85-160 mmHg) then starts only at
# ~140 mmHg root pressure.
# Value from Kallskog et al. (1976, Pflugers Arch 363:205): systemic ~127 mmHg,
# distal interlobular artery ~85 mmHg, glomerulus ~48 mmHg, so arteries take
# (127 - 85) / (127 - 48) = 0.53 of the preglomerular pressure drop. Removing
# this share from the fixed part (BETA -> BETA - ARTERIAL_SHARE) is equivalent to
# taking one series resistor out of the nephron: the new nephron at inlet
# pressure Pa' behaves exactly like the original at Pa' + Q * ARTERIAL_SHARE * R_A0.
# 0 reproduces the paper (and all results before 29 Nov 2026).
ARTERIAL_SHARE = 0.0

# Tubuloglomerular feedback (TGF)
PSI_MIN = 0.20     # lower activation limit
PSI_MAX = 0.44     # upper activation limit
PSI_EQ = 0.38      # equilibrium activation

# Control parameters (the paper varies these)
P_A = 13.3         # arterial pressure [kPa]; in the network it comes from the tree
T_DELAY = 13.5     # transport delay in the loop of Henle [s]
ALPHA = 20.0       # TGF amplification

# Example initial condition from the paper: [Pt, r, vr, X1, X2, X3]
INITIAL_STATE = np.array([1.7923, 1.0221, -0.0149, 0.9177, 0.8903, 0.8695])


# Myogenic response. Not in Postnov et al. (2016) or its source, Barfred et al.
# (1996, Chaos 6:280), which calls its absence "the most obvious shortcoming of
# the model". Postnov et al. state it is "implemented in a simplified way", but
# their Eqs 25-27 contain no pressure-dependent activation (checked: with TGF
# clamped the arteriole only distends passively).
# Formulation: Feldberg et al. (1995, Am J Physiol 269:F581), Eq 14: activation
# rises linearly with transmural pressure from 0 at P_MYO_MIN to 1 at P_MYO_MAX.
# Added as the CHANGE from the published operating point (Pa = P_A), so the
# model at P_A is unchanged: Psi = Psi_TGF + MYO_STRENGTH*(Psi_myo(P) - Psi_myo(P_ref)).
# Sensed pressure (MYO_SENSE): "inlet" = pressure entering the variable part of
# the arteriole. Chosen AFTER testing: sensing the mean pressure (Eq 22, which
# follows glomerular pressure) abolished TGF oscillations at data-matched
# strength. Supported by reports that the upstream arteriole is mainly
# pressure-responsive and the glomerular end mainly TGF-responsive.
# Strength 0.80: set so that the myogenic response alone (TGF clamped) narrows
# the arteriole by -0.22 %/mmHg over 80-180 mmHg, the middle of rat
# hydronephrotic data (no TGF): -0.26 %/mmHg (Takenaka et al. 1998) and
# -17.3 % from 80 to 180 mmHg (control rats, galactose study). Not fitted to
# whole-nephron or whole-kidney behaviour.
# Known limitations: myogenic alone barely regulates flow (only the variable
# (1 - BETA) part of the resistance responds); behaviour changes steeply
# between strengths 0.8 and 0.9; fast (~10-14 s) oscillations above ~130 mmHg.
P_MYO_MIN = 1.2      # kPa
P_MYO_MAX = 16.0     # kPa
MYO_STRENGTH = 0.0 # 0 reproduces the paper (and all results before 29 Nov 2026)
MYO_SENSE = "inlet"  # "inlet" or "mean"

# How TGF and the myogenic response combine (tested in myo_combine_test.py):
# "add":      Psi = Psi_TGF + myogenic change          (used for all results so far)
# "multiply": Psi = Psi_TGF * (1 + myogenic change / PSI_EQ): TGF scales the
#             myogenic effect; identical to "add" when Psi_TGF = PSI_EQ, so the
#             strength calibration (TGF clamped) is unchanged.
MYO_COMBINE = "add"

# Inlet-pressure range where a single nephron shows self-sustained TGF
# oscillations [kPa], for the current settings (myogenic 0.80 inlet,
# ARTERIAL_SHARE 0.53): ~65-140 mmHg, from recentre_check.py (T = T_DELAY).
# The paper's nephron (both settings 0): 11.6-13.0 kPa. Used only to shade
# figures; update it if the nephron settings change.
OSC_WINDOW = (11.6, 13.0)

_P_REF = None        # cached reference pressures (see reference_pressures)


# --- Helper equations: Postnov et al. 2016, Methods, Eqs 14-27 ---

def fixed_fraction():
    """Fixed (non-regulating) part of the afferent resistance, as a fraction of
    R_A0: the paper's BETA minus the arterial share provided by the tree."""
    return BETA - ARTERIAL_SHARE

def henle_flow(Pt):
    """Eq 14: flow into the loop of Henle [nL/s]."""
    return (Pt - P_D) / R_HEN


def afferent_resistance(r):
    """Eq 15: preglomerular (afferent) resistance [kPa*s/nL]. The fixed part is
    BETA - ARTERIAL_SHARE (see above); only the (1 - BETA) part changes with the
    relative radius r (Poiseuille: 1/r^4)."""
    return R_A0 * (fixed_fraction() + (1 - BETA) / r**4)


def efferent_protein(Pt, Ra, Pa, tol=1e-10, max_iter=50):
    """Eqs 16-20: efferent plasma protein concentration Ce [g/L], the single
    positive root of A*Ce^3 + B*Ce^2 + C*Ce + D = 0.

    Works on single values or arrays (one entry per nephron). Solved with
    Newton's method started above the root: for Ce > 0 the cubic is convex
    (A, B > 0) and negative at Ce = 0 (D < 0 while Pt < Pa), so Newton steps
    decrease monotonically onto the positive root without overshooting.
    """
    R = R_A0 / Ra                                                          # Eq 16
    A = B_PROT + R * B_PROT * H_A                                          # Eq 17
    B = A_PROT + R * B_PROT * C_A * (1 - H_A) + R * A_PROT * H_A           # Eq 18
    C = Pt - P_V + R * A_PROT * C_A * (1 - H_A) + R * (Pt - Pa) * H_A      # Eq 19
    D = (Pt - Pa) * R * C_A * (1 - H_A)                                    # Eq 20

    Ce = np.full(np.shape(Pt), 1000.0)    # start well above any physiological root
    for _ in range(max_iter):
        f = ((A * Ce + B) * Ce + C) * Ce + D
        slope = (3 * A * Ce + 2 * B) * Ce + C
        step = f / slope
        Ce = Ce - step
        if np.all(np.abs(step) < tol * Ce):
            return Ce
    raise RuntimeError("efferent_protein: Newton iteration did not converge")


def glomerular_pressure(Ce, Pt):
    """Eq 21: glomerular pressure Pg [kPa]."""
    return B_PROT * Ce**2 + A_PROT * Ce + Pt


def arteriole_pressure(Pa, Pg, Ra):
    """Eq 22: average pressure in the active part of the afferent arteriole Pav [kPa]."""
    return 0.5 * (Pa - (Pa - Pg) * fixed_fraction() * R_A0 / Ra + Pg)


def inlet_pressure(Pa, Pg, Ra):
    """Pressure entering the variable (active) part of the arteriole, after the
    fixed part (same convention as Eq 22) [kPa]."""
    return Pa - (Pa - Pg) * fixed_fraction() * R_A0 / Ra


def filtration(Ce, Pa, Pg, Ra):
    """Eq 23: glomerular filtration rate [nL/s]."""
    return (1 - H_A) * (1 - C_A / Ce) * (Pa - Pg) / Ra


def tgf_activation(X3, T=None):
    """Eq 24: tubuloglomerular feedback activation Psi (sigmoid of the
    delayed Henle flow X3). T: TGF delay [s], one value or one per nephron."""
    if T is None:
        T = T_DELAY
    ratio = (PSI_EQ - PSI_MIN) / (PSI_MAX - PSI_EQ)
    return PSI_MAX - (PSI_MAX - PSI_MIN) / (
        1 + ratio * np.exp(ALPHA * (3 * X3 / (T * F_HEN0) - 1)))


def tgf_activation_derivative(X3, T=None):
    """d Psi / d X3: slope of the TGF sigmoid (Eq 24). Used for the exact
    coupling part of the network Jacobian. Written with expit (logistic
    function) so it stays finite for very large or small X3."""
    if T is None:
        T = T_DELAY
    ratio = (PSI_EQ - PSI_MIN) / (PSI_MAX - PSI_EQ)
    z = ALPHA * (3 * X3 / (T * F_HEN0) - 1)
    s = expit(-(z + np.log(ratio)))              # = 1 / (1 + ratio * exp(z))
    return (PSI_MAX - PSI_MIN) * s * (1 - s) * 3 * ALPHA / (T * F_HEN0)


def myogenic_activation(P):
    """Feldberg et al. 1995, Eq 14: smooth-muscle activation from transmural
    pressure P (interstitial pressure taken as zero), piecewise linear between
    P_MYO_MIN and P_MYO_MAX."""
    return np.clip((P - P_MYO_MIN) / (P_MYO_MAX - P_MYO_MIN), 0.0, 1.0)


def reference_pressures():
    """Mean ('mean') and inlet ('inlet') pressure of the active part of the
    arteriole in the published model (no myogenic term, ARTERIAL_SHARE = 0,
    fed arterial pressure P_A), averaged over the last 500 s of a 3000 s run.
    These are the same in the re-centred nephron, whose active part sees
    identical pressures. Computed once, then cached."""
    global _P_REF, ARTERIAL_SHARE
    if _P_REF is None:
        share = ARTERIAL_SHARE
        ARTERIAL_SHARE = 0.0                      # the published model
        try:
            sol = solve_ivp(lambda t, y: nephron_rhs(t, y, P_A, myo=0.0), (0, 3000),
                            INITIAL_STATE, method="LSODA", rtol=1e-8, atol=1e-10,
                            t_eval=np.arange(2500, 3000, 0.5))
            Pt, r = sol.y[0], sol.y[1]
            Ra = afferent_resistance(r)
            Pg = glomerular_pressure(efferent_protein(Pt, Ra, P_A), Pt)
            _P_REF = {"mean": float(np.mean(arteriole_pressure(P_A, Pg, Ra))),
                      "inlet": float(np.mean(inlet_pressure(P_A, Pg, Ra)))}
        finally:
            ARTERIAL_SHARE = share
    return _P_REF


def myogenic_change(P, strength, sense):
    """Change in activation from the myogenic response relative to the
    published operating point (zero at the reference pressure for `sense`)."""
    return strength * (myogenic_activation(P) - myogenic_activation(reference_pressures()[sense]))


def elastic_pressure(r):
    """Eq 25: passive (elastic) wall pressure of the arteriole [kPa]."""
    return 1.6 * (r - 1) + 2.4 * np.exp(10 * (r - 1.4))


def active_pressure(r):
    """Eq 26: active (muscle) wall pressure of the arteriole [kPa]."""
    return 4.7 / (1 + np.exp(13 * (0.4 - r))) + 7.2 * r + 6.3


def equilibrium_pressure(r, psi):
    """Eq 27: equilibrium wall pressure Peq = Pel + Psi * Pact [kPa]."""
    return elastic_pressure(r) + psi * active_pressure(r)


# --- The six ODEs: Postnov et al. 2016, Eqs 8-13 ---

def nephron_rhs(t, state, Pa=P_A, psi=None, T=None, myo=None):
    """Time derivatives of the nephron state [Pt, r, vr, X1, X2, X3].

    Pa:  arterial pressure feeding the afferent arteriole [kPa]
    psi: TGF activation; if None, computed from the nephron's own X3
         (the network passes it in to add electrical coupling)
    T:   TGF delay [s]; if None, the paper's T_DELAY
    myo: myogenic strength; if None, MYO_STRENGTH (0 = the paper's model)
    How the myogenic response combines with TGF is set by MYO_COMBINE.

    Works for one nephron (state of shape (6,)) or many at once (state of
    shape (6, N), with Pa, psi and T single values or arrays of N)."""
    Pt, r, vr, X1, X2, X3 = state
    if T is None:
        T = T_DELAY
    if myo is None:
        myo = MYO_STRENGTH

    # Algebraic quantities (Eqs 14-27)
    Ra = afferent_resistance(r)
    Ce = efferent_protein(Pt, Ra, Pa)
    Pg = glomerular_pressure(Ce, Pt)
    Pav = arteriole_pressure(Pa, Pg, Ra)
    F_filt = filtration(Ce, Pa, Pg, Ra)
    F_hen = henle_flow(Pt)
    if psi is None:                  # single nephron: its own TGF activation
        psi = tgf_activation(X3, T)
    if myo != 0:                     # myogenic response (Feldberg et al. 1995)
        P_sense = Pav if MYO_SENSE == "mean" else inlet_pressure(Pa, Pg, Ra)
        change = myogenic_change(P_sense, myo, MYO_SENSE)
        if MYO_COMBINE == "multiply":
            psi = psi * (1 + change / PSI_EQ)
        else:
            psi = psi + change
        psi = np.clip(psi, 0.0, 1.0)
    Peq = equilibrium_pressure(r, psi)

    dPt = (F_filt - F_REAB - F_hen) / C_TUB      # Eq 8: tubular pressure
    dr = vr                                      # Eq 9: radius
    dvr = (Pav - Peq) / OMEGA - K_DAMP * vr      # Eq 10: radius acceleration
    dX1 = F_hen - 3 / T * X1                     # Eq 11: delay stage 1
    dX2 = 3 / T * (X1 - X2)                      # Eq 12: delay stage 2
    dX3 = 3 / T * (X2 - X3)                      # Eq 13: delay stage 3

    return np.array([dPt, dr, dvr, dX1, dX2, dX3])

def efferent_flow(Pg):
    """Efferent arteriolar flow [nL/s]: pressure drop across the efferent
    resistance. Not written out in the paper; this definition reproduces Fig 7."""
    return (Pg - P_V) / R_E


# --- Simulation and figures ---

def simulate(Pa=P_A, t_end=1500.0, state0=INITIAL_STATE):
    """Integrate one nephron at fixed arterial pressure Pa [kPa] for t_end seconds."""
    return solve_ivp(nephron_rhs, (0, t_end), state0, args=(Pa,),
                     max_step=0.5, rtol=1e-7, atol=1e-9)


def glomerular_state(Pt, r, Pa):
    """Glomerular pressure Pg and filtration F_filt for one state (Eqs 15-23)."""
    Ra = afferent_resistance(r)
    Ce = efferent_protein(Pt, Ra, Pa)
    Pg = glomerular_pressure(Ce, Pt)
    return Pg, filtration(Ce, Pa, Pg, Ra)


def plot_figure_7(pressures=np.arange(8, 15.01, 0.1), t_settle=1000.0, filename="fig7.png"):
    """Recreate Fig 7: afferent arteriole radius r and efferent flow F_eff vs
    arterial pressure Pa. For each Pa the nephron is run until transients die
    out (t_settle), then r and F_eff are averaged over the next 500 s, so
    pressures with TGF oscillations show their mean value.
    Note: uses MYO_STRENGTH; set it to 0 to reproduce the paper's figure."""
    mean_r, mean_flow = [], []

    for Pa in pressures:
        sol = simulate(Pa, t_end=t_settle + 500)
        after_settle = sol.t > t_settle
        Pt, r = sol.y[0][after_settle], sol.y[1][after_settle]

        flows = [efferent_flow(glomerular_state(p, rr, Pa)[0]) for p, rr in zip(Pt, r)]
        mean_r.append(np.mean(r))
        mean_flow.append(np.mean(flows))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(pressures, mean_r, color="black")
    ax1.set_xlabel("Pa (kPa)")
    ax1.set_ylabel("r (relative radius)")
    ax1.set_xlim(8, 15)
    ax1.set_ylim(0.9, 1.4)

    ax2.plot(pressures, mean_flow, color="black")
    ax2.set_xlabel("Pa (kPa)")
    ax2.set_ylabel("F_eff (nL/s)")
    ax2.set_xlim(8, 15)
    ax2.set_ylim(1.5, 3.5)

    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.show()


def plot_time_series(Pa=12.0, t_end=600.0, filename="nephron_time_series.png"):
    """Tubular pressure, arteriole radius and filtration over time at one Pa.
    At Pa ~12-13 kPa the nephron shows self-sustained TGF oscillations."""
    sol = simulate(Pa, t_end=t_end)
    t, Pt, r = sol.t, sol.y[0], sol.y[1]
    F_filt = [glomerular_state(p, rr, Pa)[1] * 60 for p, rr in zip(Pt, r)]   # nL/min

    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    axes[0].plot(t, Pt, color="tab:blue")
    axes[0].set_ylabel("Pt (kPa)")
    axes[1].plot(t, r, color="tab:red")
    axes[1].set_ylabel("r (relative)")
    axes[2].plot(t, F_filt, color="tab:green")
    axes[2].set_ylabel("SNGFR (nL/min)")
    axes[2].set_xlabel("Time (s)")
    axes[0].set_title(f"Single nephron, Pa = {Pa} kPa")

    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.show()


if __name__ == "__main__":
    #plot_time_series()
    plot_figure_7()