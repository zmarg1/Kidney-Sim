"""Single-nephron model (Postnov et al., 2016, Methods; after Barfred et al., 1996).
 
Six ODEs (Eqs 8-13) for one nephron fed with arterial pressure Pa:
proximal tubular pressure Pt, relative afferent arteriole radius r and its rate
of change vr, and three delay stages X1-X3 of the flow through the loop of Henle,
which drive tubuloglomerular feedback (TGF). Algebraic relations: Eqs 14-27.
Units: pressure kPa, flow nL/s, time s.
 
Addition to Postnov et al. (2016); off by default (= the published model)
-------------------------------------------------------------------------
Myogenic response (MYO_STRENGTH > 0). Not in the published model. Activation
   rises linearly with transmural pressure (Feldberg et al. 1995, Eq 14) and is
   added to the TGF activation as a change from the published operating point
   (Pa = P_A), so the model at P_A is unchanged.
 
References
----------
Postnov DD et al. (2016) PLoS Comput Biol 12(7):e1004922.
Barfred M, Mosekilde E, Holstein-Rathlou N-H (1996) Chaos 6(3):280-287.
Feldberg R, Colding-Jorgensen M, Holstein-Rathlou N-H (1995) Am J Physiol 269:F581-F593.
Takenaka T et al. (1998) J Physiol 511:245-253.
"""
 
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit
 
 
# --- Parameters (Postnov et al. 2016, Table 2) ---
P_V = 1.3          # efferent arteriolar pressure [kPa]
P_D = 0.6          # distal tubular pressure [kPa]
F_HEN0 = 0.2       # equilibrium flow into the loop of Henle [nL/s]
F_REAB = 0.3       # proximal tubular reabsorption [nL/s]
R_HEN = 5.3        # resistance of the loop of Henle [kPa s/nL]
R_A0 = 2.4         # equilibrium afferent arteriolar resistance [kPa s/nL]
R_E = 1.9          # efferent arteriolar resistance [kPa s/nL]
C_TUB = 3.0        # proximal tubular compliance [nL/kPa]
H_A = 0.5          # arterial hematocrit
C_A = 54.0         # afferent plasma protein concentration [g/L]
A_PROT = 21.7e-3   # protein osmotic pressure coefficient a [kPa L/g]
B_PROT = 0.39e-3   # protein osmotic pressure coefficient b [kPa L^2/g^2]
OMEGA = 20.0       # arteriolar wall inertia coefficient [kPa s^2]
K_DAMP = 0.04      # damping coefficient [1/s]
BETA = 0.67        # fixed (non-regulating) fraction of the afferent resistance
PSI_MIN = 0.20     # TGF activation, lower limit
PSI_MAX = 0.44     # TGF activation, upper limit
PSI_EQ = 0.38      # TGF activation at equilibrium
P_A = 13.3         # arterial pressure [kPa] (single nephron; in the network, from the tree)
T_DELAY = 13.5     # delay in the loop of Henle [s]
ALPHA = 20.0       # TGF gain
 
INITIAL_STATE = np.array([1.7923, 1.0221, -0.0149, 0.9177, 0.8903, 0.8695])   # [Pt, r, vr, X1, X2, X3]
 
# Inlet-pressure range with self-sustained TGF oscillations, published model [kPa].
# Used only to shade figures.
OSC_WINDOW = (11.6, 13.0)
 
# --- Addition: myogenic response (0 = published model) ---
P_MYO_MIN = 1.2       # activation 0 at this transmural pressure [kPa] (Feldberg et al. 1995)
P_MYO_MAX = 16.0      # activation 1 at this transmural pressure [kPa] (Feldberg et al. 1995)
MYO_STRENGTH = 0.0    # 0.8 in the myogenic-ON runs: with TGF clamped, the arteriole narrows
                      # 0.22 %/mmHg over 80-180 mmHg (rat hydronephrotic kidney, no TGF:
                      # 0.26 %/mmHg over 80-160 mmHg, Takenaka et al. 1998)
MYO_SENSE = "inlet"   # sensed pressure: "inlet" (entry of the active segment) or "mean"
                      # (Eq 22); the myogenic-ON runs use "mean"
MYO_COMBINE = "add"   # "add": Psi = Psi_TGF + change; "multiply": Psi = Psi_TGF (1 + change / PSI_EQ)
 
_P_REF = None         # cached reference pressures (reference_pressures)
 
 
# --- Algebraic relations (Eqs 14-27) ---
def henle_flow(Pt):
    """Eq 14: flow into the loop of Henle [nL/s]."""
    return (Pt - P_D) / R_HEN
 
 
def afferent_resistance(r):
    """Eq 15: afferent arteriolar resistance [kPa s/nL]; the variable part scales as 1/r^4."""
    return R_A0 * (BETA + (1 - BETA) / r**4)
 
 
def efferent_protein(Pt, Ra, Pa, tol=1e-10, max_iter=50):
    """Eqs 16-20: efferent plasma protein concentration Ce [g/L].
 
    Positive root of A Ce^3 + B Ce^2 + C Ce + D = 0, by Newton's method from above
    (the cubic is convex for Ce > 0 and negative at Ce = 0, so the iteration
    decreases monotonically onto the root). Works on scalars or arrays.
    """
    R = R_A0 / Ra                                                          # Eq 16
    A = B_PROT + R * B_PROT * H_A                                          # Eq 17
    B = A_PROT + R * B_PROT * C_A * (1 - H_A) + R * A_PROT * H_A           # Eq 18
    C = Pt - P_V + R * A_PROT * C_A * (1 - H_A) + R * (Pt - Pa) * H_A      # Eq 19
    D = (Pt - Pa) * R * C_A * (1 - H_A)                                    # Eq 20
 
    Ce = np.full(np.shape(Pt), 1000.0)
    for _ in range(max_iter):
        step = (((A * Ce + B) * Ce + C) * Ce + D) / ((3 * A * Ce + 2 * B) * Ce + C)
        Ce = Ce - step
        if np.all(np.abs(step) < tol * Ce):
            return Ce
    raise RuntimeError("efferent_protein: Newton iteration did not converge")
 
 
def glomerular_pressure(Ce, Pt):
    """Eq 21: glomerular pressure Pg [kPa]."""
    return B_PROT * Ce**2 + A_PROT * Ce + Pt
 
 
def arteriole_pressure(Pa, Pg, Ra):
    """Eq 22: mean pressure in the active part of the afferent arteriole [kPa]."""
    return 0.5 * (Pa - (Pa - Pg) * BETA * R_A0 / Ra + Pg)
 
 
def inlet_pressure(Pa, Pg, Ra):
    """Pressure at the entry of the active part of the afferent arteriole [kPa]."""
    return Pa - (Pa - Pg) * BETA * R_A0 / Ra
 
 
def filtration(Ce, Pa, Pg, Ra):
    """Eq 23: single-nephron glomerular filtration rate [nL/s]."""
    return (1 - H_A) * (1 - C_A / Ce) * (Pa - Pg) / Ra
 
 
def tgf_activation(X3, T=None):
    """Eq 24: TGF activation Psi from the delayed Henle flow X3. T: delay [s]."""
    if T is None:
        T = T_DELAY
    ratio = (PSI_EQ - PSI_MIN) / (PSI_MAX - PSI_EQ)
    return PSI_MAX - (PSI_MAX - PSI_MIN) / (
        1 + ratio * np.exp(ALPHA * (3 * X3 / (T * F_HEN0) - 1)))
 
 
def tgf_activation_derivative(X3, T=None):
    """d Psi / d X3 of Eq 24 (for the network Jacobian), written with expit to avoid overflow."""
    if T is None:
        T = T_DELAY
    ratio = (PSI_EQ - PSI_MIN) / (PSI_MAX - PSI_EQ)
    z = ALPHA * (3 * X3 / (T * F_HEN0) - 1)
    s = expit(-(z + np.log(ratio)))              # 1 / (1 + ratio * exp(z))
    return (PSI_MAX - PSI_MIN) * s * (1 - s) * 3 * ALPHA / (T * F_HEN0)
 
 
def elastic_pressure(r):
    """Eq 25: passive (elastic) wall pressure [kPa]."""
    return 1.6 * (r - 1) + 2.4 * np.exp(10 * (r - 1.4))
 
 
def active_pressure(r):
    """Eq 26: active (smooth muscle) wall pressure [kPa]."""
    return 4.7 / (1 + np.exp(13 * (0.4 - r))) + 7.2 * r + 6.3
 
 
def equilibrium_pressure(r, psi):
    """Eq 27: equilibrium wall pressure, Pel + Psi * Pact [kPa]."""
    return elastic_pressure(r) + psi * active_pressure(r)
 
 
def efferent_flow(Pg):
    """Efferent arteriolar flow (Pg - P_V) / R_E [nL/s]. Not written out in the
    paper; this definition reproduces their Fig 7."""
    return (Pg - P_V) / R_E
 
 
# --- Myogenic response (addition; off by default) ---
def myogenic_activation(P):
    """Feldberg et al. 1995, Eq 14: activation 0-1, linear in transmural pressure P [kPa]."""
    return np.clip((P - P_MYO_MIN) / (P_MYO_MAX - P_MYO_MIN), 0.0, 1.0)
 
 
def reference_pressures():
    """Mean ("mean") and inlet ("inlet") pressure of the active arteriole in the
    published model at Pa = P_A, averaged over t = 2500-3000 s. Cached."""
    global _P_REF
    if _P_REF is None:
        sol = solve_ivp(lambda t, y: nephron_rhs(t, y, P_A, myo=0.0), (0, 3000),
                        INITIAL_STATE, method="LSODA", rtol=1e-8, atol=1e-10,
                        t_eval=np.arange(2500, 3000, 0.5))
        Pt, r = sol.y[0], sol.y[1]
        Ra = afferent_resistance(r)
        Pg = glomerular_pressure(efferent_protein(Pt, Ra, P_A), Pt)
        _P_REF = {"mean": float(np.mean(arteriole_pressure(P_A, Pg, Ra))),
                  "inlet": float(np.mean(inlet_pressure(P_A, Pg, Ra)))}
    return _P_REF
 
 
def myogenic_change(P, strength, sense):
    """Change in activation relative to the published operating point (zero at P_A)."""
    return strength * (myogenic_activation(P) - myogenic_activation(reference_pressures()[sense]))
 
 
# --- ODEs (Eqs 8-13) ---
def nephron_rhs(t, state, Pa=P_A, psi=None, T=None, myo=None):
    """Time derivatives of the state [Pt, r, vr, X1, X2, X3].
 
    Parameters
    ----------
    state : ndarray, shape (6,) or (6, N)
        One nephron, or N nephrons at once.
    Pa : float or ndarray
        Arterial pressure at the afferent arteriole [kPa].
    psi : float or ndarray, optional
        TGF activation; computed from X3 if None (the network passes it in).
    T : float or ndarray, optional
        TGF delay [s]; default T_DELAY.
    myo : float, optional
        Myogenic strength; default MYO_STRENGTH.
    """
    Pt, r, vr, X1, X2, X3 = state
    if T is None:
        T = T_DELAY
    if myo is None:
        myo = MYO_STRENGTH
 
    Ra = afferent_resistance(r)
    Ce = efferent_protein(Pt, Ra, Pa)
    Pg = glomerular_pressure(Ce, Pt)
    Pav = arteriole_pressure(Pa, Pg, Ra)
    F_filt = filtration(Ce, Pa, Pg, Ra)
    F_hen = henle_flow(Pt)
    if psi is None:
        psi = tgf_activation(X3, T)
    if myo != 0:
        P_sense = Pav if MYO_SENSE == "mean" else inlet_pressure(Pa, Pg, Ra)
        change = myogenic_change(P_sense, myo, MYO_SENSE)
        psi = psi * (1 + change / PSI_EQ) if MYO_COMBINE == "multiply" else psi + change
        psi = np.clip(psi, 0.0, 1.0)
    Peq = equilibrium_pressure(r, psi)
 
    dPt = (F_filt - F_REAB - F_hen) / C_TUB      # Eq 8
    dr = vr                                      # Eq 9
    dvr = (Pav - Peq) / OMEGA - K_DAMP * vr      # Eq 10
    dX1 = F_hen - 3 / T * X1                     # Eq 11
    dX2 = 3 / T * (X1 - X2)                      # Eq 12
    dX3 = 3 / T * (X2 - X3)                      # Eq 13
    return np.array([dPt, dr, dvr, dX1, dX2, dX3])
 
 
# --- Simulation ---
def simulate(Pa=P_A, t_end=1500.0, state0=INITIAL_STATE):
    """Integrate one nephron at constant arterial pressure Pa [kPa] for t_end [s]."""
    return solve_ivp(nephron_rhs, (0, t_end), state0, args=(Pa,),
                     max_step=0.5, rtol=1e-7, atol=1e-9)
 
 
def glomerular_state(Pt, r, Pa):
    """Glomerular pressure Pg [kPa] and filtration rate [nL/s] for one state."""
    Ra = afferent_resistance(r)
    Ce = efferent_protein(Pt, Ra, Pa)
    Pg = glomerular_pressure(Ce, Pt)
    return Pg, filtration(Ce, Pa, Pg, Ra)
 
 
if __name__ == "__main__":
    sol = simulate(Pa=12.3, t_end=1500.0)
    late = sol.t > 1000
    print(f"Pa = 12.3 kPa: tubular pressure swing {np.ptp(sol.y[0][late]):.3f} kPa (t = 1000-1500 s)")
 