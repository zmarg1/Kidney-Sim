"""Hemodynamics of the renal arterial tree, after Postnov et al. (2016).

Blood flow (Eqs 1-4) through the tree from trees.py, with one nephron
(nephron.py) at each afferent arteriole.
"""

from __future__ import annotations

# Standard libraries
import os
import time
import glob
import json

# Third-party imports
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import splu
from scipy.signal import welch, butter, sosfiltfilt, hilbert
from scipy.optimize._numdiff import group_columns   # same column grouping solve_ivp uses

# Local imports
from trees import VascularTree
import nephron

# --- Parameters: Postnov et al. 2016, Table 2 ---

# Arterial pressure at the root of the tree [kPa]. Change from the paper:
# Postnov et al. use 13.3 kPa (100 mmHg). Their cited source for intrarenal
# pressures (Kallskog et al. 1976, Pflugers Arch 363:205, their Ref 40)
# measured systemic arterial pressure of 125-130 mmHg in the same rats, with
# ~85 mmHg (~67% of systemic) at the last branch point of the interlobular
# arteries. With 16.9 kPa (127 mmHg, the midpoint), our tree delivers ~66% of
# root pressure to the nephrons on average, matching that measurement, and
# most nephrons fall within the model's 10-13 kPa working range (Fig 7).
# Note: Postnov et al. describe Ref 40 as showing a small pressure drop to the
# afferent arterioles; Ref 40 itself reports a 30-40 mmHg drop along the
# interlobular arteries. Set to 13.3 to reproduce the paper.
P_ROOT = 16.9
#P_ROOT = 13.3      # arterial pressure at the root of the tree [kPa]

C_HDR = 3.0        # compliance of each blood vessel [nL/kPa]
KPA_PER_MMHG = 0.1333


# Plasma viscosity [cP]. Correction to the paper: Postnov et al. state that
# Eq 2 gives viscosity in centipoise, but Eq 2 is the Pries et al. (1994)
# in vivo formula, which gives RELATIVE viscosity (blood / plasma). It must be
# multiplied by plasma viscosity to get cP. The paper omits this, so its
# vessel resistances are ~33% too low. Rat plasma at 37 °C: 1.33 cP
# (Viscor et al. 2003, J Physiol Biochem 59:277). Set to 1.0 to reproduce
# the paper.
PLASMA_VISCOSITY = 1.33

# --- Electrical coupling: Postnov et al. 2016, Table 2 and Methods ---
L_CELL = 50.0      # effective length of an endothelial cell [µm]
W_CELL = 5.0       # width of an endothelial cell [µm]
G_GAP = 1 / 3      # gap junction conductance per cell [1/MOhm]
G_CELL = 1 / 8     # whole-cell conductance [1/MOhm]

# Coupling form (not written in the paper): each nephron's TGF activation is
# raised by its neighbours', Psi*_j = Psi_j + sum_k gamma_jk * Psi_k, as in
# related models by the same group using this nephron model.
# Scale (not stated in the paper): our raw coupling (voltage at the receiving
# AA tip / voltage at the injecting AA tip) reproduces the shape of Fig 10 but
# is ~4x larger; this factor calibrates our values to their Fig 10.
COUPLING_SCALE = 0.25

# --- Analysis of a long run ---
NL_PER_S_TO_ML_PER_MIN = 60e-6
TGF_BAND = (0.015, 0.05)    # Hz (periods ~20-65 s)
MYO_BAND = (0.08, 0.25)     # Hz (periods ~4-12 s)

# Measured length constant of conducted vasomotor responses along the
# AA-to-neighbour pathway: ~325 µm, rat juxtamedullary nephrons, KCl applied
# to the distal AA (Wagner, Holstein-Rathlou & Marsh 1997, Am J Physiol
# 272:F372). The paper's cell parameters give a cable length constant of
# L_CELL*sqrt(G_GAP/G_CELL) = 82 µm. Sensitivity value: 150 µm, upstream decay
# in rat interlobular arteries (Steinhausen et al. 1997, J Physiol 505:493).
LENGTH_CONSTANT_MEASURED = 325.0   # µm
LENGTH_CONSTANT_UPSTREAM = 150.0   # µm


# Leak conductance per cell for coupling variant A-150, fixed as a cell
# property: mean over five 100 µm KSABT trees (seeds 0-4) of the g_cell giving
# an apparent AA length constant of 150 µm (Steinhausen et al. 1997, upstream).
# Range over seeds 0.0159-0.0169; paper value G_CELL = 0.125.
# A-150 is carried forward because it is consistent with Holstein-Rathlou
# (1987); the pre-committed primary, 325 µm (Wagner et al. 1997), over-
# synchronised (see pooled_sweep.py). Synchrony is therefore a calibration
# check for A-150, not an independent validation.
G_CELL_A150 = 0.0163

# Leak conductance for coupling variant A-175 (CHOSEN 1 Dec 2026), giving an
# apparent AA length constant of 175 µm; mean over the five 100 µm pooled-sweep
# trees (range 0.0082-0.0089). Calibrated to Holstein-Rathlou (1987) by the
# 1 Dec full-kidney sweep at 21 kPa (150 too weak, 200 over-synchronised).
# Change from Postnov 2016 (paper G_CELL = 0.125). Calibration, not validation.
G_CELL_A175 = 0.0085

# --- Eqs 1-2: vessel resistance ---

def blood_viscosity(D):
    """Eq 2: apparent blood viscosity [cP] in a vessel of inner diameter D [µm].

    Pries et al. (1994) in vivo formula at hematocrit 0.45, which gives
    viscosity relative to plasma; multiplied here by PLASMA_VISCOSITY.
    Depends on diameter because of the Fahraeus-Lindqvist effect."""
    s = (D / (D - 1.1)) ** 2
    relative = (1 + (6 * np.exp(-0.085 * D) + 2.2 - 2.44 * np.exp(-0.06 * D**0.645)) * s) * s
    return relative * PLASMA_VISCOSITY


def vessel_resistance(D, L):
    """Eq 1: Poiseuille resistance of a vessel [kPa*s/nL], from its
    diameter D and length L [µm]."""
    return 128 * blood_viscosity(D) * L / (np.pi * D**4)


def steady_state_pressures(tree, p_root=P_ROOT, Pg=6.7, Ra=None):
    """Steady-state pressure at every node of the tree, with each nephron
    replaced by a fixed stand-in: flow (P - Pg) / Ra out of the node its AA
    branches from. Used to check the tree before running the dynamics.

    Nodes are the downstream ends of non-AA vessels. At each node, flow in
    from the parent equals flow out to the daughter vessels and nephrons
    (Eqs 3-4 with dP/dt = 0), which gives one linear equation per node.

    Returns the pressure at every node, and each nephron's arterial pressure Pa.
    Ra: stand-in nephron resistance; default = the nephron's afferent
    resistance at r = 1 (2.4 for the paper; ~1.13 with ARTERIAL_SHARE = 0.53).
    """
    if Ra is None:
        Ra = float(nephron.afferent_resistance(1.0))
    n = len(tree.diameters)

    # Only non-AA vessels are nodes; map vessel ID -> row in the equations
    node_ids = np.flatnonzero(~tree.is_aa)
    node_index = np.full(n, -1)
    node_index[node_ids] = np.arange(len(node_ids))
    m = len(node_ids)

    R = vessel_resistance(tree.diameters, tree.lengths)
    A = sp.lil_matrix((m, m))   # equations A @ P = b, one row per node
    b = np.zeros(m)

    # Flow through each vessel, from its parent node into its own node
    for v in node_ids:
        i = node_index[v]
        g = 1 / R[v]                     # conductance of vessel v
        parent = tree.parent_ids[v]

        A[i, i] -= g                     # flow into node i: g * (P_parent - P_i)
        if parent == -1:
            b[i] -= g * p_root           # root vessel: parent pressure is fixed
        else:
            k = node_index[parent]
            A[i, k] += g
            A[k, k] -= g                 # the same flow leaves the parent node k
            A[k, i] += g

    # Each nephron draws (P_k - Pg) / Ra from the node its AA branches from
    aa_ids = np.flatnonzero(tree.is_aa)
    for v in aa_ids:
        k = node_index[tree.parent_ids[v]]
        A[k, k] -= 1 / Ra
        b[k] -= Pg / Ra

    P = np.asarray(spsolve(A.tocsr(), b))
    Pa = P[node_index[tree.parent_ids[aa_ids]]]
    return P, Pa

def electrical_conductance_matrix(tree, g_cell=G_CELL):
    """Build the endothelial network: each vessel is a chain of units, one per
    L_CELL of length, each with N = pi*D/W_CELL cells (N*g_cell to rest,
    N*G_GAP to the next unit); branch points join the parent's last unit and
    both daughters' first units in a triangle (Fig 15); the root's upstream end
    connects to rest through two virtual vessels.

    g_cell: whole-cell (leak) conductance per cell [1/MOhm]. Sets the cable
            length constant L_CELL*sqrt(G_GAP/g_cell); the paper's G_CELL gives 82 µm.
    Returns the sparse conductance matrix and each vessel's last unit index.
    (Vectorised; builds the same matrix as the original loop version.)"""
    units = np.maximum(1, np.rint(tree.lengths / L_CELL)).astype(int)
    first = np.concatenate([[0], np.cumsum(units)[:-1]])   # each vessel's upstream unit
    last = first + units - 1                                 # each vessel's downstream unit
    n_units = int(units.sum())
    cells = np.maximum(1, np.rint(np.pi * tree.diameters / W_CELL)).astype(int)

    # Leak to rest: every unit of a vessel gets that vessel's N * g_cell
    to_rest = np.repeat(cells * g_cell, units).astype(float)

    # Gap junctions between consecutive units of the same vessel
    # (every unit except a vessel's last one connects to the next unit)
    not_last = np.ones(n_units, dtype=bool)
    not_last[last] = False
    a = np.flatnonzero(not_last)
    a_links = [(a, a + 1, np.repeat(cells * G_GAP, units)[a])]

    # Branch points: each parent with two daughters forms a triangle
    child = np.flatnonzero(tree.parent_ids >= 0)
    child = child[np.argsort(tree.parent_ids[child], kind="stable")]   # daughters grouped by parent
    parents, counts = np.unique(tree.parent_ids[child], return_counts=True)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    two = counts == 2
    p = parents[two]
    d1, d2 = child[starts[two]], child[starts[two] + 1]

    ends = (last[p], first[d1], first[d2])
    D = (tree.diameters[p], tree.diameters[d1], tree.diameters[d2])
    N = (cells[p], cells[d1], cells[d2])
    for i, j in ((0, 1), (0, 2), (1, 2)):
        k = 3 - i - j
        n_ij = N[i] * D[j] / (D[j] + D[k])
        n_ji = N[j] * D[i] / (D[i] + D[k])
        a_links.append((ends[i], ends[j], 0.5 * (n_ij + n_ji) * G_GAP))

    # Root: upstream end tied to rest through two virtual vessels, 2*N*G_GAP each
    to_rest[first[0]] += 4 * cells[0] * G_GAP

    # Assemble: each link adds +g on both diagonals and -g off-diagonal;
    # duplicate entries are summed when the matrix is built
    rows, cols, vals = [np.arange(n_units)], [np.arange(n_units)], [to_rest]
    for a_idx, b_idx, g in a_links:
        rows += [a_idx, b_idx, a_idx, b_idx]
        cols += [a_idx, b_idx, b_idx, a_idx]
        vals += [g, g, -g, -g]
    G = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n_units, n_units))
    return G, last


def electrical_coupling(tree, scale=COUPLING_SCALE, cutoff=1e-4, batch=200, g_cell=G_CELL):
    """Coupling strengths gamma[j, k] as a sparse matrix: how strongly nephron
    k's TGF signal reaches nephron j through the vessel walls (Eqs 5-7 at
    steady state; Methods assumptions 1-2).

    gamma[j, k] = scale * (voltage at AA tip j) / (voltage at AA tip k) for a
    unit current injected at AA tip k. Entries below `cutoff` are dropped
    (tested: changes tubular pressures by < 0.003 kPa); cutoff=0 is exact.
    Tips are solved `batch` at a time to limit memory.
    g_cell: whole-cell (leak) conductance per cell; the paper's G_CELL by
            default, smaller values give a longer length constant
            (see g_cell_for_length_constant).
    """
    G, last = electrical_conductance_matrix(tree, g_cell)
    solver = splu(G)                                   # factorise once, reuse for every tip
    aa = np.flatnonzero(tree.is_aa)
    tips = last[aa]
    n_aa = len(aa)
    n_units = last[-1] + 1          # the last vessel's last unit is the final unit

    g_rows, g_cols, g_vals = [], [], []
    for start in range(0, n_aa, batch):
        sources = np.arange(start, min(start + batch, n_aa))   # nephrons injecting current
        currents = np.zeros((n_units, len(sources)))
        currents[tips[sources], np.arange(len(sources))] = 1.0
        V = solver.solve(currents)[tips]                       # V[j, s]: voltage at tip j

        source_V = V[sources, np.arange(len(sources))]          # voltage at each injecting tip
        gamma = scale * V / source_V[None, :]
        gamma[sources, np.arange(len(sources))] = 0.0          # no self-coupling
        
        j, s = np.nonzero(gamma >= cutoff)
        g_rows.append(j)
        g_cols.append(sources[s])
        g_vals.append(gamma[j, s])

    return sp.csr_matrix((np.concatenate(g_vals), (np.concatenate(g_rows), np.concatenate(g_cols))),
                         shape=(n_aa, n_aa))


def effective_length_constant(tree, g_cell=G_CELL, n_sample=200, seed=0):
    """Apparent decay length [µm] of the voltage along afferent arterioles for
    a current injected at the glomerular tip: fit V ~ exp(-x / lambda) along
    each AA (x = distance from the tip). Includes the loading by the parent
    vessel, so it is comparable to measured conducted-response length
    constants. Returns the median over sampled AAs (at least 3 units long)."""
    G, last = electrical_conductance_matrix(tree, g_cell)
    solver = splu(G)
    n_units = last[-1] + 1
    units = np.maximum(1, np.rint(tree.lengths / L_CELL)).astype(int)
    first = last - units + 1                   # upstream unit of each vessel

    rng = np.random.default_rng(seed)
    aa = np.flatnonzero(tree.is_aa & (units >= 3))
    aa = rng.choice(aa, min(n_sample, len(aa)), replace=False)

    # Unit current at each sampled AA tip, one column per AA
    currents = np.zeros((n_units, len(aa)))
    currents[last[aa], np.arange(len(aa))] = 1.0
    V = solver.solve(currents)

    lambdas = []
    for col, v in enumerate(aa):
        idx = np.arange(first[v], last[v] + 1)      # units along this AA
        x = (last[v] - idx) * L_CELL                 # distance from the tip
        slope = np.polyfit(x, np.log(V[idx, col]), 1)[0]
        lambdas.append(-1 / slope)
    return float(np.median(lambdas))


def g_cell_for_length_constant(tree, target=LENGTH_CONSTANT_MEASURED,
                               cable_lambdas=(150, 250, 400, 600, 900, 1400, 2000)):
    """Leak conductance per cell that gives an apparent AA length constant of
    `target` µm in this tree. The cable length constant L_CELL*sqrt(G_GAP/g_cell)
    is varied over cable_lambdas, the apparent value measured for each
    (effective_length_constant), and the target interpolated.
    Returns g_cell, the cable length constant and the (cable, apparent) table."""
    apparent = [effective_length_constant(tree, G_GAP * (L_CELL / lam) ** 2)
                for lam in cable_lambdas]
    cable = float(np.interp(target, apparent, cable_lambdas))
    return G_GAP * (L_CELL / cable) ** 2, cable, list(zip(cable_lambdas, apparent))

class NephronNetwork:
    """The tree and its nephrons as one ODE system (Eqs 3-4 and 8-13).

    State vector y = [P (one pressure per node), nephron states (6 x n_nephrons)].
    Nodes are the downstream ends of non-AA vessels, in the same order as
    steady_state_pressures. Each nephron draws blood from the node its AA
    branches from (see the AA note above).
    """

    def __init__(self, tree, p_root=P_ROOT, gamma=None, seed=0, T_spread=0.1,
                 coupling_form="paper"):
        """Set up the network for one tree.

        p_root:   pressure at the root of the tree [kPa]
        gamma:    electrical coupling matrix (from electrical_coupling), or None
        seed:     random seed for nephron variability and starting states
        T_spread: relative SD of each nephron's TGF delay T (assumption: 10%)
        coupling_form: "paper"     Psi*_j = Psi_j + sum_k gamma_jk Psi_k
                       "deviation" Psi*_j = Psi_j + sum_k gamma_jk (Psi_k - Psi_eq):
                                   neighbours pass on only their oscillation,
                                   not a constant extra constriction
        """
        self.p_root = p_root
        self.tree = tree
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.coupling_form = coupling_form
        n = len(tree.diameters)

        # Nodes: non-AA vessels, numbered 0..m-1
        node_ids = np.flatnonzero(~tree.is_aa)
        node_index = np.full(n, -1)
        node_index[node_ids] = np.arange(len(node_ids))
        self.n_nodes = len(node_ids)
        self.R = vessel_resistance(tree.diameters[node_ids], tree.lengths[node_ids])

        # Upstream node of each node (-1 for the root, fed at p_root)
        parent_vessel = tree.parent_ids[node_ids]
        self.upstream = np.full(self.n_nodes, -1)
        has_parent = parent_vessel >= 0
        self.upstream[has_parent] = node_index[parent_vessel[has_parent]]

        # Nephrons: one per AA, attached to the node its AA branches from
        aa_ids = np.flatnonzero(tree.is_aa)
        self.n_nephrons = len(aa_ids)
        self.nephron_node = node_index[tree.parent_ids[aa_ids]]

        # Nephron variability: each nephron gets its own TGF delay T (different
        # tubule lengths give different TGF periods). Drawn around the paper's
        # 13.5 s with relative SD T_spread, clipped to +/-50%.
        self.T = nephron.T_DELAY * (1 + T_spread * self.rng.standard_normal(self.n_nephrons))
        self.T = np.clip(self.T, 0.5 * nephron.T_DELAY, 1.5 * nephron.T_DELAY)

        # Summing matrices: flow leaving each node into its daughter vessels
        # and into its nephrons (row = node, 1 for each daughter / nephron)
        child = np.flatnonzero(has_parent)
        self.daughter_sum = sp.csr_matrix(
            (np.ones(len(child)), (self.upstream[child], child)),
            shape=(self.n_nodes, self.n_nodes))
        self.nephron_sum = sp.csr_matrix(
            (np.ones(self.n_nephrons), (self.nephron_node, np.arange(self.n_nephrons))),
            shape=(self.n_nodes, self.n_nephrons))

    def split(self, y):
        """Split the state vector into node pressures and nephron states (6, N)."""
        P = y[:self.n_nodes]
        X = y[self.n_nodes:].reshape(6, self.n_nephrons)
        return P, X

    def coupling_input(self, X):
        """Each nephron's own TGF activation Psi and its neighbours' added
        input, so that Psi* = Psi + input (form: see __init__)."""
        psi = nephron.tgf_activation(X[5], self.T)
        if self.gamma is None:
            return psi, np.zeros_like(psi)
        if self.coupling_form == "deviation":
            return psi, self.gamma @ (psi - nephron.PSI_EQ)
        return psi, self.gamma @ psi

    def rhs(self, t, y, coupling=None):
        """Time derivatives of the whole network.
        coupling: neighbours' input to each nephron's TGF activation. Computed
        from y when None (normal use); held fixed while building the Jacobian."""
        P, X = self.split(y)

        # Flow through each vessel into its node: (P_upstream - P) / R
        P_upstream = np.where(self.upstream >= 0, P[self.upstream], self.p_root)
        vessel_flow = (P_upstream - P) / self.R

        # Each nephron's arterial pressure and blood flow, (Pa - Pg) / Ra
        Pa = P[self.nephron_node]
        Pt, r = X[0], X[1]
        Ra = nephron.afferent_resistance(r)
        Ce = nephron.efferent_protein(Pt, Ra, Pa)
        Pg = nephron.glomerular_pressure(Ce, Pt)
        nephron_flow = (Pa - Pg) / Ra

        # Eqs 3-4: C_hdr dP/dt = flow in - flow out to daughters - flow to nephrons
        dP = (vessel_flow - self.daughter_sum @ vessel_flow
              - self.nephron_sum @ nephron_flow) / C_HDR

        # Eqs 8-13 with electrical coupling: Psi* = Psi + neighbours' input
        psi, neighbours = self.coupling_input(X)
        if coupling is not None:
            neighbours = coupling
        dX = nephron.nephron_rhs(t, X, Pa, psi=psi + neighbours, T=self.T)
        return np.concatenate([dP, dX.ravel()])

    def jacobian_sparsity(self, include_coupling=True):
        """Which state variables each derivative depends on. Lets the stiff
        solver estimate its Jacobian cheaply. include_coupling=False gives the
        pattern without neighbour links (used by the exact-coupling Jacobian)."""
        m, k = self.n_nodes, self.n_nephrons
        nephron_var = lambda a: m + a * k + np.arange(k)   # indices of state a for all nephrons
        rows, cols = [], []

        # Node pressures depend on themselves, their upstream and daughter nodes
        rows.append(np.arange(m)); cols.append(np.arange(m))
        child = np.flatnonzero(self.upstream >= 0)
        rows += [child, self.upstream[child]]
        cols += [self.upstream[child], child]

        # Nodes depend on Pt and r of their nephrons (through nephron flow)
        for a in (0, 1):
            rows.append(self.nephron_node); cols.append(nephron_var(a))

        # Each nephron depends on its own 6 states and its node's pressure
        for a in range(6):
            for b in range(6):
                rows.append(nephron_var(a)); cols.append(nephron_var(b))
            rows.append(nephron_var(a)); cols.append(self.nephron_node)

        # Coupling: each nephron's radius dynamics depend on its neighbours' X3
        if include_coupling and self.gamma is not None:
            j, kk = self.gamma.nonzero()
            rows.append(m + 2 * k + j)
            cols.append(m + 5 * k + kk)

        rows, cols = np.concatenate(rows), np.concatenate(cols)
        size = m + 6 * k
        return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(size, size))

    def prepare_exact_jacobian(self, jac_cutoff=0.0):
        """Set up the 'exact coupling' Jacobian (see jacobian).
        jac_cutoff: couplings below this are left out of the Jacobian only
        (never out of the equations). The Jacobian only guides the solver's
        Newton steps, so this changes speed, not the answer."""
        pattern = self.jacobian_sparsity(include_coupling=False).tocsc()
        self._groups = group_columns(pattern)          # columns that can be nudged together
        coo = pattern.tocoo()
        self._j_rows, self._j_cols = coo.row, coo.col

        self._g_rows = self._g_cols = self._g_vals = None
        if self.gamma is not None:
            g = sp.coo_matrix(self.gamma)
            keep = g.data >= jac_cutoff
            self._g_rows, self._g_cols, self._g_vals = g.row[keep], g.col[keep], g.data[keep]

    def jacobian(self, t, y):
        """Jacobian of rhs in two parts:
        1. Local part (tree pressures, each nephron's own equations): finite
           differences with the neighbours' input held fixed, so nephrons can
           be nudged in a few groups, as for an uncoupled network.
        2. Coupling part, written out exactly: neighbour k's X3 changes
           nephron j's radius acceleration through
           d(dvr_j)/d(X3_k) = -Pact(r_j) / OMEGA * gamma_jk * dPsi_k/dX3_k
           (same for both coupling forms)."""
        m, k = self.n_nodes, self.n_nephrons
        n = len(y)
        _, X = self.split(y)
        _, neighbours = self.coupling_input(X)
        f0 = self.rhs(t, y, coupling=neighbours)

        # 1. Local part: one extra rhs evaluation per column group
        h = np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(y))
        n_groups = self._groups.max() + 1
        DF = np.empty((n, n_groups))
        for g in range(n_groups):
            y_step = y + np.where(self._groups == g, h, 0.0)
            DF[:, g] = self.rhs(t, y_step, coupling=neighbours) - f0
        step = (y + h) - y                                  # the step actually taken
        vals = DF[self._j_rows, self._groups[self._j_cols]] / step[self._j_cols]
        J = sp.csc_matrix((vals, (self._j_rows, self._j_cols)), shape=(n, n))

        # 2. Coupling part, exact
        if self._g_rows is not None and len(self._g_rows):
            r = X[1]
            dpsi = nephron.tgf_activation_derivative(X[5], self.T)
            coupling_vals = (-nephron.active_pressure(r[self._g_rows]) / nephron.OMEGA
                             * self._g_vals * dpsi[self._g_cols])
            J = J + sp.csc_matrix((coupling_vals, (m + 2 * k + self._g_rows,
                                                   m + 5 * k + self._g_cols)), shape=(n, n))
        return J

    def initial_state(self):
        """Node pressures from the steady-state solution. Each nephron starts at
        a random point of one single-nephron oscillation cycle (Pa = 12.4 kPa),
        so nephrons do not start in phase."""
        P0, _ = steady_state_pressures(self.tree, p_root=self.p_root)
        cycle = solve_ivp(nephron.nephron_rhs, (0, 600), nephron.INITIAL_STATE, args=(12.4,),
                          max_step=0.5, rtol=1e-7, atol=1e-9,
                          t_eval=np.arange(564, 600, 0.5)).y      # last ~36 s = one cycle
        X0 = cycle[:, self.rng.integers(0, cycle.shape[1], self.n_nephrons)]
        return np.concatenate([P0, X0.ravel()])

    def simulate(self, t_end=600.0, t_eval=None, y0=None, t_start=0.0, rtol=1e-6, atol=1e-8,
                 jacobian="estimated", jac_cutoff=0.0):
        """Integrate the network from t_start to t_end [s] with an implicit (BDF)
        solver. The system is stiff: node pressures settle in ~1e-4 s, nephrons
        in seconds.
        t_eval: times at which to store the solution (default: solver's own steps).
        y0: starting state (default: initial_state(), used for t_start = 0).
        jacobian: "estimated" - solver estimates it from the sparsity pattern
                                (slow when gamma is dense, e.g. long length constants)
                  "exact"     - local part estimated, coupling part exact (see jacobian)
        jac_cutoff: with "exact", couplings below this are left out of the
                    Jacobian (not the equations)."""
        if y0 is None:
            y0 = self.initial_state()
        if jacobian == "exact":
            self.prepare_exact_jacobian(jac_cutoff)
            return solve_ivp(self.rhs, (t_start, t_end), y0, method="BDF",
                             jac=self.jacobian, t_eval=t_eval, rtol=rtol, atol=atol)
        return solve_ivp(self.rhs, (t_start, t_end), y0, method="BDF",
                         jac_sparsity=self.jacobian_sparsity(), t_eval=t_eval,
                         rtol=rtol, atol=atol)
    
def nephron_outputs(net, y):
    """Per-nephron quantities from one network state: tubular pressure Pt,
    arteriole radius r, arterial pressure Pa, filtration and efferent flow."""
    P, X = net.split(y)
    Pa = P[net.nephron_node]
    Pt, r = X[0], X[1]
    Ra = nephron.afferent_resistance(r)
    Ce = nephron.efferent_protein(Pt, Ra, Pa)
    Pg = nephron.glomerular_pressure(Ce, Pt)
    return Pt, r, Pa, nephron.filtration(Ce, Pa, Pg, Ra), nephron.efferent_flow(Pg)


def run_full_kidney(model="KSABT", seed=0, d_initial=530, p_root=P_ROOT, coupled=True,
                    T_spread=0.1, g_cell=G_CELL, scale=COUPLING_SCALE, coupling_form="paper",
                    gamma_cutoff=1e-4, jacobian="exact", jac_cutoff=0.0,
                    t_settle=500.0, t_record=1800.0, chunk=300.0, dt_save=1.0, out_dir=None):
    """Long network simulation, run in chunks so progress is saved as it goes.

    1. Settle for t_settle seconds (only the end state kept: transients from the start).
    2. Record for t_record seconds, saving every dt_save seconds (float32):
       per nephron Pt, r, Pa, F_filt; whole kidney total F_eff and F_filt.
    Each chunk is written to out_dir/chunk_<t>.npz, and the full state to
    out_dir/checkpoint.npz. If interrupted, rerunning the same call resumes
    from the checkpoint (the tree, nephron delays and starting states are
    rebuilt identically from the seed).

    Coupling settings (used when coupled=True):
      g_cell:        leak conductance per cell; G_CELL = paper (E), smaller = longer
                     length constant (A; see g_cell_for_length_constant)
      scale:         coupling scale (0.25 for E, 1 for A)
      coupling_form: "paper" (E) or "deviation" (A)
      gamma_cutoff:  smallest coupling kept in gamma; 1e-4 tested for E and for
                     A-150 (identical statistics to 1e-6; see cutoff_test.py)
    jacobian / jac_cutoff: see NephronNetwork.simulate ("exact" verified against
                           "estimated": same solution).

    Folder names include the coupling settings (except for the paper's E) and
    the nephron settings (myogenic response, re-centring; except for the
    paper's nephron), so different runs never share a folder. Each folder
    records its nephron settings, and resuming a folder made with different
    settings is refused. The coupling cache depends only on the tree and the
    coupling settings, not on the nephron. Returns the output folder.
    """
    # --- Names: the paper's settings keep the original names ---
    is_paper = (g_cell == G_CELL and scale == COUPLING_SCALE
                and coupling_form == "paper" and gamma_cutoff == 1e-4)
    if not coupled:
        coupling_label = "uncoupled"
    elif is_paper:
        coupling_label = "coupled"
    else:
        coupling_label = f"coupled-{coupling_form}-g{g_cell:.3g}-s{scale:g}-c{gamma_cutoff:g}"

    nephron_label = ""
    if nephron.MYO_STRENGTH != 0 or nephron.ARTERIAL_SHARE != 0:
        nephron_label = (f"_myo{nephron.MYO_STRENGTH:g}{nephron.MYO_SENSE}"
                         f"_art{nephron.ARTERIAL_SHARE:g}")

    name = (f"{model}_seed{seed}_D{d_initial:g}_P{p_root:g}_{coupling_label}"
            f"_Tspread{T_spread:g}{nephron_label}")
    out_dir = out_dir or os.path.join("results", name)
    os.makedirs(out_dir, exist_ok=True)

    # --- Record the nephron settings; refuse to resume a folder made with different ones ---
    settings = {"MYO_STRENGTH": nephron.MYO_STRENGTH, "MYO_SENSE": nephron.MYO_SENSE,
                "ARTERIAL_SHARE": nephron.ARTERIAL_SHARE, "BETA": nephron.BETA}
    settings_file = os.path.join(out_dir, "nephron_settings.json")
    if os.path.exists(settings_file):
        with open(settings_file) as f:
            saved = json.load(f)
        if saved != settings:
            raise RuntimeError(f"{out_dir} was made with nephron settings {saved}, "
                               f"but the current settings are {settings}")
    else:
        with open(settings_file, "w") as f:
            json.dump(settings, f, indent=2)

    # --- Tree and (cached) electrical coupling ---
    tree = VascularTree(seed=seed, model=model, d_initial=d_initial)
    tree.grow_tree()
    gamma = None
    if coupled:
        gamma_file = f"results/gamma_{model}_seed{seed}_D{d_initial:g}.npz"
        if not is_paper:
            gamma_file = gamma_file.replace(
                ".npz", f"_g{g_cell:.3g}_s{scale:g}_c{gamma_cutoff:g}.npz")
        if os.path.exists(gamma_file):
            gamma = sp.load_npz(gamma_file)
        else:
            start = time.time()
            gamma = electrical_coupling(tree, scale=scale, cutoff=gamma_cutoff, g_cell=g_cell)
            sp.save_npz(gamma_file, gamma)
            print(f"Coupling matrix built in {time.time() - start:.0f} s: {gamma.nnz} couplings")
    net = NephronNetwork(tree, p_root=p_root, gamma=gamma, seed=seed, T_spread=T_spread,
                         coupling_form=coupling_form)

    # --- Start fresh, or resume from the last completed chunk ---
    checkpoint = os.path.join(out_dir, "checkpoint.npz")
    if os.path.exists(checkpoint):
        saved = np.load(checkpoint)
        t, y = float(saved["t"]), saved["y"]
        print(f"Resuming from t = {t:.0f} s")
    else:
        t, y = 0.0, net.initial_state()

    t_total = t_settle + t_record
    while t < t_total - 1e-9:
        t_next = min(t + chunk, t_total)

        # Save times for this chunk (only the end state while settling; no duplicate at chunk starts)
        if t_next <= t_settle:
            t_eval = [t_next]
        else:
            t_eval = np.arange(max(t, t_settle), t_next + 1e-9, dt_save)
            if t > t_settle and t_eval[0] <= t + 1e-9:
                t_eval = t_eval[1:]          # already saved by the previous chunk

        start = time.time()
        sol = net.simulate(t_next, t_eval=t_eval, y0=y, t_start=t,
                           jacobian=jacobian, jac_cutoff=jac_cutoff)
        if not sol.success:
            raise RuntimeError(f"Solver failed at t = {t:.0f} s: {sol.message}")

        if t_next > t_settle and len(sol.t):
            outputs = [nephron_outputs(net, sol.y[:, i]) for i in range(len(sol.t))]
            Pt, r, Pa, F_filt, F_eff = (np.array(q, dtype=np.float32) for q in zip(*outputs))
            np.savez(os.path.join(out_dir, f"chunk_{t:07.0f}.npz"),
                     t=sol.t, Pt=Pt, r=r, Pa=Pa, F_filt=F_filt,
                     total_F_eff=F_eff.sum(axis=1), total_F_filt=F_filt.sum(axis=1))

        y = sol.y[:, -1]
        t = t_next
        np.savez(checkpoint, t=t, y=y)
        print(f"t = {t:6.0f} / {t_total:.0f} s  ({time.time() - start:.0f} s for this chunk)")

    return out_dir

def load_run(out_dir):
    """Load all saved chunks of a run into one dictionary of arrays:
    t (n_times,), Pt / r / Pa / F_filt (n_times, n_nephrons),
    total_F_eff / total_F_filt (n_times,)."""
    files = sorted(glob.glob(os.path.join(out_dir, "chunk_*.npz")))
    chunks = [np.load(f) for f in files]
    return {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0].files}


def oscillation_stats(run, threshold=0.05):
    """Per nephron: tubular pressure range over the recording, whether it
    oscillates (range > threshold kPa), and its dominant frequency (Hz)."""
    t, Pt = run["t"], run["Pt"]
    amplitude = Pt.max(axis=0) - Pt.min(axis=0)
    oscillating = amplitude > threshold

    spectrum = np.abs(np.fft.rfft(Pt - Pt.mean(axis=0), axis=0)) ** 2
    freqs = np.fft.rfftfreq(len(t), t[1] - t[0])
    band = (freqs > 0.005) & (freqs < 0.3)
    peak_freq = freqs[band][np.argmax(spectrum[band], axis=0)]
    return amplitude, oscillating, peak_freq


def analyse_run(run, title="", filename="figures/full_kidney_summary.png", time_step=10):
    """Summary of a long network run: printed numbers plus a 6-panel figure.
    Pg is computed on every `time_step`-th saved time to limit memory.
    The orange band marks the single-nephron oscillation range for the
    current nephron settings (nephron.OSC_WINDOW)."""
    t = run["t"]
    Pt, r, Pa, F_filt = run["Pt"], run["r"], run["Pa"], run["F_filt"]

    # Glomerular pressure (comparable to Xu's 50-55 mmHg at the arteriole end)
    sub = slice(None, None, time_step)
    Ra = nephron.afferent_resistance(r[sub].astype(float))
    Ce = nephron.efferent_protein(Pt[sub].astype(float), Ra, Pa[sub].astype(float))
    Pg = nephron.glomerular_pressure(Ce, Pt[sub])

    # Whole-kidney blood flow (efferent blood + filtrate) and GFR
    rbf = (run["total_F_eff"] + run["total_F_filt"]) * NL_PER_S_TO_ML_PER_MIN
    gfr = run["total_F_filt"] * NL_PER_S_TO_ML_PER_MIN
    amplitude, oscillating, peak_freq = oscillation_stats(run)
    mean_Pa = Pa.mean(axis=0)

    # --- Printed summary ---
    print(title)
    print(f"Nephrons: {Pt.shape[1]}")
    print(f"Pa (arteriole origin): mean {Pa.mean():.2f} kPa ({Pa.mean() / 0.1333:.0f} mmHg), "
          f"5-95% {np.percentile(mean_Pa, 5):.2f}-{np.percentile(mean_Pa, 95):.2f} kPa")
    print(f"Pg (glomerulus):       mean {Pg.mean():.2f} kPa ({Pg.mean() / 0.1333:.0f} mmHg)")
    print(f"Oscillating (Pt range > 0.05 kPa): {oscillating.sum()} ({100 * oscillating.mean():.1f}%)")
    if oscillating.any():
        periods = 1 / peak_freq[oscillating]
        print(f"  periods: median {np.median(periods):.1f} s, "
              f"5-95% {np.percentile(periods, 5):.1f}-{np.percentile(periods, 95):.1f} s")
    print(f"Renal blood flow: mean {rbf.mean():.2f} mL/min (range {rbf.min():.2f}-{rbf.max():.2f})")
    print(f"GFR: mean {gfr.mean():.3f} mL/min; SNGFR mean {F_filt.mean() * 60:.1f} nL/min")

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))

    # Arterial pressure per nephron, with the single-nephron oscillation range
    ax[0, 0].hist(mean_Pa, bins=80, color="tab:blue", alpha=0.8)
    ax[0, 0].axvspan(*nephron.OSC_WINDOW, color="orange", alpha=0.2,
                     label="Single-nephron oscillation range")
    ax[0, 0].set(xlabel="Mean Pa at arteriole origin (kPa)", ylabel="Nephrons",
                 title="Arterial pressure per nephron")
    ax[0, 0].legend(fontsize=8)

    # Oscillation amplitude
    ax[0, 1].hist(amplitude, bins=80, color="tab:blue", alpha=0.8, log=True)
    ax[0, 1].axvline(0.05, color="red", ls="--", label="Oscillation threshold")
    ax[0, 1].set(xlabel="Pt range over recording (kPa)", ylabel="Nephrons",
                 title=f"Oscillation amplitude ({100 * oscillating.mean():.1f}% oscillating)")
    ax[0, 1].legend(fontsize=8)

    # Periods of oscillating nephrons
    if oscillating.any():
        ax[0, 2].hist(1 / peak_freq[oscillating], bins=50, color="tab:green", alpha=0.8)
    ax[0, 2].set(xlabel="Dominant period (s)", ylabel="Oscillating nephrons",
                 title="Periods of oscillating nephrons")

    # Which nephrons oscillate: amplitude vs arterial pressure
    ax[1, 0].scatter(mean_Pa, amplitude, s=1, alpha=0.3)
    ax[1, 0].axvspan(*nephron.OSC_WINDOW, color="orange", alpha=0.2)
    ax[1, 0].set(xlabel="Mean Pa (kPa)", ylabel="Pt range (kPa)",
                 title="Oscillation vs arterial pressure")

    # Whole-kidney blood flow over time
    ax[1, 1].plot(t, rbf, color="black", lw=0.8)
    ax[1, 1].set(xlabel="Time (s)", ylabel="Renal blood flow (mL/min)",
                 title="Whole-kidney blood flow")

    # Its spectrum, with the TGF and myogenic bands
    f, psd = welch(rbf - rbf.mean(), fs=1 / (t[1] - t[0]), nperseg=min(len(t), 1024))
    ax[1, 2].semilogy(f[1:], psd[1:], color="black")
    ax[1, 2].axvspan(*TGF_BAND, color="tab:green", alpha=0.2, label="TGF band")
    ax[1, 2].axvspan(*MYO_BAND, color="tab:red", alpha=0.15, label="Myogenic band")
    ax[1, 2].set(xlabel="Frequency (Hz)", ylabel="Power", title="Blood flow spectrum", xlim=(0, 0.3))
    ax[1, 2].legend(fontsize=8)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.show()


def vascular_distance_setup(tree):
    """Distance along the vessels from the root to the downstream end of each
    vessel, and each vessel's depth (number of vessels from the root)."""
    n = len(tree.parent_ids)
    dist = np.zeros(n)
    depth = np.zeros(n, dtype=int)
    for v in range(n):                       # parents always have lower IDs
        p = tree.parent_ids[v]
        if p >= 0:
            dist[v] = dist[p] + tree.lengths[v]
            depth[v] = depth[p] + 1
        else:
            dist[v] = tree.lengths[v]
    return dist, depth


def path_length(a, b, parent, dist, depth):
    """Length along the vessels between the downstream ends of vessels a and b:
    walk both up to their common ancestor."""
    x, y = a, b
    while depth[x] > depth[y]:
        x = parent[x]
    while depth[y] > depth[x]:
        y = parent[y]
    while x != y:
        x, y = parent[x], parent[y]
    return dist[a] + dist[b] - 2 * dist[x]


def synchrony_vs_distance(run, tree, n_pairs=20000, seed=0, threshold=0.05,
                          filename="figures/synchrony_vs_distance.png", title=""):
    """Phase synchrony of TGF oscillations between pairs of oscillating nephrons,
    against the distance along the vessels between their arteriole origins.
    Synchrony is the phase-locking value |mean(exp(i*(phi_j - phi_k)))|:
    1 = locked together, near 0 = unrelated. Uses at most n_pairs random pairs."""
    t, Pt = run["t"], run["Pt"].astype(float)
    amplitude = Pt.max(axis=0) - Pt.min(axis=0)
    osc = np.flatnonzero(amplitude > threshold)
    if len(osc) < 2:
        print("Fewer than two oscillating nephrons: no synchrony analysis")
        return None

    # TGF phase of each oscillating nephron: band-pass filter, then Hilbert transform
    sos = butter(2, TGF_BAND, btype="band", fs=1 / (t[1] - t[0]), output="sos")
    filtered = sosfiltfilt(sos, Pt[:, osc] - Pt[:, osc].mean(axis=0), axis=0)
    phase = np.angle(hilbert(filtered, axis=0))

    # Arteriole origins (the vessel each AA branches from) and vessel distances
    aa = np.flatnonzero(tree.is_aa)
    origin = tree.parent_ids[aa][osc]
    dist, depth = vascular_distance_setup(tree)

    # All pairs if few enough, otherwise a random sample
    rng = np.random.default_rng(seed)
    if len(osc) * (len(osc) - 1) // 2 <= n_pairs:
        i, j = np.triu_indices(len(osc), 1)
    else:
        i = rng.integers(0, len(osc), n_pairs)
        j = rng.integers(0, len(osc), n_pairs)
        keep = i != j
        i, j = i[keep], j[keep]

    plv = np.abs(np.mean(np.exp(1j * (phase[:, i] - phase[:, j])), axis=0))
    d = np.array([path_length(origin[a], origin[b], tree.parent_ids, dist, depth)
                  for a, b in zip(i, j)])

    # Median synchrony in log-spaced distance bins
    bins = np.geomspace(max(d[d > 0].min(), 1), d.max() + 1, 20)
    centers, medians = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        in_bin = (d >= lo) & (d < hi)
        if in_bin.sum() >= 5:
            centers.append(np.sqrt(lo * hi))
            medians.append(np.median(plv[in_bin]))

    print(f"Synchrony: {len(osc)} oscillating nephrons, {len(plv)} pairs; "
          f"pairs with PLV > 0.9: {100 * np.mean(plv > 0.9):.1f}%")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(np.maximum(d, 1), plv, s=2, alpha=0.3, label="Nephron pairs")
    ax.plot(centers, medians, color="black", lw=2, label="Median")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set(xlabel="Distance along vessels between arteriole origins (µm)",
           ylabel="Phase synchrony (PLV)", title=title or "TGF synchrony vs vascular distance")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.show()
    return d, plv

def plot_pressure_profile(tree, filename="pressure_profile.png"):
    """Where along the tree is pressure lost? Steady-state solution with the
    fixed nephron stand-in (see steady_state_pressures).

    Left:  pressure at every node vs the diameter of the vessel ending there,
           with the median per diameter band.
    Right: histogram of nephron arterial pressures Pa.
    Reference line: ~85 mmHg at the distal end of interlobular arteries in
    normotensive rats (Kallskog et al. 1976, Pflugers Arch 363:205).
    """
    P, Pa = steady_state_pressures(tree)
    node_ids = np.flatnonzero(~tree.is_aa)
    node_diam = tree.diameters[node_ids]
    measured = 85 * KPA_PER_MMHG

    # Median pressure in log-spaced diameter bands
    bins = np.geomspace(node_diam.min(), node_diam.max(), 25)
    centers, medians = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        in_bin = (node_diam >= lo) & (node_diam < hi)
        if in_bin.any():
            centers.append(np.sqrt(lo * hi))
            medians.append(np.median(P[in_bin]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    # Left: pressure vs vessel diameter
    ax1.scatter(node_diam, P, s=1, alpha=0.3, color="tab:blue", label="Nodes")
    ax1.plot(centers, medians, color="black", lw=2, label="Median")
    ax1.axhline(P_ROOT, color="gray", ls="--", lw=1, label=f"Root ({P_ROOT} kPa)")
    ax1.axhline(measured, color="red", ls=":", lw=1.5,
                label="Distal interlobular artery, rat (~85 mmHg)")
    ax1.set_xscale("log")
    ax1.set_xticks([20, 50, 100, 200, 500])
    ax1.xaxis.set_major_formatter(ScalarFormatter())
    ax1.minorticks_off()
    ax1.set_xlabel("Vessel diameter (µm)")
    ax1.set_ylabel("Pressure at vessel end (kPa)")
    ax1.legend(fontsize=7, loc="lower right")

    # Right: nephron arterial pressures
    ax2.hist(Pa, bins=60, color="tab:blue", alpha=0.8)
    ax2.axvline(measured, color="red", ls=":", lw=1.5)
    ax2.axvspan(10, 13, color="green", alpha=0.1, label="Nephron autoregulation range (Fig 7)")
    ax2.set_xlabel("Nephron arterial pressure Pa (kPa)")
    ax2.set_ylabel("Number of nephrons")
    ax2.legend(fontsize=7)

    fig.suptitle(f"{tree.model}, D_initial = {tree.diameters[0]:.0f} µm: nephron Pa mean "
                 f"{Pa.mean():.2f} kPa ({Pa.mean() / KPA_PER_MMHG:.0f} mmHg)")
    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.show()


def plot_network_time_series(p_roots=(10.0, 10.8, 12.5), d_initial=40, t_end=600.0, seed=0,
                             filename="figures/network_time_series.png"):
    """Tubular pressure Pt of every nephron over time, ABT vs KSABT, like the
    bottom panel of Fig 11. One row per feeding pressure at the tree's root.
    Each line is one nephron, coloured by its arterial pressure Pa
    (dark = lowest, yellow = highest)."""
    models = ("ABT", "KSABT")
    fig, axes = plt.subplots(len(p_roots), len(models), figsize=(11, 3.2 * len(p_roots)),
                             sharex=True, squeeze=False)
    t_eval = np.linspace(0, t_end, int(t_end * 2) + 1)    # every 0.5 s

    for row, p_root in enumerate(p_roots):
        for col, model in enumerate(models):
            tree = VascularTree(seed=seed, model=model, d_initial=d_initial)
            tree.grow_tree()
            net = NephronNetwork(tree, p_root=p_root)
            sol = net.simulate(t_end, t_eval=t_eval)

            P = sol.y[:net.n_nodes]                                   # node pressures over time
            Pt = sol.y[net.n_nodes:net.n_nodes + net.n_nephrons]      # tubular pressure, row 0 of X
            Pa = P[net.nephron_node].mean(axis=1)                     # each nephron's average Pa

            # Colour each nephron by its Pa
            spread = max(np.ptp(Pa), 1e-9)
            colors = plt.cm.viridis((Pa - Pa.min()) / spread)

            ax = axes[row, col]
            for k in np.argsort(Pa):
                ax.plot(sol.t, Pt[k], color=colors[k], lw=0.8)
            ax.axhline(0, color="gray", lw=0.5, ls="--")
            ax.set_title(f"{model}, feeding {p_root} kPa: {net.n_nephrons} nephrons, "
                         f"Pa {Pa.min():.1f}-{Pa.max():.1f} kPa", fontsize=9)
            ax.set_ylabel("Pt (kPa)")

    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.show()


def coupled_pair_rhs(t, y, Pa, gamma):
    """Two nephrons coupled only electrically, each at fixed arterial pressure
    Pa[i]: Psi*_1 = Psi_1 + gamma * Psi_2 and vice versa."""
    X = y.reshape(6, 2)
    psi = nephron.tgf_activation(X[5])
    psi = psi + gamma * psi[::-1]               # each gets gamma times the other's
    return nephron.nephron_rhs(t, X, Pa, psi=psi).ravel()

def pressure_sweep(model, p_roots, d_initial=40, seed=0, t_end=900.0, t_settle=500.0):
    """Run one tree at each feeding pressure in p_roots, with electrical coupling.
    After transients (t_settle), record for every nephron its tubular pressure
    range and its mean efferent flow and filtration.
    Returns arrays of shape (len(p_roots), n_nephrons)."""
    tree = VascularTree(seed=seed, model=model, d_initial=d_initial)
    tree.grow_tree()
    gamma = electrical_coupling(tree)
    t_eval = np.arange(0, t_end + 0.5, 0.5)
    results = {"Pt_min": [], "Pt_max": [], "F_eff": [], "F_filt": []}

    for p_root in p_roots:
        net = NephronNetwork(tree, p_root=p_root, gamma=gamma)
        sol = net.simulate(t_end, t_eval=t_eval)
        after_settle = sol.t > t_settle

        # Node pressures and nephron states after transients
        P = sol.y[:net.n_nodes, after_settle]
        X = sol.y[net.n_nodes:, after_settle].reshape(6, net.n_nephrons, -1)
        Pa = P[net.nephron_node]
        Pt, r = X[0], X[1]

        # Glomerular quantities for every nephron at every saved time
        Ra = nephron.afferent_resistance(r)
        Ce = nephron.efferent_protein(Pt, Ra, Pa)
        Pg = nephron.glomerular_pressure(Ce, Pt)

        results["Pt_min"].append(Pt.min(axis=1))
        results["Pt_max"].append(Pt.max(axis=1))
        results["F_eff"].append(nephron.efferent_flow(Pg).mean(axis=1))
        results["F_filt"].append(nephron.filtration(Ce, Pa, Pg, Ra).mean(axis=1))

    return {key: np.array(values) for key, values in results.items()}


def plot_figures_11_12(p_roots=np.arange(8, 18.01, 0.5), filename="figures/fig11_12.png"):
    """Recreate Fig 11 (middle) and Fig 12 for 40 µm ABT and KSABT trees.
    Row 1: each nephron's tubular pressure range (a vertical bar = oscillating).
    Rows 2-3: total efferent flow and filtration (black, left axis) and
    per-nephron values (grey, right axis)."""
    models = ("ABT", "KSABT")
    fig, axes = plt.subplots(3, 2, figsize=(10, 10), sharex=True)

    for col, model in enumerate(models):
        res = pressure_sweep(model, p_roots)
        n = res["Pt_min"].shape[1]
        colors = plt.cm.tab20(np.arange(n) % 20)

        # Row 1: tubular pressure range per nephron
        ax = axes[0, col]
        for k in range(n):
            ax.vlines(p_roots, res["Pt_min"][:, k], res["Pt_max"][:, k],
                      color=colors[k], lw=2, alpha=0.7)
            ax.plot(p_roots, res["Pt_min"][:, k], "o", ms=2, color=colors[k])
            ax.plot(p_roots, res["Pt_max"][:, k], "o", ms=2, color=colors[k])
        ax.axhline(0, color="gray", lw=0.5, ls="--")
        ax.set_title(f"{model} (40 µm, {n} nephrons)")
        ax.set_ylabel("Pt range (kPa)")

        # Rows 2-3: total and per-nephron flows
        for row, key, label in [(1, "F_eff", "Total F_eff (nL/s)"),
                                (2, "F_filt", "Total F_filt (nL/s)")]:
            ax = axes[row, col]
            ax.plot(p_roots, res[key].sum(axis=1), color="black", lw=2)
            ax.set_ylabel(label)
            per_nephron = ax.twinx()
            per_nephron.plot(p_roots, res[key], color="gray", lw=0.6, alpha=0.6)
            per_nephron.set_ylabel("Per nephron (nL/s)", color="gray")

    for ax in axes[-1]:
        ax.set_xlabel("Feeding pressure P_root (kPa)")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.show()

def plot_figure_10_right(Pa=(12.0, 12.8), gammas=(0.05, 0.1), t_end=3000.0,
                         window=200.0, filename="figures/fig10_right.png"):
    """Recreate Fig 10 (right): tubular pressure of two neighbouring nephrons at
    two coupling strengths. The nephrons differ in arterial pressure Pa (the
    paper does not say how its pair differs) and start slightly apart.
    Shows the last `window` seconds, after transients."""
    X0 = np.stack([nephron.INITIAL_STATE,
                   nephron.INITIAL_STATE * np.array([1, 1.02, 1, 0.97, 0.97, 0.97])], axis=1)

    fig, axes = plt.subplots(len(gammas), 1, figsize=(6, 2.6 * len(gammas)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, gamma in zip(axes, gammas):
        sol = solve_ivp(coupled_pair_rhs, (0, t_end), X0.ravel(), args=(np.array(Pa), gamma),
                        max_step=0.5, rtol=1e-7, atol=1e-9, t_eval=np.arange(0, t_end, 0.25))
        Pt = sol.y.reshape(6, 2, -1)[0]
        shown = sol.t >= t_end - window

        ax.plot(sol.t[shown], Pt[0, shown], color="tab:blue", lw=1,
                label=f"Nephron 1 (Pa = {Pa[0]} kPa)")
        ax.plot(sol.t[shown], Pt[1, shown], color="tab:green", lw=1,
                label=f"Nephron 2 (Pa = {Pa[1]} kPa)")
        ax.set_ylabel("Pt (kPa)")
        ax.set_title(f"Coupling strength γ = {gamma}", fontsize=10)

    axes[0].legend(fontsize=8, loc="lower left")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.show()


def coupling_summary(gamma, thresholds=(0.01, 0.05, 0.1), title="",
                     filename="figures/coupling_summary.png"):
    """How strong is electrical coupling in this tree? Prints how many nephron
    pairs (and nephrons) have coupling >= each threshold, and plots:
      left:  histogram of all coupling strengths gamma,
      right: % of nephrons whose strongest neighbour has coupling >= gamma.
    The shaded band (0.05-0.1) is where two nephrons go from drifting apart to
    synchronising in Fig 10. gamma is the (sparse) matrix from electrical_coupling.
    """
    gamma = sp.csr_matrix(gamma)
    n_nephrons = gamma.shape[0]
    values = gamma.data                                       # all stored coupling strengths
    strongest = np.asarray(gamma.max(axis=1).todense()).ravel()   # each nephron's strongest

    # --- Printed summary ---
    print(f"{n_nephrons} nephrons, {gamma.nnz} coupled pairs (gamma >= cutoff)")
    for threshold in thresholds:
        strong = gamma.multiply(gamma >= threshold).tocsr()
        strong.eliminate_zeros()
        if strong.nnz:
            involved = np.unique(np.concatenate(strong.nonzero()))
        else:
            involved = []
        print(f"gamma >= {threshold}: {strong.nnz} pairs, {len(involved)} nephrons "
              f"({100 * len(involved) / n_nephrons:.1f}%)")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    # --- Left: distribution of all coupling strengths ---
    bins = np.geomspace(max(values.min(), 1e-5), values.max() * 1.05, 50)
    ax1.hist(values, bins=bins, color="tab:blue", alpha=0.8)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.axvspan(0.05, 0.1, color="orange", alpha=0.2, label="Synchronisation range (Fig 10)")
    ax1.set_xlabel("Coupling strength γ")
    ax1.set_ylabel("Number of nephron pairs")
    ax1.set_title("All coupled pairs")
    ax1.legend(fontsize=8)

    # --- Right: fraction of nephrons with at least one neighbour above gamma ---
    x = np.geomspace(1e-4, max(strongest.max(), 0.2), 200)
    percent = [100 * np.mean(strongest >= value) for value in x]
    ax2.plot(x, percent, color="black")
    ax2.axvspan(0.05, 0.1, color="orange", alpha=0.2)
    ax2.set_xscale("log")
    ax2.set_ylim(0, 100)
    ax2.set_xlabel("Coupling strength γ")
    ax2.set_ylabel("% of nephrons with a neighbour ≥ γ")
    ax2.set_title("Each nephron's strongest coupling")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.show()

if __name__ == "__main__":
    # Full kidney with random starts and 10% nephron variability (~35 min)
    out_dir = run_full_kidney(model="KSABT", seed=0, d_initial=530, T_spread=0.1)
    run = load_run(out_dir)

    analyse_run(run, title="KSABT full kidney, seed 0, P_root 16.9 kPa, coupled, T spread 10%",
                filename="figures/full_kidney_summary_KSABT_Tspread0.1.png")

    tree = VascularTree(seed=0, model="KSABT", d_initial=530)
    tree.grow_tree()
    synchrony_vs_distance(run, tree, title="KSABT full kidney: TGF synchrony (T spread 10%)",
                          filename="figures/synchrony_KSABT_full_Tspread0.1.png")
