"""Helpers that combine the tree (trees.py) with the nephron model (nephron.py).

mean_nephron_quantities : time-mean blood flow and glomerular pressure from a saved run
tree_pressures          : pressure along the tree for given nephron blood flows
steady_state_flows      : nephron blood flows with the tree, nephrons at rest (no time simulation)

Importing this module changes no model settings; scripts set their own.
"""

import numpy as np
from tqdm import tqdm

import nephron
import network


def mean_nephron_quantities(run, time_step=10):
    """Time-mean blood flow and glomerular pressure of every nephron in a saved run.

    Parameters
    ----------
    run : dict
        Output of network.load_run.
    time_step : int
        Use every time_step-th saved time point.

    Returns
    -------
    Q : ndarray
        Mean blood flow into each nephron, (Pa - Pg) / Ra [nL/s].
    Pg : ndarray
        Mean glomerular pressure [kPa].
    """
    idx = np.arange(0, len(run["t"]), time_step)
    Q = np.zeros(run["Pa"].shape[1])
    Pg_sum = np.zeros_like(Q)
    for i in tqdm(idx, desc="nephron flows"):
        Pa, Pt, r = (run[k][i].astype(float) for k in ("Pa", "Pt", "r"))
        Ra = nephron.afferent_resistance(r)
        Pg = nephron.glomerular_pressure(nephron.efferent_protein(Pt, Ra, Pa), Pt)
        Q += (Pa - Pg) / Ra
        Pg_sum += Pg
    return Q / len(idx), Pg_sum / len(idx)


def tree_pressures(tree, Q_nephron, p_root):
    """Pressure at the downstream end of every tree vessel (Poiseuille flow).

    Parameters
    ----------
    tree : trees.VascularTree
    Q_nephron : ndarray
        Blood flow into each nephron [nL/s], in arteriole-ID order.
    p_root : float
        Pressure at the root [kPa].

    Returns
    -------
    P : ndarray
        Pressure per vessel [kPa]. NaN for arterioles, whose resistance is part
        of the nephron model (Ra).
    """
    n = len(tree.diameters)
    flow = np.zeros(n)
    flow[np.flatnonzero(tree.is_aa)] = Q_nephron
    for v in range(n - 1, 0, -1):          # daughters have higher IDs than parents
        flow[tree.parent_ids[v]] += flow[v]
    R = network.vessel_resistance(tree.diameters, tree.lengths)
    P = np.full(n, np.nan)
    for v in range(n):
        if tree.is_aa[v]:
            continue
        upstream = p_root if tree.parent_ids[v] == -1 else P[tree.parent_ids[v]]
        P[v] = upstream - R[v] * flow[v]
    return P


def steady_state_flows(tree, p_root, tol=1e-6, max_iter=3000):
    """Nephron blood flows with the tree at steady state, nephrons at rest.

    Each nephron has relative radius r = 1 and tubular pressure fixed at
    nephron.INITIAL_STATE. Tree pressures and nephron flows (Pa - Pg) / Ra are
    solved together by damped fixed-point iteration.

    Parameters
    ----------
    tree : trees.VascularTree
    p_root : float
        Pressure at the root [kPa].
    tol : float
        Stop when no nephron flow changes by more than tol [nL/s].
    max_iter : int

    Returns
    -------
    Q : ndarray
        Blood flow into each nephron [nL/s].
    Pa : ndarray
        Pressure at each arteriole inlet [kPa].
    Pg : ndarray
        Glomerular pressure [kPa].
    n_iter : int
        Iterations used.
    """
    aa = np.flatnonzero(tree.is_aa)
    parent = tree.parent_ids[aa]
    Pt = float(nephron.INITIAL_STATE[0])
    Ra = float(nephron.afferent_resistance(1.0))
    Q = np.full(len(aa), 0.5)
    for n_iter in range(max_iter):
        P = tree_pressures(tree, Q, p_root)
        Pa = np.maximum(P[parent], Pt + 0.5)       # keep inlet above tubular pressure
        Pg = nephron.glomerular_pressure(
            nephron.efferent_protein(np.full(len(aa), Pt), Ra, Pa), Pt)
        Q_new = (Pa - Pg) / Ra
        if np.abs(Q_new - Q).max() < tol:
            break
        Q = 0.8 * Q + 0.2 * Q_new
    return Q, Pa, Pg, n_iter