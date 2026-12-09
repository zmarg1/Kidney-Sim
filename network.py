"""Blood flow through the renal arterial tree with one nephron per afferent arteriole
(Postnov et al., 2016, Methods, Eqs 1-4).
 
The tree comes from trees.py and the nephron model from nephron.py. Each
non-AA vessel ends in a node with compliance C_HDR; each nephron draws blood
from the node its afferent arteriole (AA) branches from. The whole system is
one stiff ODE system, solved with BDF. Electrical coupling between nephrons
is not included (it is off in all reported results).
Units: pressure kPa, flow nL/s, length and diameter µm, time s.
 
Changes from Postnov et al. (2016)
----------------------------------
1. Root pressure P_ROOT = 16.9 kPa (127 mmHg) instead of 13.3 kPa. Källskog et
   al. (1976), the paper's source for intrarenal pressures, report systemic
   pressure of 125-130 mmHg in the same rats and ~85 mmHg at the end of the
   interlobular arteries.
2. Plasma viscosity PLASMA_VISCOSITY = 1.33 cP. Eq 2 (Pries et al. 1994) gives
   viscosity relative to plasma, not in cP; it is multiplied here by rat plasma
   viscosity at 37 °C (Viscor et al. 2003). The paper uses 1.0 in effect.
3. Nephron TGF delays vary between nephrons: relative SD T_spread (default 10 %),
   clipped to +/-50 %. Assumption; the paper does not give a value.
 
Saved runs
----------
run_full_kidney saves each run to its own folder (default results/<name>, the
name built from the settings): chunk_<t>.npz files with the recorded data,
checkpoint.npz with the last state, and run_settings.json. Rerunning the same
call resumes from the checkpoint; resuming with different settings is refused.
 
References
----------
Postnov DD et al. (2016) PLoS Comput Biol 12(7):e1004922.
Pries AR et al. (1994) Circ Res 75(5):904-915.
Källskog Ö, Lindbom LO, Ulfendahl HR, Wolgast M (1976) Pflügers Arch 363:205-210.
Viscor G et al. (2003) J Physiol Biochem 59(4):277-286.
"""
 
import glob
import json
import os
import time
 
import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from scipy.optimize._numdiff import group_columns   # the column grouping solve_ivp uses
from scipy.sparse.linalg import spsolve
 
import nephron
import trees
from trees import VascularTree
 
 
# --- Parameters (Postnov et al. 2016, Table 2, except where noted) ---
P_ROOT = 16.9              # pressure at the root of the tree [kPa] (change 1; paper 13.3)
C_HDR = 3.0                # compliance of each vessel node [nL/kPa]
PLASMA_VISCOSITY = 1.33    # rat plasma viscosity at 37 °C [cP] (change 2; paper 1.0)
 
# --- Unit conversions ---
KPA_PER_MMHG = 0.1333
NL_PER_S_TO_ML_PER_MIN = 60e-6
 
 
# --- Vessel resistance (Eqs 1-2) ---
def blood_viscosity(D):
    """Apparent blood viscosity [cP] in a vessel of inner diameter D [µm] (Eq 2).
 
    Pries et al. (1994) in vivo formula at hematocrit 0.45 (relative to plasma),
    times PLASMA_VISCOSITY.
    """
    s = (D / (D - 1.1)) ** 2
    relative = (1 + (6 * np.exp(-0.085 * D) + 2.2 - 2.44 * np.exp(-0.06 * D**0.645)) * s) * s
    return relative * PLASMA_VISCOSITY
 
 
def vessel_resistance(D, L):
    """Poiseuille resistance [kPa s/nL] of a vessel of diameter D and length L [µm] (Eq 1)."""
    return 128 * blood_viscosity(D) * L / (np.pi * D**4)
 
 
# --- Steady state with fixed nephrons ---
def steady_state_pressures(tree, p_root=P_ROOT, Pg=6.7, Ra=None):
    """Steady-state pressure at every node, with each nephron as a fixed resistance.
 
    Each nephron draws (P - Pg) / Ra from the node its AA branches from. Flow
    balance at each node (Eqs 3-4 with dP/dt = 0) gives one linear equation per node.
 
    Parameters
    ----------
    tree : VascularTree
        A grown tree.
    p_root : float
        Pressure at the root [kPa].
    Pg : float
        Glomerular pressure of every nephron [kPa].
    Ra : float, optional
        Nephron resistance [kPa s/nL]; default nephron.afferent_resistance(1.0).
 
    Returns
    -------
    P : ndarray
        Pressure at each node (non-AA vessels, in vessel order) [kPa].
    Pa : ndarray
        Arterial pressure at each nephron [kPa].
    """
    if Ra is None:
        Ra = float(nephron.afferent_resistance(1.0))
    n = len(tree.diameters)
 
    # Nodes are the non-AA vessels; node_index maps vessel ID -> equation row
    node_ids = np.flatnonzero(~tree.is_aa)
    node_index = np.full(n, -1)
    node_index[node_ids] = np.arange(len(node_ids))
    m = len(node_ids)
 
    R = vessel_resistance(tree.diameters, tree.lengths)
    A = sp.lil_matrix((m, m))
    b = np.zeros(m)
 
    # Flow g (P_parent - P_i) through each vessel, into node i and out of its parent node k
    for v in node_ids:
        i = node_index[v]
        g = 1 / R[v]
        parent = tree.parent_ids[v]
        A[i, i] -= g
        if parent == -1:
            b[i] -= g * p_root
        else:
            k = node_index[parent]
            A[i, k] += g
            A[k, k] -= g
            A[k, i] += g
 
    # Nephron outflow (P_k - Pg) / Ra
    aa_ids = np.flatnonzero(tree.is_aa)
    for v in aa_ids:
        k = node_index[tree.parent_ids[v]]
        A[k, k] -= 1 / Ra
        b[k] -= Pg / Ra
 
    P = np.asarray(spsolve(A.tocsr(), b))
    Pa = P[node_index[tree.parent_ids[aa_ids]]]
    return P, Pa
 
 
# --- Tree and nephrons as one ODE system ---
class NephronNetwork:
    """The tree and its nephrons as one ODE system (Eqs 3-4 and 8-13).
 
    State vector y = [P (one pressure per node), nephron states (6 x n_nephrons)].
    Nodes are the non-AA vessels, in the same order as steady_state_pressures.
 
    Parameters
    ----------
    tree : VascularTree
        A grown tree.
    p_root : float
        Pressure at the root [kPa].
    seed : int
        Random seed for the TGF delays and starting states.
    T_spread : float
        Relative SD of each nephron's TGF delay (change 3).
    """
 
    def __init__(self, tree, p_root=P_ROOT, seed=0, T_spread=0.1):
        self.p_root = p_root
        self.tree = tree
        self.rng = np.random.default_rng(seed)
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
 
        # Nephrons: one per AA, attached to the node the AA branches from
        aa_ids = np.flatnonzero(tree.is_aa)
        self.n_nephrons = len(aa_ids)
        self.nephron_node = node_index[tree.parent_ids[aa_ids]]
 
        # TGF delay of each nephron (change 3)
        self.T = nephron.T_DELAY * (1 + T_spread * self.rng.standard_normal(self.n_nephrons))
        self.T = np.clip(self.T, 0.5 * nephron.T_DELAY, 1.5 * nephron.T_DELAY)
 
        # Summing matrices (row = node): flow out to daughter vessels and to nephrons
        child = np.flatnonzero(has_parent)
        self.daughter_sum = sp.csr_matrix(
            (np.ones(len(child)), (self.upstream[child], child)),
            shape=(self.n_nodes, self.n_nodes))
        self.nephron_sum = sp.csr_matrix(
            (np.ones(self.n_nephrons), (self.nephron_node, np.arange(self.n_nephrons))),
            shape=(self.n_nodes, self.n_nephrons))
 
    def split(self, y):
        """Split the state vector into node pressures P and nephron states X (6, N)."""
        P = y[:self.n_nodes]
        X = y[self.n_nodes:].reshape(6, self.n_nephrons)
        return P, X
 
    def rhs(self, t, y):
        """Time derivatives of the whole network."""
        P, X = self.split(y)
 
        # Flow through each vessel into its node
        P_upstream = np.where(self.upstream >= 0, P[self.upstream], self.p_root)
        vessel_flow = (P_upstream - P) / self.R
 
        # Blood flow into each nephron, (Pa - Pg) / Ra
        Pa = P[self.nephron_node]
        Pt, r = X[0], X[1]
        Ra = nephron.afferent_resistance(r)
        Ce = nephron.efferent_protein(Pt, Ra, Pa)
        Pg = nephron.glomerular_pressure(Ce, Pt)
        nephron_flow = (Pa - Pg) / Ra
 
        # Eqs 3-4: C_HDR dP/dt = inflow - outflow to daughters - outflow to nephrons
        dP = (vessel_flow - self.daughter_sum @ vessel_flow
              - self.nephron_sum @ nephron_flow) / C_HDR
        dX = nephron.nephron_rhs(t, X, Pa, T=self.T)     # Eqs 8-13
        return np.concatenate([dP, dX.ravel()])
 
    def jacobian_sparsity(self):
        """Sparsity pattern of the Jacobian: which states each derivative depends on."""
        m, k = self.n_nodes, self.n_nephrons
        nephron_var = lambda a: m + a * k + np.arange(k)   # indices of state a, all nephrons
        rows, cols = [], []
 
        # Node pressures depend on themselves, their upstream node and their daughter nodes
        rows.append(np.arange(m)); cols.append(np.arange(m))
        child = np.flatnonzero(self.upstream >= 0)
        rows += [child, self.upstream[child]]
        cols += [self.upstream[child], child]
 
        # Nodes depend on Pt and r of their nephrons
        for a in (0, 1):
            rows.append(self.nephron_node); cols.append(nephron_var(a))
 
        # Each nephron depends on its own 6 states and its node pressure
        for a in range(6):
            for b in range(6):
                rows.append(nephron_var(a)); cols.append(nephron_var(b))
            rows.append(nephron_var(a)); cols.append(self.nephron_node)
 
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        size = m + 6 * k
        return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(size, size))
 
    def prepare_jacobian(self):
        """Group columns of the sparsity pattern that can be perturbed together."""
        pattern = self.jacobian_sparsity().tocsc()
        self._groups = group_columns(pattern)
        coo = pattern.tocoo()
        self._j_rows, self._j_cols = coo.row, coo.col
 
    def jacobian(self, t, y):
        """Jacobian of rhs by grouped finite differences (one rhs call per column group)."""
        n = len(y)
        f0 = self.rhs(t, y)
        h = np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(y))
        n_groups = self._groups.max() + 1
        DF = np.empty((n, n_groups))
        for g in range(n_groups):
            y_step = y + np.where(self._groups == g, h, 0.0)
            DF[:, g] = self.rhs(t, y_step) - f0
        step = (y + h) - y                                  # the step actually taken
        vals = DF[self._j_rows, self._groups[self._j_cols]] / step[self._j_cols]
        return sp.csc_matrix((vals, (self._j_rows, self._j_cols)), shape=(n, n))
 
    def initial_state(self):
        """Starting state: node pressures at steady state; each nephron at a random
        point of one single-nephron cycle at Pa = 12.4 kPa, so nephrons start out of phase."""
        P0, _ = steady_state_pressures(self.tree, p_root=self.p_root)
        cycle = solve_ivp(nephron.nephron_rhs, (0, 600), nephron.INITIAL_STATE, args=(12.4,),
                          max_step=0.5, rtol=1e-7, atol=1e-9,
                          t_eval=np.arange(564, 600, 0.5)).y      # last ~36 s = one cycle
        X0 = cycle[:, self.rng.integers(0, cycle.shape[1], self.n_nephrons)]
        return np.concatenate([P0, X0.ravel()])
 
    def simulate(self, t_end=600.0, t_eval=None, y0=None, t_start=0.0, rtol=1e-6, atol=1e-8):
        """Integrate from t_start to t_end [s] with BDF.
 
        Parameters
        ----------
        t_eval : array_like, optional
            Times at which to store the solution.
        y0 : ndarray, optional
            Starting state; default initial_state().
        """
        if y0 is None:
            y0 = self.initial_state()
        self.prepare_jacobian()
        return solve_ivp(self.rhs, (t_start, t_end), y0, method="BDF",
                         jac=self.jacobian, t_eval=t_eval, rtol=rtol, atol=atol)
 
 
def nephron_outputs(net, y):
    """Per-nephron Pt, r, Pa, filtration and efferent flow from one network state."""
    P, X = net.split(y)
    Pa = P[net.nephron_node]
    Pt, r = X[0], X[1]
    Ra = nephron.afferent_resistance(r)
    Ce = nephron.efferent_protein(Pt, Ra, Pa)
    Pg = nephron.glomerular_pressure(Ce, Pt)
    return Pt, r, Pa, nephron.filtration(Ce, Pa, Pg, Ra), nephron.efferent_flow(Pg)
 
 
# --- Long runs, saved in chunks ---
def run_settings(model, seed, d_initial, p_root, T_spread, t_settle, t_record, chunk, dt_save):
    """All settings that determine a run's output, as saved in run_settings.json."""
    return {"MYO_STRENGTH": nephron.MYO_STRENGTH, "MYO_SENSE": nephron.MYO_SENSE,
            "MYO_COMBINE": nephron.MYO_COMBINE, "BETA": nephron.BETA,
            "LENGTH_RULE": trees.LENGTH_RULE,
            "model": model, "seed": seed, "d_initial": d_initial, "p_root": p_root,
            "T_spread": T_spread, "t_settle": t_settle, "t_record": t_record,
            "chunk": chunk, "dt_save": dt_save}
 
 
def check_settings(out_dir, settings):
    """Refuse to reuse a folder made with different settings; record them in a new folder.
 
    Older folders hold nephron_settings.json with fewer keys; only keys present
    in both the saved and the current settings are compared.
    """
    saved_files = [os.path.join(out_dir, f) for f in ("run_settings.json", "nephron_settings.json")]
    saved_files = [f for f in saved_files if os.path.exists(f)]
    for path in saved_files:
        with open(path) as f:
            saved = json.load(f)
        different = {k: (saved[k], settings[k]) for k in saved.keys() & settings.keys()
                     if saved[k] != settings[k]}
        if different:
            raise RuntimeError(f"{out_dir} was made with different settings "
                               f"(saved, current): {different}")
    if not saved_files:
        with open(os.path.join(out_dir, "run_settings.json"), "w") as f:
            json.dump(settings, f, indent=2)
 
 
def run_full_kidney(model="KSABT", seed=0, d_initial=530, p_root=P_ROOT, T_spread=0.1,
                    t_settle=500.0, t_record=1800.0, chunk=300.0, dt_save=1.0, out_dir=None):
    """Simulate the full tree with its nephrons, saving progress in chunks.
 
    The run settles for t_settle seconds (only the end state kept), then records
    for t_record seconds, saving every dt_save seconds (float32): per nephron
    Pt, r, Pa and F_filt; whole kidney total_F_eff and total_F_filt. Each chunk
    of length `chunk` is written to out_dir/chunk_<t>.npz and the state to
    out_dir/checkpoint.npz. Rerunning the same call resumes from the checkpoint.
 
    Nephron settings (nephron.MYO_*) and the tree length
    rule (trees.LENGTH_RULE) are read from those modules; set them before calling.
 
    Parameters
    ----------
    model : str
        Tree model, "ABT" or "KSABT".
    seed : int
        Random seed for the tree, TGF delays and starting states.
    d_initial : float
        Root diameter [µm]; 530 = whole kidney.
    p_root : float
        Pressure at the root [kPa].
    T_spread : float
        Relative SD of the TGF delays.
    t_settle, t_record, chunk, dt_save : float
        Times [s], see above.
    out_dir : str, optional
        Output folder; default results/<name built from the settings>.
 
    Returns
    -------
    out_dir : str
        The output folder (read it with load_run).
    """
    # Folder name from the settings ("uncoupled" kept so older folders still match)
    tree_label = "" if trees.LENGTH_RULE == "element" else f"-len{trees.LENGTH_RULE}"
    nephron_label = ""
    if nephron.MYO_STRENGTH != 0:
        nephron_label = f"_myo{nephron.MYO_STRENGTH:g}{nephron.MYO_SENSE}"
    name = (f"{model}{tree_label}_seed{seed}_D{d_initial:g}_P{p_root:g}_uncoupled"
            f"_Tspread{T_spread:g}{nephron_label}")
    out_dir = out_dir or os.path.join("results", name)
    os.makedirs(out_dir, exist_ok=True)
    check_settings(out_dir, run_settings(model, seed, d_initial, p_root, T_spread,
                                         t_settle, t_record, chunk, dt_save))
 
    tree = VascularTree(seed=seed, model=model, d_initial=d_initial)
    tree.grow_tree()
    net = NephronNetwork(tree, p_root=p_root, seed=seed, T_spread=T_spread)
 
    # Start fresh, or resume from the last completed chunk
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
 
        # Save times for this chunk: only the end state while settling;
        # no duplicate of the previous chunk's last time
        if t_next <= t_settle:
            t_eval = [t_next]
        else:
            t_eval = np.arange(max(t, t_settle), t_next + 1e-9, dt_save)
            if t > t_settle and t_eval[0] <= t + 1e-9:
                t_eval = t_eval[1:]
 
        start = time.time()
        sol = net.simulate(t_next, t_eval=t_eval, y0=y, t_start=t)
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
 
 
# --- Reading saved runs ---
def load_run(out_dir):
    """Load all chunks of a saved run.
 
    Returns
    -------
    run : dict of ndarray
        t (n_times,); Pt, r, Pa, F_filt (n_times, n_nephrons); total_F_eff, total_F_filt (n_times,).
    """
    files = sorted(glob.glob(os.path.join(out_dir, "chunk_*.npz")))
    chunks = [np.load(f) for f in files]
    return {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0].files}
 
 
def oscillation_stats(run, threshold=0.05):
    """Per-nephron oscillation summary of a saved run.
 
    Parameters
    ----------
    run : dict
        Output of load_run.
    threshold : float
        Smallest Pt range [kPa] counted as oscillating.
 
    Returns
    -------
    amplitude : ndarray
        Range of Pt over the recording [kPa].
    oscillating : ndarray of bool
        amplitude > threshold.
    peak_freq : ndarray
        Dominant frequency of Pt between 0.005 and 0.3 Hz [Hz].
    """
    t, Pt = run["t"], run["Pt"]
    amplitude = Pt.max(axis=0) - Pt.min(axis=0)
    oscillating = amplitude > threshold
 
    spectrum = np.abs(np.fft.rfft(Pt - Pt.mean(axis=0), axis=0)) ** 2
    freqs = np.fft.rfftfreq(len(t), t[1] - t[0])
    band = (freqs > 0.005) & (freqs < 0.3)
    peak_freq = freqs[band][np.argmax(spectrum[band], axis=0)]
    return amplitude, oscillating, peak_freq
 
 
if __name__ == "__main__":
    # Quick check: steady-state pressures in a small tree
    trees.LENGTH_RULE = "piece"
    tree = VascularTree(seed=0, model="KSABT", d_initial=40)
    tree.grow_tree()
    P, Pa = steady_state_pressures(tree, p_root=P_ROOT)
    print(f"{len(Pa)} nephrons; Pa {Pa.min():.2f}-{Pa.max():.2f} kPa (root {P_ROOT} kPa)")
 