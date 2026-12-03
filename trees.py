"""Generate a renal arterial graph based on Postnov et al. (2016)."""

from __future__ import annotations

# Standard libraries

# Third-party imports
import numpy as np
import math
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import scipy.sparse as sp

# Local imports


# --- Parameters ---
D_INITIAL = 530        # vessel diameter of the first vessel
D_STOP = 22             # vessel diameter where bifurcations stop
D_MIN = 20              # Length fit range lower bound (um diameter), Postnov et al. 2016
D_MAX = 110             # Paper states [20;100] µm, but Fig 2 (right) is only reproduced when
                            #  order 6 (~108 µm) is included, so 110 is used to match the figure.

RENAL_RADII = np.array([10.08, 13.90, 20.06, 29.87, 39.29, 44.23, 53.87, 86.15, 139.83, 191.42, 216.10])    # Table 2, Nordsletten et al. 2006
RENAL_RADII_STD = np.array([0.14, 3.80, 6.90, 0.35, 1.08, 9.81, 12.51, 24.06, 20.11, 17.79, 4.74])          # Table 2, Nordsletten et al. 2006
RENAL_LENGTH = np.array([312, 423, 404, 656, 1001, 511, 1031, 2516,  8975, 1440,  185])                     # Table 5, Nordsletten et al. 2006
RENAL_LENGTH_STD = np.array([285, 283, 390, 286, 216, 0, 674, 2053, 1331, 647, 0])                          # Table 5, Nordsletten et al. 2006

# Parent diameter range covered by the data; the cubic fit only applies within the range
MIN_PARENT_DIAMETER = 2 * RENAL_RADII[1:].min()   # 27.8 um
MAX_PARENT_DIAMETER = 2 * RENAL_RADII.max()       # 432.2 um

# --- KSABT parameters ---
# Mean distance between neighbouring AAs (E_aad, exponential). Read from the
# exponential fit in Postnov et al. 2016 Fig 3: rate is ~ 0.0103 /um -> mean ≈ 97 µm.
AA_SPACING_MEAN = 97.0

# Side-AA diameter (G_aad, Gaussian). Not given in Postnov et al. 2016.
# Main value: normotensive 20-week WKY rats, vascular casts (same technique as
# Nordsletten et al. 2006): 17.1 ± 0.6 µm. See doi:10.1007/BF00718651.
# Sensitivity range (see aa_diameter_sensitivity):
#   14.3 µm  - hypertensive SHR rats, same study; also the value used in the
#              mwiens91/kidney-arterial-tree JS implementation
#   20.2 µm  - smallest vessels (order 0) in Nordsletten et al. 2006
AA_DIAMETER_MEAN = 17.1   # µm
AA_DIAMETER_STD = 0.6     # µm
MODEL = "KSABT"   # "ABT" or "KSABT"

class Vessel():
    """Represents the blood vessel segments of the tree."""
    def __init__(self):
        self.diameter: float = 0.0
        self.length: float = 0.0
        self.parent = None
        self.first_daughter:Vessel|None = None
        self.second_daughter:Vessel|None = None
        self.is_aa = False
        self.ID: int|None = None
        self.is_side_aa = False        # KSABT: AA branching off the side of a vessel
        self.is_continuation = False   # KSABT: next segment of the same vessel

class VascularTree():
    """Represents the vascular tree class."""
    def __init__(self, seed=None, model=MODEL, d_initial=D_INITIAL,
                 aa_diameter_mean=AA_DIAMETER_MEAN, aa_diameter_std=AA_DIAMETER_STD):
        self.d_initial = d_initial
        self.model = model        
        self.root = None
        self.diameter_coeffs = diameter_coeffs()
        self.length_coeffs = length_coeffs()
        self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        self.vessels = []   # collects the vessels, in order of ID
        self.aa_diameter_mean = aa_diameter_mean
        self.aa_diameter_std = aa_diameter_std

    def grow_tree(self):
        self.root = self.grow(None, self.d_initial)
        self.to_arrays()
        self.create_connectivity_matrix()

    def to_arrays(self):
        """Store the tree as flat arrays, one entry per vessel, indexed by vessel ID.

        diameters[i]   diameter of vessel i (µm)
        lengths[i]     length of vessel i (µm)
        parent_ids[i]  ID of vessel i's parent (-1 for the root)
        is_aa[i]       True if vessel i is an afferent arteriole
        """
        n = len(self.vessels)
        self.diameters = np.zeros(n)
        self.lengths = np.zeros(n)
        self.parent_ids = np.zeros(n, dtype=int)
        self.is_aa = np.zeros(n, dtype=bool)

        for vessel in self.vessels:
            i = vessel.ID
            self.diameters[i] = vessel.diameter
            self.lengths[i] = vessel.length
            self.is_aa[i] = vessel.is_aa

            if vessel.parent is None:
                self.parent_ids[i] = -1          # the root has no parent
            else:
                self.parent_ids[i] = vessel.parent.ID

    def create_connectivity_matrix(self):
        """Build a sparse N x N matrix recording which vessels are connected.

        connectivity[i, j] = 1 if vessel j is a daughter of vessel i, else 0.
        So row i lists vessel i's daughters, and column j holds vessel j's parent.
        Sparse storage keeps only the 1s.
        """
        if self.root is None:
            raise ValueError("Run grow_tree() before you create the connectivity matrix")

        n = len(self.vessels)

        # Every vessel except the root has exactly one parent, so each gives one connection
        rows = []   # parent IDs
        cols = []   # child IDs
        for child_id in range(n):
            parent_id = self.parent_ids[child_id]
            if parent_id == -1:
                continue                  # the root has no parent
            rows.append(parent_id)
            cols.append(child_id)

        # A 1 at each (parent, child) position; every other entry is 0
        values = np.ones(len(rows))
        self.connectivity = sp.csr_matrix((values, (rows, cols)), shape=(n, n))

    def check_tree(self):
        """Sanity checks on the finished tree. Raises AssertionError if one fails,
        otherwise prints a short summary."""
        n = len(self.vessels)

        # Count each vessel's daughters: the number of 1s in its row of the matrix
        n_daughters = np.asarray(self.connectivity.sum(axis=1)).ravel()

        # 1. Exactly one vessel (the renal artery) has no parent
        n_roots = np.sum(self.parent_ids == -1)
        assert n_roots == 1, f"expected 1 root, found {n_roots}"

        # 2. Afferent arterioles are the ends of the tree: no daughters
        assert np.all(n_daughters[self.is_aa] == 0), "an arteriole has daughters"

        # 3. Every other vessel splits into exactly two
        assert np.all(n_daughters[~self.is_aa] == 2), "a vessel does not have exactly 2 daughters"

        # 4. Vessels are numbered as they are created, so a parent's ID is
        #    always lower than its daughters' IDs
        vessel_ids = np.arange(n)
        assert np.all(self.parent_ids < vessel_ids), "a parent was created after its daughter"

        # 5. Murray's law: d³ is split at every branch point, so the arterioles'
        #    d³ must add up to the root's d³
        arteriole_d3 = np.sum(self.diameters[self.is_aa] ** 3)
        root_d3 = self.diameters[0] ** 3
        assert np.isclose(arteriole_d3, root_d3), "arteriole d³ does not sum to root d³"

        print(f"Tree OK: {n} vessels, {np.sum(self.is_aa)} arterioles, "
              f"{self.connectivity.nnz} connections")

    def calc_aa_spacing(self):
        """Distance to the next afferent arteriole along a vessel (E_aad)."""
        return self.rng.exponential(AA_SPACING_MEAN)

    def calc_aa_diameter(self):
        """Diameter of an afferent arteriole branching off a vessel (G_aad)."""
        diameter = self.rng.normal(self.aa_diameter_mean, self.aa_diameter_std)
        while diameter <= 0:
            diameter = self.rng.normal(self.aa_diameter_mean, self.aa_diameter_std)
        return diameter

    def calc_length(self, diameter):
        mean_coeffs, std_coeffs = self.length_coeffs
        mean = np.polyval(mean_coeffs, diameter)

        # To be safe, ensure that std is always non-negative
        # Should not occur since we should never return a negative std
        std = max(np.polyval(std_coeffs, diameter), 0.0)

        length = self.rng.normal(mean, std)

        # Keep resampling until we have a positive length
        while length <= 0:
            length = self.rng.normal(mean, std)

        return length

    def calc_daughter_diameter(self, parent_diameter):
        mean_coeffs, std_coeffs = self.diameter_coeffs

        mean = daughter_mean(parent_diameter, mean_coeffs)
        
        # To be safe, ensure that std is always non-negative
        # Should not occur since we should never return a negative std
        std = max(np.polyval(std_coeffs, parent_diameter), 0.0)

        daughter_diameter = self.rng.normal(mean, std)

        # Resample until 0 < daughter < parent (required for Murray's law)
        # if daughter is 0 or less, we need to resample
        # if daughter is as big or bigger than parent, then resample too
        while not (0 < daughter_diameter < parent_diameter):
            daughter_diameter = self.rng.normal(mean, std)

        return daughter_diameter

    def count_arterioles(self):
        count = 0
        for vessel in self.vessels:
            if vessel.is_aa:
                count+= 1
        return count

    def grow(self, parent, diameter, length=None, is_aa=False, distance_to_next_aa=None):
        # 1. Initialize vessel with diameter, linked to parent.
        #    Length is sampled from G_vlvd unless given (a continuing segment
        #    keeps the remaining length of its vessel).
        new_vessel = Vessel()
        new_vessel.diameter = diameter
        new_vessel.parent = parent
        new_vessel.length = self.calc_length(diameter) if length is None else length
        new_vessel.ID = len(self.vessels)
        self.vessels.append(new_vessel)

        # 2. Base Case: afferent arteriole (a side branch, or too small to branch)
        if is_aa or diameter <= D_STOP:
            new_vessel.is_aa = True
            return new_vessel

        # Segment only in KSABT mode, and never the root (rule 8)
        if self.model == "KSABT" and parent is not None:
            # Distance to the next side AA: carried over from the previous
            # vessel if there is one (shift S), otherwise drawn from E_aad
            if distance_to_next_aa is None:
                position = self.calc_aa_spacing()
            else:
                position = distance_to_next_aa   

            # Check of the position is within the bounds of the new vessel length
            if position < new_vessel.length:
                # This vessel becomes a segment ending at the side AA...
                remaining_length = new_vessel.length - position
                new_vessel.length = position

                # where a side AA branches off
                aa_diameter = self.calc_aa_diameter()
                new_vessel.first_daughter = self.grow(new_vessel, aa_diameter, is_aa=True)
                new_vessel.first_daughter.is_side_aa = True

                # and the vessel continues, narrowed by Murray's law
                next_diameter = math.cbrt(diameter**3 - aa_diameter**3)
                new_vessel.second_daughter = self.grow(new_vessel, next_diameter, length=remaining_length)
                new_vessel.second_daughter.is_continuation = True
                return new_vessel

            # The next AA lies beyond this vessel: carry the leftover distance
            # into the daughters (paper: "update the shift value")
            leftover = position - new_vessel.length
        else:
            leftover = None

        # 3. Calculate First Daughter, sample from Gddp
        Ddv1 = self.calc_daughter_diameter(new_vessel.diameter)

        # 4. Calculate Second Daughter, use Murray's law
        Ddv2 = self.second_daughter(new_vessel.diameter, Ddv1)

        # 5. Recursive Case 1: First Daughter
        new_vessel.first_daughter = self.grow(new_vessel, Ddv1, distance_to_next_aa=leftover)

        # 6. Recursive Case 2: Second Daughter
        new_vessel.second_daughter = self.grow(new_vessel, Ddv2, distance_to_next_aa=leftover)

        return new_vessel

    
    def second_daughter(self, parent_diameter, first_daughter_diameter):
        """Calculate the diameter of the second daughter based on Murray's law"""
        return math.cbrt(parent_diameter**3 - first_daughter_diameter**3)

def daughter_mean(parent_diameter, mean_coeffs):
        """Mean first-daughter diameter: cubic inside the data range,
        constant daughter/parent ratio (taken at the nearest edge) outside it."""
        
        if parent_diameter < MIN_PARENT_DIAMETER:
            edge = MIN_PARENT_DIAMETER
        elif parent_diameter > MAX_PARENT_DIAMETER:
            edge = MAX_PARENT_DIAMETER
        else:
            return np.polyval(mean_coeffs, parent_diameter)

        edge_ratio = np.polyval(mean_coeffs, edge) / edge
        return edge_ratio * parent_diameter

def diameter_coeffs():
    diameters = 2 * np.array(RENAL_RADII)
    parents = diameters[1:]
    daughters = diameters[:-1]
    stds = 2 * RENAL_RADII_STD
    daughters_std = stds[:-1]

   # Cubic fit for the mean, weighted by 1/sqrt(SD) so precise points count more
    weights = 1 / np.sqrt(daughters_std)
    mean_coeffs = np.polyfit(parents, daughters, 3, w=weights)

    # Perform linear regression 
    std_coeffs = np.polyfit(parents, daughters_std, 1)

    return mean_coeffs, std_coeffs

def length_coeffs():
    diameters = 2 * RENAL_RADII
    lengths = RENAL_LENGTH
    std_lengths = RENAL_LENGTH_STD
    
    # Keep only vessel with diameters in range of 20:100 as per Postnov et al., 2016
    range_mask = (diameters >= D_MIN) & (diameters <= D_MAX)
    std_mask = range_mask & (std_lengths > 0 )

    d = diameters[std_mask]      # vessel diameters (µm)
    s = std_lengths[std_mask]    # their length SDs (µm)

    # Fit SD = k * diameter (a line through zero, no intercept)
    k = np.sum(d * s) / np.sum(d * d)

    # Perform linear regression (degree=1)
    mean_coeffs = np.polyfit(diameters[range_mask], lengths[range_mask], 1)
    std_coeffs = np.array([k, 0.0])
    return mean_coeffs, std_coeffs

def plot_figure_2(filename="fig2.png"):
    """Our version of Fig 2: fitted distributions (blue) vs Nordsletten et al. 2006 data (red).
    Left: daughter vs parent diameter (G_ddp). Right: vessel length vs diameter (G_vlvd).
    Blue bars show ±1 SD of each fitted Gaussian; dotted lines mark the data range,
    outside which the daughter mean uses the edge ratio."""
    diam_mean, diam_std = diameter_coeffs()
    len_mean, len_std = length_coeffs()

    diameters = 2 * RENAL_RADII
    diameters_std = 2 * RENAL_RADII_STD          # diameter SD = 2 × radius SD

    x_line = np.linspace(20, 530, 400)           # smooth fitted curves, up to the renal artery
    x_bars = np.linspace(20, 530, 16)            # where to draw the SD bars

    # Daughter mean exactly as the tree samples it (cubic + edge ratios)
    daughter_line = [daughter_mean(p, diam_mean) for p in x_line]
    daughter_bars = [daughter_mean(p, diam_mean) for p in x_bars]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # --- Left: daughter vs parent diameter ---
    ax1.plot(x_line, daughter_line, color="tab:blue", label="Approximation")
    ax1.errorbar(x_bars, daughter_bars,
                 yerr=np.clip(np.polyval(diam_std, x_bars), 0, None),
                 fmt="none", ecolor="tab:blue", capsize=2, lw=0.8)
    ax1.errorbar(diameters[1:], diameters[:-1], yerr=diameters_std[:-1],
                 fmt="o", color="red", capsize=3, markersize=4, label="Nordsletten et al., 2006")
    for edge in (MIN_PARENT_DIAMETER, MAX_PARENT_DIAMETER):
        ax1.axvline(edge, color="gray", ls=":", lw=1)
    ax1.set_xlabel("Parent vessel diameter (µm)")
    ax1.set_ylabel("Daughter vessel diameter (µm)")
    ax1.set_xlim(0, 550)
    ax1.set_ylim(0, 600)
    ax1.legend(fontsize=8, loc="upper left")

    # --- Right: vessel length vs diameter ---
    ax2.plot(x_line, np.polyval(len_mean, x_line), color="tab:blue", label="Approximation")
    ax2.errorbar(x_bars, np.polyval(len_mean, x_bars),
                 yerr=np.clip(np.polyval(len_std, x_bars), 0, None),
                 fmt="none", ecolor="tab:blue", capsize=2, lw=0.8)
    ax2.errorbar(diameters, RENAL_LENGTH, yerr=RENAL_LENGTH_STD,
                 fmt="o", color="red", capsize=3, markersize=4, label="Nordsletten et al., 2006")
    ax2.set_xlabel("Vessel diameter (µm)")
    ax2.set_ylabel("Vessel length (µm)")
    ax2.set_xlim(0, 550)
    ax2.set_ylim(0, 12000)
    ax2.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.show()

def vessel_statistics(tree, include_aa=True):
    """Collect per-vessel data for the Fig 8 / Fig 9 panels.

    In KSABT one anatomical vessel is stored as a chain of segments (each ending
    in a side AA); here each chain is merged back into one vessel, with the
    chain's starting diameter and the sum of its segment lengths. In ABT every
    vessel is a chain of one, so nothing changes.

    include_aa: keep afferent arterioles in the results (Fig 8 does;
                Fig 9 excludes them).
    Returns vessel diameters, vessel lengths, parent and daughter diameters at
    true bifurcations, and the AA-to-AA distances along vessels.
    """
    vessel_diam, vessel_len = [], []
    parent_d, daughter_d = [], []
    aa_spacing = []

    for v in tree.vessels:
        if v.is_continuation or (v.is_aa and not include_aa):
            continue                       # only start at a real vessel start

        # Walk the chain of segments that make up this vessel
        total_length = 0.0
        segment = v
        while True:
            total_length += segment.length
            if segment.first_daughter is not None and segment.first_daughter.is_side_aa:
                if segment.is_continuation:
                    aa_spacing.append(segment.length)   # AA-to-AA distance on one vessel
                segment = segment.second_daughter       # move along the vessel
                if segment.is_aa:                       # shrank below D_stop: vessel ends
                    break
            else:
                break
        vessel_diam.append(v.diameter)
        vessel_len.append(total_length)

        # The last segment bifurcates (if it branches at all)
        if segment.first_daughter is not None and not segment.first_daughter.is_side_aa:
            for child in (segment.first_daughter, segment.second_daughter):
                if include_aa or not child.is_aa:
                    parent_d.append(segment.diameter)
                    daughter_d.append(child.diameter)

    return vessel_diam, vessel_len, parent_d, daughter_d, aa_spacing


def plot_figure_8(tree, filename="fig8_bottom.png"):
    """Fig 8 bottom panels (ABT) or Fig 9 middle panels (KSABT), depending on
    the tree's model: simulated vessels (blue) vs Nordsletten et al. 2006 data (red).
    As in the paper, afferent arterioles are included for ABT (Fig 8) and
    excluded for KSABT (Fig 9)."""
    diam, length, parent_d, daughter_d, _ = vessel_statistics(tree, include_aa=(tree.model == "ABT"))

    data_d = 2 * RENAL_RADII
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle(f"{tree.model}, D_initial = {D_INITIAL} µm, D_stop = {D_STOP} µm")

    # Left: vessel length vs diameter
    ax1.plot(diam, length, ".", color="blue", markersize=2, label="Simulation")
    ax1.errorbar(data_d, RENAL_LENGTH, yerr=RENAL_LENGTH_STD, fmt="o", color="red",
                 capsize=3, markersize=4, label="Nordsletten et al., 2006")
    ax1.set_xlabel("Vessel diameter (µm)")
    ax1.set_ylabel("Vessel length (µm)")
    ax1.set_xlim(0, 600)
    ax1.set_ylim(0, 12000)
    ax1.legend(fontsize=8, loc="upper left")

    # Right: daughter vs parent diameter
    ax2.plot(parent_d, daughter_d, ".", color="blue", markersize=2, label="Simulation")
    ax2.errorbar(data_d[1:], data_d[:-1], yerr=2 * RENAL_RADII_STD[:-1],
                 fmt="o", color="red", capsize=3, markersize=4, label="Nordsletten et al., 2006")
    ax2.set_xlabel("Parent vessel diameter (µm)")
    ax2.set_ylabel("Daughter vessel diameter (µm)")
    ax2.set_xlim(0, 600)
    ax2.set_ylim(0, 600)
    ax2.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.show()

def plot_tree_3d(tree, filename="tree_3d.png", seed=0, elev=5, azim=-60,
                 angle_scale=0.8, upward_pull=0.12):
    """3D view of the vascular tree, like Fig 8 (top) in Postnov et al. 2016.

    The paper does not say how vessels are placed in space. Here each
    bifurcation uses Murray's optimal branching angles (the larger daughter
    bends less), scaled by angle_scale, with a slight upward_pull so the tree
    grows upright. The bifurcation plane is rotated randomly around the
    parent vessel. Vessels are red (width ~ diameter); afferent arterioles
    are green, with a dot at the end for the glomerulus.
    """
    rng = np.random.default_rng(seed)
    n = len(tree.vessels)
    start = np.zeros((n, 3))
    end = np.zeros((n, 3))
    up = np.array([0.0, 0.0, 1.0])

    # --- Place each vessel in 3D, starting from the root pointing up ---
    stack = [(tree.root, np.zeros(3), up.copy())]
    while stack:
        v, p0, direction = stack.pop()
        p1 = p0 + direction * v.length
        start[v.ID], end[v.ID] = p0, p1

        if v.first_daughter is None:
            continue

        d0 = v.diameter
        d1 = v.first_daughter.diameter
        d2 = v.second_daughter.diameter

        # Murray's optimal angle of each daughter away from the parent direction
        a1 = np.arccos(np.clip((d0**4 + d1**4 - d2**4) / (2 * d0**2 * d1**2), -1, 1))
        a2 = np.arccos(np.clip((d0**4 + d2**4 - d1**4) / (2 * d0**2 * d2**2), -1, 1))
        a1, a2 = angle_scale * a1, angle_scale * a2

        # Random sideways direction, perpendicular to the parent
        helper = np.array([1.0, 0, 0]) if abs(direction[0]) < 0.9 else np.array([0, 1.0, 0])
        u = np.cross(direction, helper)
        u /= np.linalg.norm(u)
        w = np.cross(direction, u)
        phi = rng.uniform(0, 2 * np.pi)
        side = np.cos(phi) * u + np.sin(phi) * w

        # Daughters leave on opposite sides of the parent, in the same plane
        dir1 = np.cos(a1) * direction + np.sin(a1) * side
        dir2 = np.cos(a2) * direction - np.sin(a2) * side

        # Lean daughters slightly back toward "up" so the tree grows upright
        dir1 = dir1 / np.linalg.norm(dir1) + upward_pull * up
        dir2 = dir2 / np.linalg.norm(dir2) + upward_pull * up
        stack.append((v.first_daughter, p1, dir1 / np.linalg.norm(dir1)))
        stack.append((v.second_daughter, p1, dir2 / np.linalg.norm(dir2)))

    # --- Draw ---
    diam = np.array([v.diameter for v in tree.vessels])
    is_aa = np.array([v.is_aa for v in tree.vessels])
    segments = np.stack([start, end], axis=1)                 # (N, 2, 3)
    widths = 0.4 + 8.0 * (diam / diam.max())**1.5             # strong taper: trunk stands out

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(projection="3d")
    ax.add_collection3d(Line3DCollection(segments[~is_aa], colors="#b00000",
                                         linewidths=widths[~is_aa]))
    ax.add_collection3d(Line3DCollection(segments[is_aa], colors="darkgreen",
                                         linewidths=0.4))
    ax.scatter(*end[is_aa].T, color="darkgreen", s=0.5, linewidths=0, depthshade=False) # type: ignore

    # Equal scaling on all axes, tree filling the panel
    pts = np.vstack([start, end])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo, zoom=1.2) # type: ignore
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()

    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(filename, dpi=200)
    plt.show()

def arteriole_statistics(model=MODEL, n_seeds=10):
    """Grow one tree per seed and report afferent arteriole statistics in the
    format of Postnov et al. 2016 Table 1, with their row for the same model.

    Number AA and its Std. Dev.: mean and SD of the arteriole count across seeds.
    Diameter AA and its Std. Dev.: mean and spread of arteriole diameters within
    a tree (as in Table 1), averaged across seeds.
    """
    counts, diameter_means, diameter_stds = [], [], []

    for seed in range(n_seeds):
        tree = VascularTree(seed=seed, model=model)
        tree.grow_tree()

        arteriole_diameters = [v.diameter for v in tree.vessels if v.is_aa]
        counts.append(len(arteriole_diameters))
        diameter_means.append(np.mean(arteriole_diameters))
        diameter_stds.append(np.std(arteriole_diameters))

    # Postnov et al. 2016 Table 1: (number AA, diameter AA, SD of diameter)
    postnov = {"ABT": (20188, 19.37, 1.36), "KSABT": (32127, 19.25, 1.81)}[model]

    print(f"{'Structure':<20}{'Diameter RA, µm':>16}{'Number AA':>12}"
          f"{'Std. Dev.':>11}{'Diameter AA, µm':>17}{'Std. Dev., µm':>15}")
    print(f"{f'{model} (ours, n={n_seeds})':<20}{D_INITIAL:>16}{np.mean(counts):>12.0f}"
          f"{np.std(counts):>11.0f}{np.mean(diameter_means):>17.2f}{np.mean(diameter_stds):>15.2f}")
    print(f"{f'{model} (Postnov)':<20}{530:>16}{postnov[0]:>12}{'-':>11}"
          f"{postnov[1]:>17.2f}{postnov[2]:>15.2f}")

    return counts, diameter_means, diameter_stds
def aa_diameter_sensitivity(n_seeds=3):
    """KSABT arteriole count for different side-AA diameters (G_aad).
    Shows how strongly the count depends on this unpublished parameter."""
    settings = [
        ("Hypertensive (SHR) / JS", 14.3, 0.5),
        ("Normotensive (WKY), main", 17.1, 0.6),
        ("Nordsletten order 0",     20.2, 0.28),
    ]

    print(f"KSABT, D_initial = {D_INITIAL} µm, D_stop = {D_STOP} µm, {n_seeds} seeds")
    print(f"{'Source':<27}{'G_aad, µm':>12}{'Number AA':>12}{'Std. Dev.':>11}{'Diameter AA, µm':>18}")

    for label, mean, std in settings:
        counts, diameters = [], []
        for seed in range(n_seeds):
            tree = VascularTree(seed=seed, model="KSABT", aa_diameter_mean=mean, aa_diameter_std=std)
            tree.grow_tree()
            arteriole_diameters = [v.diameter for v in tree.vessels if v.is_aa]
            counts.append(len(arteriole_diameters))
            diameters.append(np.mean(arteriole_diameters))

        print(f"{label:<27}{mean:>7.1f} ± {std:<3.1f}{np.mean(counts):>10.0f}"
              f"{np.std(counts):>11.0f}{np.mean(diameters):>18.1f}")

def plot_figure_9(tree, filename="fig9.png"):
    """Our version of Fig 9 (KSABT), panels as in Postnov et al. 2016.
    Vessels are whole segment chains (see vessel_statistics); afferent
    arterioles are excluded from the top panels, as in the paper.
    Top left:  vessel length vs vessel diameter
    Top right: daughter vs parent diameter at true bifurcations
    Bottom:    distance between neighbouring side AAs along a vessel
    """
    if tree.model != "KSABT":
        raise ValueError("plot_figure_9 is for KSABT trees; use plot_figure_8 for ABT")
    
    vessel_diam, vessel_len, parent_d, daughter_d, aa_spacing = vessel_statistics(tree, include_aa=False)

    data_d = 2 * RENAL_RADII
    fig = plt.figure(figsize=(10, 8))
    gs = fig.add_gridspec(2, 2)

    # --- Top left: vessel length vs diameter ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(vessel_diam, vessel_len, ".", color="tab:blue", markersize=2, label="Simulation")
    ax1.errorbar(data_d, RENAL_LENGTH, yerr=RENAL_LENGTH_STD, fmt="o", color="red",
                 capsize=3, markersize=4, label="Nordsletten et al., 2006")
    ax1.set_xlabel("Vessel diameter (µm)")
    ax1.set_ylabel("Vessel length (µm)")
    ax1.set_xlim(0, 600)
    ax1.set_ylim(0, 12000)
    ax1.legend(fontsize=8, loc="upper left")

    # --- Top right: daughter vs parent diameter ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(parent_d, daughter_d, ".", color="tab:blue", markersize=2, label="Simulation")
    ax2.errorbar(data_d[1:], data_d[:-1], yerr=2 * RENAL_RADII_STD[:-1], fmt="o", color="red",
                 capsize=3, markersize=4, label="Nordsletten et al., 2006")
    ax2.set_xlabel("Parent vessel diameter (µm)")
    ax2.set_ylabel("Daughter vessel diameter (µm)")
    ax2.set_xlim(0, 600)
    ax2.set_ylim(0, 600)
    ax2.legend(fontsize=8, loc="upper left")

    # --- Bottom: distance between neighbouring AAs ---
    ax3 = fig.add_subplot(gs[1, :])
    ax3.hist(aa_spacing, bins=150, range=(0, 600), density=True, color="tab:blue",
             alpha=0.8, label="Simulation")
    x = np.linspace(0, 600, 300)
    ax3.plot(x, np.exp(-x / AA_SPACING_MEAN) / AA_SPACING_MEAN, color="red",
             label=f"Exponential, mean {AA_SPACING_MEAN:.0f} µm (Fig 3)")
    ax3.set_xlabel("Distance between neighbouring AAs (µm)")
    ax3.set_ylabel("Probability density")
    ax3.set_xlim(0, 600)
    ax3.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.show()

if __name__ == "__main__":
    Tree = VascularTree(seed = 0)
    Tree.grow_tree()
    Tree.check_tree()
    # print(Tree.count_arterioles())
    # arteriole_statistics("ABT")
    # arteriole_statistics("KSABT")
