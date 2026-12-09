"""Stochastic growth of the rat renal arterial tree (Postnov et al., 2016).

Vessel diameters and lengths are drawn from Gaussian fits to the rat renal
arterial morphometry of Nordsletten et al. (2006). Diameters follow Murray's
law at every branch point. The terminal vessels are afferent arterioles (AAs),
each feeding one nephron (see network.py).

Models
------
ABT   : vessels branch only at bifurcations, until the diameter is <= D_STOP.
KSABT : in addition, AAs branch off the side of vessels at exponentially
        distributed spacings (kidney-specific ABT).

Deviations from Postnov et al. (2016)
-------------------------------------
1. Length fit range D_MAX = 110 um (paper: 100 um); needed to reproduce their Fig 2.
2. Side-AA diameter (not given in the paper): 17.1 +/- 0.6 um, normotensive WKY
   rat casts (doi:10.1007/BF00718651).
3. Vessel lengths (LENGTH_RULE = "piece"): Nordsletten Table 5 lengths are per
   Strahler element (a run of same-order vessel), not per vessel segment. Each
   is divided by the mean number of segments per element (Nordsletten Table 3).
   "element" keeps the original Postnov rule.

References
----------
Postnov DD et al. (2016) PLoS Comput Biol 12(7):e1004922.
Nordsletten DA et al. (2006) Am J Physiol Heart Circ Physiol 291:H296-H309.
"""

import math

import numpy as np
import scipy.sparse as sp


# --- Tree parameters ---
D_INITIAL = 530     # root (renal artery) diameter [um], Postnov et al. 2016
D_STOP = 22         # vessels this narrow or narrower become AAs [um]
D_MIN = 20          # length fit range, lower bound [um diameter]
D_MAX = 110         # length fit range, upper bound [um]; deviation 1
MODEL = "KSABT"     # "ABT" or "KSABT"

# --- Morphometry by Strahler order 0-10 (Nordsletten et al. 2006) ---
RENAL_RADII = np.array([10.08, 13.90, 20.06, 29.87, 39.29, 44.23,
                        53.87, 86.15, 139.83, 191.42, 216.10])        # mean radius [um], Table 2
RENAL_RADII_STD = np.array([0.14, 3.80, 6.90, 0.35, 1.08, 9.81,
                            12.51, 24.06, 20.11, 17.79, 4.74])        # SD [um], Table 2
RENAL_LENGTH = np.array([312, 423, 404, 656, 1001, 511,
                         1031, 2516, 8975, 1440, 185])                # element length [um], Table 5
RENAL_LENGTH_STD = np.array([285, 283, 390, 286, 216, 0,
                             674, 2053, 1331, 647, 0])                # SD [um], Table 5

# Mean daughters per element: column sums of the connectivity matrix (Table 3).
# Order 0 has no daughters. Segments per element = 1 + (column sum - 2).
RENAL_CONNECTIVITY_COLSUM = np.array([np.nan, 2.14, 0.14 + 2.71, 0.75 + 0.50 + 2.75,
                                      1.00 + 1.50 + 2.00, 0.33 + 0.33 + 2.33,
                                      0.04 + 2.30, 0.09 + 0.09 + 1.05 + 3.05,
                                      2.33 + 2.83 + 4.00, 0.33 + 2.00, 2.00])
RENAL_PIECES = np.where(np.isnan(RENAL_CONNECTIVITY_COLSUM), 1.0,
                        RENAL_CONNECTIVITY_COLSUM - 1.0)

LENGTH_RULE = "piece"   # "piece" (corrected, used for all results) or "element" (Postnov 2016)

# Range of parent diameters covered by the data; the cubic daughter fit is used only inside it
MIN_PARENT_DIAMETER = 2 * RENAL_RADII[1:].min()   # 27.8 um
MAX_PARENT_DIAMETER = 2 * RENAL_RADII.max()       # 432.2 um

# --- KSABT side arterioles ---
AA_SPACING_MEAN = 97.0    # mean spacing between side AAs [um], exponential fit, Postnov Fig 3
AA_DIAMETER_MEAN = 17.1   # side-AA diameter [um]; deviation 2
AA_DIAMETER_STD = 0.6     # [um]


class Vessel:
    """One vessel segment of the tree."""

    def __init__(self):
        self.diameter: float = 0.0             # [um]
        self.length: float = 0.0               # [um]
        self.parent = None
        self.first_daughter: Vessel | None = None
        self.second_daughter: Vessel | None = None
        self.is_aa = False                     # terminal afferent arteriole
        self.ID: int | None = None             # index in creation order
        self.is_side_aa = False                # KSABT: AA branching off the side of a vessel
        self.is_continuation = False           # KSABT: next segment of the same vessel


class VascularTree:
    """Renal arterial tree grown from a single root vessel.

    Parameters
    ----------
    seed : int or None
        Random seed; the same seed gives the same tree.
    model : {"ABT", "KSABT"}
    d_initial : float
        Root diameter [um].
    aa_diameter_mean, aa_diameter_std : float
        Side-AA diameter distribution [um] (KSABT only).

    After grow_tree(), the tree is also stored as arrays indexed by vessel ID:
    diameters, lengths [um], parent_ids (-1 for the root), is_aa, and a sparse
    parent-to-daughter matrix, connectivity.
    """

    def __init__(self, seed=None, model=MODEL, d_initial=D_INITIAL,
                 aa_diameter_mean=AA_DIAMETER_MEAN, aa_diameter_std=AA_DIAMETER_STD):
        self.seed = seed
        self.model = model
        self.d_initial = d_initial
        self.aa_diameter_mean = aa_diameter_mean
        self.aa_diameter_std = aa_diameter_std
        self.rng = np.random.default_rng(seed)
        self.diameter_coeffs = diameter_coeffs()
        self.length_coeffs = length_coeffs()
        self.root = None
        self.vessels = []   # in order of ID

    def grow_tree(self):
        """Grow the whole tree from the root, then build the array views."""
        self.root = self.grow(None, self.d_initial)
        self.to_arrays()
        self.create_connectivity_matrix()

    def to_arrays(self):
        """Store diameters, lengths, parent_ids and is_aa as arrays indexed by ID."""
        n = len(self.vessels)
        self.diameters = np.zeros(n)
        self.lengths = np.zeros(n)
        self.parent_ids = np.zeros(n, dtype=int)
        self.is_aa = np.zeros(n, dtype=bool)
        for v in self.vessels:
            self.diameters[v.ID] = v.diameter
            self.lengths[v.ID] = v.length
            self.is_aa[v.ID] = v.is_aa
            self.parent_ids[v.ID] = -1 if v.parent is None else v.parent.ID

    def create_connectivity_matrix(self):
        """Sparse N x N matrix with connectivity[i, j] = 1 if vessel j is a daughter of i."""
        if self.root is None:
            raise ValueError("Run grow_tree() first")
        n = len(self.vessels)
        children = np.flatnonzero(self.parent_ids >= 0)
        parents = self.parent_ids[children]
        self.connectivity = sp.csr_matrix((np.ones(len(children)), (parents, children)),
                                          shape=(n, n))

    def count_arterioles(self):
        """Number of afferent arterioles (= nephrons)."""
        return int(self.is_aa.sum())

    # --- Random draws ---
    def calc_aa_spacing(self):
        """Distance to the next side AA along a vessel (exponential) [um]."""
        return self.rng.exponential(AA_SPACING_MEAN)

    def calc_aa_diameter(self):
        """Side-AA diameter (Gaussian, redrawn until positive) [um]."""
        d = self.rng.normal(self.aa_diameter_mean, self.aa_diameter_std)
        while d <= 0:
            d = self.rng.normal(self.aa_diameter_mean, self.aa_diameter_std)
        return d

    def calc_length(self, diameter):
        """Vessel length for a given diameter (Gaussian, redrawn until positive) [um]."""
        mean_coeffs, std_coeffs = self.length_coeffs
        mean = np.polyval(mean_coeffs, diameter)
        std = max(np.polyval(std_coeffs, diameter), 0.0)
        length = self.rng.normal(mean, std)
        while length <= 0:
            length = self.rng.normal(mean, std)
        return length

    def calc_daughter_diameter(self, parent_diameter):
        """First daughter's diameter (Gaussian, redrawn until 0 < d < parent) [um]."""
        mean_coeffs, std_coeffs = self.diameter_coeffs
        mean = daughter_mean(parent_diameter, mean_coeffs)
        std = max(np.polyval(std_coeffs, parent_diameter), 0.0)
        d = self.rng.normal(mean, std)
        while not (0 < d < parent_diameter):
            d = self.rng.normal(mean, std)
        return d

    def second_daughter(self, parent_diameter, first_daughter_diameter):
        """Second daughter's diameter from Murray's law: d2^3 = dp^3 - d1^3 [um]."""
        return math.cbrt(parent_diameter**3 - first_daughter_diameter**3)

    # --- Growth ---
    def grow(self, parent, diameter, length=None, is_aa=False, distance_to_next_aa=None):
        """Create one vessel and, recursively, everything downstream of it.

        length : given for a KSABT continuation segment (the rest of its vessel);
                 otherwise drawn from the length distribution.
        distance_to_next_aa : KSABT spacing carried over from the parent vessel.
        """
        v = Vessel()
        v.diameter = diameter
        v.parent = parent
        v.length = self.calc_length(diameter) if length is None else length
        v.ID = len(self.vessels)
        self.vessels.append(v)

        # Terminal vessel: afferent arteriole
        if is_aa or diameter <= D_STOP:
            v.is_aa = True
            return v

        # KSABT: a side AA falls on this vessel (never on the root)
        leftover = None
        if self.model == "KSABT" and parent is not None:
            position = self.calc_aa_spacing() if distance_to_next_aa is None else distance_to_next_aa
            if position < v.length:
                # Cut the vessel at the side AA; the remainder continues, narrowed by Murray's law
                remaining_length = v.length - position
                v.length = position
                aa_diameter = self.calc_aa_diameter()
                v.first_daughter = self.grow(v, aa_diameter, is_aa=True)
                v.first_daughter.is_side_aa = True
                next_diameter = math.cbrt(diameter**3 - aa_diameter**3)
                v.second_daughter = self.grow(v, next_diameter, length=remaining_length)
                v.second_daughter.is_continuation = True
                return v
            leftover = position - v.length       # next side AA lies beyond this vessel

        # Bifurcation
        d1 = self.calc_daughter_diameter(diameter)
        d2 = self.second_daughter(diameter, d1)
        v.first_daughter = self.grow(v, d1, distance_to_next_aa=leftover)
        v.second_daughter = self.grow(v, d2, distance_to_next_aa=leftover)
        return v


# --- Fits to the morphometry ---
def daughter_mean(parent_diameter, mean_coeffs):
    """Mean first-daughter diameter [um]: the cubic fit inside the data range;
    outside it, the daughter/parent ratio at the nearest edge of the range."""
    if parent_diameter < MIN_PARENT_DIAMETER:
        edge = MIN_PARENT_DIAMETER
    elif parent_diameter > MAX_PARENT_DIAMETER:
        edge = MAX_PARENT_DIAMETER
    else:
        return np.polyval(mean_coeffs, parent_diameter)
    return np.polyval(mean_coeffs, edge) / edge * parent_diameter


def diameter_coeffs():
    """Daughter-vs-parent diameter fit (Postnov G_ddp): cubic mean, weighted by
    1/sqrt(SD), and linear SD. Diameter SD = 2 x radius SD."""
    diameters = 2 * RENAL_RADII
    parents, daughters = diameters[1:], diameters[:-1]
    daughters_std = 2 * RENAL_RADII_STD[:-1]
    mean_coeffs = np.polyfit(parents, daughters, 3, w=1 / np.sqrt(daughters_std))
    std_coeffs = np.polyfit(parents, daughters_std, 1)
    return mean_coeffs, std_coeffs


def length_coeffs(rule=None):
    """Length-vs-diameter fit (Postnov G_vlvd) over D_MIN-D_MAX: linear mean and
    SD proportional to diameter (fit through zero).
    rule : "piece" or "element" (see module docstring); default LENGTH_RULE."""
    rule = LENGTH_RULE if rule is None else rule
    if rule == "element":
        lengths, std_lengths = RENAL_LENGTH, RENAL_LENGTH_STD
    elif rule == "piece":
        lengths, std_lengths = RENAL_LENGTH / RENAL_PIECES, RENAL_LENGTH_STD / RENAL_PIECES
    else:
        raise ValueError(f"unknown length rule {rule!r}")

    diameters = 2 * RENAL_RADII
    in_range = (diameters >= D_MIN) & (diameters <= D_MAX)
    has_std = in_range & (std_lengths > 0)
    d, s = diameters[has_std], std_lengths[has_std]
    k = np.sum(d * s) / np.sum(d * d)
    mean_coeffs = np.polyfit(diameters[in_range], lengths[in_range], 1)
    return mean_coeffs, np.array([k, 0.0])


if __name__ == "__main__":
    tree = VascularTree(seed=0)
    tree.grow_tree()
    print(f"{tree.model} tree (seed 0, lengths {LENGTH_RULE!r}): "
          f"{len(tree.vessels)} vessels, {tree.count_arterioles()} arterioles")