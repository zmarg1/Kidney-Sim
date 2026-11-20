"""Generate a renal arterial graph based on Postnov et al. (2016)."""

from __future__ import annotations

# Standard libraries

# Third-party imports
import numpy as np
import math
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection



# Local imports


# --- Parameters ---
D_INITIAL = 530        # vessel diameter of the first vessel
D_STOP = 22             # vessel diameter where bifurcations stop
D_MIN = 20              # Length fit range lower bound (µm diameter), Postnov et al. 2016
D_MAX = 110             # Paper states [20;100] µm, but Fig 2 (right) is only reproduced when
                            #  order 6 (~108 µm) is included, so 110 is used to match the figure.

RENAL_RADII = np.array([10.08, 13.90, 20.06, 29.87, 39.29, 44.23, 53.87, 86.15, 139.83, 191.42, 216.10])    # Table 2, Nordsletten et al. 2006
RENAL_RADII_STD = np.array([0.14, 3.80, 6.90, 0.35, 1.08, 9.81, 12.51, 24.06, 20.11, 17.79, 4.74])          # Table 2, Nordsletten et al. 2006
RENAL_LENGTH = np.array([312, 423, 404, 656, 1001, 511, 1031, 2516,  8975, 1440,  185])                     # Table 5, Nordsletten et al. 2006
RENAL_LENGTH_STD = np.array([285, 283, 390, 286, 216, 0, 674, 2053, 1331, 647, 0])                          # Table 5, Nordsletten et al. 2006


class Vessel():
    """Represents the blood vessel segments of the tree."""
    def __init__(self):
        self.diameter = None
        self.length = None
        self.parent = None
        self.first_daughter:Vessel|None = None
        self.second_daughter:Vessel|None = None
        self.is_aa = False
        self.ID: int|None = None

class VascularTree():
    """Represents the vascular tree class."""
    def __init__(self):
        self.root = None
        self.diameter_coeffs = diameter_coeffs()
        self.length_coeffs = length_coeffs()
        self.seed = 42
        self.rng = np.random.default_rng(self.seed)
        self.vessels = []   # collects the vessels, in order of ID

    def grow_tree(self):
        self.root = self.grow(None, D_INITIAL)
        self.create_connectivity_matrix()
        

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
        mean = np.polyval(mean_coeffs, parent_diameter)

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

    def create_connectivity_matrix(self):
        if self.root is None:
            raise ValueError("Run grow_tree() before you create the connectivity matrix")
        # TODO make connectivity matrix
        return

    def grow(self, parent, diameter):
        #1.  Initialize vessel with diameter, linked to parent, and sample from Gvlvd to get length
        new_vessel = Vessel()
        new_vessel.diameter = diameter
        new_vessel.parent = parent
        new_vessel.length = self.calc_length(diameter)
        new_vessel.ID = len(self.vessels)
        self.vessels.append(new_vessel)
    
        #2. Base Case
        if diameter <= D_STOP:
            # mark vessel as afferent arteriole
            new_vessel.is_aa = True
            return new_vessel

        # 3. Calculate First Daughter, sample from Gddp
        Ddv1 = self.calc_daughter_diameter(new_vessel.diameter)

        # 4. Calculate Second Daughter, use Murray's law
        Ddv2 = self.second_daughter(new_vessel.diameter, Ddv1)

        # 5. Recursive Case 1: First Daughter
        new_vessel.first_daughter = self.grow(new_vessel, Ddv1)

        # 6. Recursive Case 2: Second Daughter
        new_vessel.second_daughter = self.grow(new_vessel, Ddv2)
        
        return new_vessel

    def second_daughter(self, parent_diameter, first_daughter_diameter):
        """Calculate the diameter of the second daughter based on Murray's law"""
        return math.cbrt(parent_diameter**3 - first_daughter_diameter**3)

def diameter_coeffs():
    diameters = 2 * np.array(RENAL_RADII)
    parents = diameters[1:]
    daughters = diameters[:-1]

    stds = 2 * RENAL_RADII_STD
    parents_diameter = diameters[1:]
    daughters_std = stds[:-1]

    # Perform cubic regression (degree=3)
    mean_coeffs = np.polyfit(parents, daughters, 3)

    # Perform linear regression 
    std_coeffs = np.polyfit(parents_diameter, daughters_std, 1)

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


def plot_figure_2b():
    # daughter-parent diameter distribution mean coeffs and std coeffs, G_{ddp}, Gaussian
        mean_coeffs, std_coeffs = diameter_coeffs()
    
        # Length distribution as a function of vessel diameter (G_vlvd)
        mean_length_coeffs, std_length_coeffs = length_coeffs()
    
        diameters  = 2 * RENAL_RADII
        length     = RENAL_LENGTH
        length_std = RENAL_LENGTH_STD
    
        # Fitted lines: mean and SD (both linear)
        x_line = np.linspace(20, 465, 400)
        x_bars = np.linspace(x_line[0], x_line[-1], 16)
        mean_line = np.polyval(mean_length_coeffs, x_line)
        mean_bars = np.polyval(mean_length_coeffs, x_bars)
        # Make sure to clip at zero so we do not go below
        std_bars = np.clip(np.polyval(std_length_coeffs, x_bars), 0, None)
    
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(x_line, mean_line, color="tab:blue", label="Linear approximation")
        ax.errorbar(x_bars, mean_bars, yerr=std_bars, fmt="none", ecolor="tab:blue", capsize=2, lw=0.8)
        ax.errorbar(diameters, length, yerr=length_std, fmt="o", color="red", capsize=3, markersize=3,
                    label="Nordsletten et al., 2006")
    
        ax.set_xlabel("Vessel diameter (µm)")
        ax.set_ylabel("Vessel length (µm)")
        ax.set_xlim(0, 500)
        ax.set_ylim(0, 12000)
        ax.legend(fontsize=8, loc="upper left")
        fig.tight_layout()
        fig.savefig("fig2_vessel_length.png", dpi=200)
        plt.show()
    
        print(std_length_coeffs)   # [slope, intercept]
        print(std_bars)

def plot_figure_2(filename="fig2.png"):
    """Our version of Fig 2: fitted distributions (blue) vs Nordsletten et al. 2006 data (red).
    Left: daughter vs parent diameter (G_ddp). Right: vessel length vs diameter (G_vlvd).
    Blue bars show ±1 SD of each fitted Gaussian."""
    diam_mean, diam_std = diameter_coeffs()
    len_mean, len_std = length_coeffs()

    diameters = 2 * RENAL_RADII
    diameters_std = 2 * RENAL_RADII_STD          # diameter SD = 2 × radius SD

    x_line = np.linspace(20, 465, 400)           # smooth fitted curves
    x_bars = np.linspace(20, 465, 16)            # where to draw the SD bars

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # --- Left: daughter vs parent diameter ---
    ax1.plot(x_line, np.polyval(diam_mean, x_line), color="tab:blue", label="Approximation")
    ax1.errorbar(x_bars, np.polyval(diam_mean, x_bars),
                 yerr=np.clip(np.polyval(diam_std, x_bars), 0, None),
                 fmt="none", ecolor="tab:blue", capsize=2, lw=0.8)
    ax1.errorbar(diameters[1:], diameters[:-1], yerr=diameters_std[:-1],
                 fmt="o", color="red", capsize=3, markersize=4, label="Nordsletten et al., 2006")
    ax1.set_xlabel("Parent vessel diameter (µm)")
    ax1.set_ylabel("Daughter vessel diameter (µm)")
    ax1.set_xlim(0, 500)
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
    ax2.set_xlim(0, 500)
    ax2.set_ylim(0, 12000)
    ax2.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.show()

def plot_figure_8(root, filename="fig8_bottom.png"):
    """Recreate Fig 8 bottom panels: simulated vessels (blue) vs Nordsletten data (red)."""
    # Walk the tree, collecting every vessel and every bifurcation
    diam, length, parent_d, daughter_d = [], [], [], []
    stack = [root]
    while stack:
        v = stack.pop()
        diam.append(v.diameter)
        length.append(v.length)
        if v.first_daughter is not None:
            for child in (v.first_daughter, v.second_daughter):
                parent_d.append(v.diameter)
                daughter_d.append(child.diameter)
                stack.append(child)

    data_d = 2 * RENAL_RADII
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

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
    ax2.errorbar(data_d[1:], data_d[:-1], yerr=RENAL_RADII_STD[:-1],   # undoubled, as in their figure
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
    ax.scatter(*end[is_aa].T, color="darkgreen", s=0.5, linewidths=0, depthshade=False)

    # Equal scaling on all axes, tree filling the panel
    pts = np.vstack([start, end])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo, zoom=1.2)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()

    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(filename, dpi=200)
    plt.show()


if __name__ == "__main__":
    Tree = VascularTree()
    Tree.grow_tree()
    print(Tree.count_arterioles())
    plot_figure_2()
    #plot_tree_3d(Tree)
