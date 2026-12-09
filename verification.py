"""Verification of the tree code (trees.py) against its sources.

check_tree              : tree structure and Murray's law (sum of AA d^3 = root d^3)
plot_figure_2           : fitted diameter and length distributions vs Nordsletten et al.
                          (2006) data (Postnov et al. 2016, Fig 2)
plot_figure_8           : simulated vessels vs Nordsletten data (Postnov Fig 8, ABT;
                          Fig 9 middle panels, KSABT)
plot_figure_9           : KSABT vessels and side-AA spacing (Postnov Fig 9)
arteriole_statistics    : AA count and diameter (Postnov Table 1)
aa_diameter_sensitivity : AA count for alternative side-AA diameters

Usage: python verification.py   (one tree, check_tree and Fig 2; a few seconds)
"""

import numpy as np
import matplotlib.pyplot as plt

import trees
from trees import (VascularTree, RENAL_RADII, RENAL_RADII_STD, RENAL_LENGTH, RENAL_LENGTH_STD,
                   MIN_PARENT_DIAMETER, MAX_PARENT_DIAMETER, D_INITIAL, D_STOP,
                   AA_SPACING_MEAN, MODEL, daughter_mean, diameter_coeffs, length_coeffs)

DATA_LABEL = "Nordsletten et al., 2006"


def check_tree(tree):
    """Assert that the tree is well formed and obeys Murray's law; print a summary.

    Checks: one root; AAs have no daughters; every other vessel has exactly two;
    parents are created before daughters; sum of AA diameters^3 = root diameter^3.
    """
    n = len(tree.vessels)
    n_daughters = np.asarray(tree.connectivity.sum(axis=1)).ravel()

    n_roots = np.sum(tree.parent_ids == -1)
    assert n_roots == 1, f"expected 1 root, found {n_roots}"
    assert np.all(n_daughters[tree.is_aa] == 0), "an arteriole has daughters"
    assert np.all(n_daughters[~tree.is_aa] == 2), "a vessel does not have exactly 2 daughters"
    assert np.all(tree.parent_ids < np.arange(n)), "a parent was created after its daughter"
    assert np.isclose(np.sum(tree.diameters[tree.is_aa] ** 3), tree.diameters[0] ** 3), \
        "arteriole d^3 does not sum to root d^3 (Murray's law)"

    print(f"Tree OK: {n} vessels, {np.sum(tree.is_aa)} arterioles, "
          f"{tree.connectivity.nnz} connections")


def plot_figure_2(filename="fig2.png", rule="element"):
    """Fitted distributions (blue, mean +/- 1 SD) vs Nordsletten et al. 2006 (red).

    Left: daughter vs parent diameter; dotted lines bound the data range, outside
    which the daughter mean uses the edge ratio. Right: length vs diameter.

    rule : length rule for the right panel. Default "element", as in Postnov
           et al. 2016 Fig 2 (the red points are Nordsletten element lengths).
    """
    diam_mean, diam_std = diameter_coeffs()
    len_mean, len_std = length_coeffs(rule)
    diameters = 2 * RENAL_RADII
    diameters_std = 2 * RENAL_RADII_STD

    x_line = np.linspace(20, 530, 400)    # fitted curves
    x_bars = np.linspace(20, 530, 16)     # SD bars

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # Daughter vs parent diameter
    ax1.plot(x_line, [daughter_mean(p, diam_mean) for p in x_line],
             color="tab:blue", label="Approximation")
    ax1.errorbar(x_bars, [daughter_mean(p, diam_mean) for p in x_bars],
                 yerr=np.clip(np.polyval(diam_std, x_bars), 0, None),
                 fmt="none", ecolor="tab:blue", capsize=2, lw=0.8)
    ax1.errorbar(diameters[1:], diameters[:-1], yerr=diameters_std[:-1],
                 fmt="o", color="red", capsize=3, markersize=4, label=DATA_LABEL)
    for edge in (MIN_PARENT_DIAMETER, MAX_PARENT_DIAMETER):
        ax1.axvline(edge, color="gray", ls=":", lw=1)
    ax1.set(xlabel="Parent vessel diameter (µm)", ylabel="Daughter vessel diameter (µm)",
            xlim=(0, 550), ylim=(0, 600))
    ax1.legend(fontsize=8, loc="upper left")

    # Length vs diameter
    ax2.plot(x_line, np.polyval(len_mean, x_line), color="tab:blue", label="Approximation")
    ax2.errorbar(x_bars, np.polyval(len_mean, x_bars),
                 yerr=np.clip(np.polyval(len_std, x_bars), 0, None),
                 fmt="none", ecolor="tab:blue", capsize=2, lw=0.8)
    ax2.errorbar(diameters, RENAL_LENGTH, yerr=RENAL_LENGTH_STD,
                 fmt="o", color="red", capsize=3, markersize=4, label=DATA_LABEL)
    ax2.set(xlabel="Vessel diameter (µm)", ylabel="Vessel length (µm)",
            xlim=(0, 550), ylim=(0, 12000))
    ax2.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.show()


def vessel_statistics(tree, include_aa=True):
    """Per-vessel data for Figs 8-9, with each KSABT segment chain merged into one vessel.

    Parameters
    ----------
    tree : trees.VascularTree
    include_aa : bool
        Include afferent arterioles (Fig 8 does, Fig 9 does not).

    Returns
    -------
    vessel_diam, vessel_len : list
        Starting diameter and total length of each vessel [um].
    parent_d, daughter_d : list
        Parent and daughter diameters at true bifurcations [um].
    aa_spacing : list
        Distances between neighbouring side AAs along a vessel [um].
    """
    vessel_diam, vessel_len = [], []
    parent_d, daughter_d = [], []
    aa_spacing = []

    for v in tree.vessels:
        if v.is_continuation or (v.is_aa and not include_aa):
            continue                                    # start only at a real vessel start

        # Walk the chain of segments that make up this vessel
        total_length = 0.0
        segment = v
        while True:
            total_length += segment.length
            if segment.first_daughter is not None and segment.first_daughter.is_side_aa:
                if segment.is_continuation:
                    aa_spacing.append(segment.length)
                segment = segment.second_daughter
                if segment.is_aa:                       # narrowed below D_STOP: vessel ends
                    break
            else:
                break
        vessel_diam.append(v.diameter)
        vessel_len.append(total_length)

        # The last segment of the chain bifurcates (if it branches at all)
        if segment.first_daughter is not None and not segment.first_daughter.is_side_aa:
            for child in (segment.first_daughter, segment.second_daughter):
                if include_aa or not child.is_aa:
                    parent_d.append(segment.diameter)
                    daughter_d.append(child.diameter)

    return vessel_diam, vessel_len, parent_d, daughter_d, aa_spacing


def _morphometry_panels(ax1, ax2, diam, length, parent_d, daughter_d, color):
    """Left: length vs diameter. Right: daughter vs parent diameter. Simulation vs data."""
    data_d = 2 * RENAL_RADII
    ax1.plot(diam, length, ".", color=color, markersize=2, label="Simulation")
    ax1.errorbar(data_d, RENAL_LENGTH, yerr=RENAL_LENGTH_STD, fmt="o", color="red",
                 capsize=3, markersize=4, label=DATA_LABEL)
    ax1.set(xlabel="Vessel diameter (µm)", ylabel="Vessel length (µm)",
            xlim=(0, 600), ylim=(0, 12000))
    ax1.legend(fontsize=8, loc="upper left")

    ax2.plot(parent_d, daughter_d, ".", color=color, markersize=2, label="Simulation")
    ax2.errorbar(data_d[1:], data_d[:-1], yerr=2 * RENAL_RADII_STD[:-1], fmt="o", color="red",
                 capsize=3, markersize=4, label=DATA_LABEL)
    ax2.set(xlabel="Parent vessel diameter (µm)", ylabel="Daughter vessel diameter (µm)",
            xlim=(0, 600), ylim=(0, 600))
    ax2.legend(fontsize=8, loc="upper left")


def plot_figure_8(tree, filename="fig8_bottom.png"):
    """Postnov Fig 8 bottom (ABT, AAs included) or Fig 9 middle (KSABT, AAs excluded)."""
    diam, length, parent_d, daughter_d, _ = vessel_statistics(tree, include_aa=(tree.model == "ABT"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle(f"{tree.model}, D_initial = {D_INITIAL} µm, D_stop = {D_STOP} µm")
    _morphometry_panels(ax1, ax2, diam, length, parent_d, daughter_d, color="blue")
    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.show()


def plot_figure_9(tree, filename="fig9.png"):
    """Postnov Fig 9 (KSABT): vessel morphometry (top, AAs excluded) and the
    distribution of distances between neighbouring side AAs (bottom)."""
    if tree.model != "KSABT":
        raise ValueError("plot_figure_9 is for KSABT trees; use plot_figure_8 for ABT")
    diam, length, parent_d, daughter_d, aa_spacing = vessel_statistics(tree, include_aa=False)

    fig = plt.figure(figsize=(10, 8))
    gs = fig.add_gridspec(2, 2)
    _morphometry_panels(fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
                        diam, length, parent_d, daughter_d, color="tab:blue")

    ax3 = fig.add_subplot(gs[1, :])
    ax3.hist(aa_spacing, bins=150, range=(0, 600), density=True, color="tab:blue",
             alpha=0.8, label="Simulation")
    x = np.linspace(0, 600, 300)
    ax3.plot(x, np.exp(-x / AA_SPACING_MEAN) / AA_SPACING_MEAN, color="red",
             label=f"Exponential, mean {AA_SPACING_MEAN:.0f} µm (Fig 3)")
    ax3.set(xlabel="Distance between neighbouring AAs (µm)", ylabel="Probability density",
            xlim=(0, 600))
    ax3.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.show()


def arteriole_statistics(model=MODEL, n_seeds=10):
    """Print AA count (mean, SD across seeds) and AA diameter (mean, within-tree SD,
    averaged across seeds) beside Postnov et al. 2016 Table 1. Returns the per-seed values."""
    counts, diameter_means, diameter_stds = [], [], []
    for seed in range(n_seeds):
        tree = VascularTree(seed=seed, model=model)
        tree.grow_tree()
        d_aa = tree.diameters[tree.is_aa]
        counts.append(len(d_aa))
        diameter_means.append(np.mean(d_aa))
        diameter_stds.append(np.std(d_aa))

    postnov = {"ABT": (20188, 19.37, 1.36), "KSABT": (32127, 19.25, 1.81)}[model]   # Table 1
    print(f"{'Structure':<20}{'Diameter RA, µm':>16}{'Number AA':>12}"
          f"{'Std. Dev.':>11}{'Diameter AA, µm':>17}{'Std. Dev., µm':>15}")
    print(f"{f'{model} (ours, n={n_seeds})':<20}{D_INITIAL:>16}{np.mean(counts):>12.0f}"
          f"{np.std(counts):>11.0f}{np.mean(diameter_means):>17.2f}{np.mean(diameter_stds):>15.2f}")
    print(f"{f'{model} (Postnov)':<20}{530:>16}{postnov[0]:>12}{'-':>11}"
          f"{postnov[1]:>17.2f}{postnov[2]:>15.2f}")
    return counts, diameter_means, diameter_stds


def aa_diameter_sensitivity(n_seeds=3):
    """Print the KSABT AA count for three side-AA diameters (mean +/- SD [um]):
    hypertensive SHR casts (14.3), normotensive WKY casts (17.1, used),
    Nordsletten order 0 (20.2)."""
    settings = [("Hypertensive (SHR) / JS", 14.3, 0.5),
                ("Normotensive (WKY), main", 17.1, 0.6),
                ("Nordsletten order 0", 20.2, 0.28)]

    print(f"KSABT, D_initial = {D_INITIAL} µm, D_stop = {D_STOP} µm, {n_seeds} seeds")
    print(f"{'Source':<27}{'G_aad, µm':>12}{'Number AA':>12}{'Std. Dev.':>11}{'Diameter AA, µm':>18}")
    for label, mean, std in settings:
        counts, diameters = [], []
        for seed in range(n_seeds):
            tree = VascularTree(seed=seed, model="KSABT", aa_diameter_mean=mean, aa_diameter_std=std)
            tree.grow_tree()
            counts.append(tree.count_arterioles())
            diameters.append(np.mean(tree.diameters[tree.is_aa]))
        print(f"{label:<27}{mean:>7.1f} ± {std:<3.1f}{np.mean(counts):>10.0f}"
              f"{np.std(counts):>11.0f}{np.mean(diameters):>18.1f}")


if __name__ == "__main__":
    trees.LENGTH_RULE = "piece"      # the tree used for all results
    tree = VascularTree(seed=0, model="KSABT", d_initial=530)
    tree.grow_tree()
    check_tree(tree)
    plot_figure_2("fig2.png")