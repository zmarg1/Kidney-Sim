"""3D pictures of the vascular tree, in the style of Postnov et al. 2016, Figs 8-9 (top).

Plotting only. The tree model (trees.py) gives each vessel a diameter, a length
and a parent, but no direction in space. Postnov et al. 2016 do not say how they
placed vessels for Figs 8-9, so every layout rule here is our own choice for the
picture. Nothing here changes the tree or any simulation.

Layout options (see LAYOUTS):
  angle   "murray": Murray's optimal branching angles (the wider daughter bends less;
                    Murray 1926, cos-law for minimum work), times angle_scale.
          "fixed":  both daughters leave at fixed_angle, the wider one bends less in
                    proportion to its diameter.
  roll    "random": the branching plane turns by a random amount around the parent.
          "90":     the branching plane turns ~90 deg from the parent's plane
                    (+- roll_jitter), which spreads the tree in all 3 directions.
  pull    lean of each daughter toward straight up (0 = none).
  outward lean of each daughter away from the trunk axis (makes a wide crown).
  wobble  small random bend (deg) where a KSABT vessel continues past a side
          arteriole (0 = perfectly straight).
Side arterioles (KSABT) leave at aa_angle deg in a random direction.

Drawing: vessels are shaded 3D tubes (radius exaggerated by tube_scale so they are
visible); arterioles are thin green lines with a dot for the glomerulus.
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

UP = np.array([0.0, 0.0, 1.0])

# Named layout presets: keyword arguments for layout_3d
LAYOUTS = {
    "A_murray_random": dict(angle="murray", angle_scale=1.0, roll="random", pull=0.12, outward=0.0, wobble=0),
    "B_murray_90":     dict(angle="murray", angle_scale=1.2, roll="90",     pull=0.08, outward=0.0, wobble=5),
    "C_wide_crown":    dict(angle="fixed",  fixed_angle=55,  roll="90",     pull=0.15, outward=0.25, wobble=5),
    "D_umbrella":      dict(angle="fixed",  fixed_angle=70,  roll="90",     pull=0.30, outward=0.40, wobble=8),
}


def _unit(v):
    return v / np.linalg.norm(v)


def _basis(d):
    """Two unit vectors perpendicular to d and to each other."""
    helper = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = _unit(np.cross(d, helper))
    return u, np.cross(d, u)


def _rotate_perp(side, d, angle):
    """Turn the vector `side` (perpendicular to d) by `angle` around d."""
    return np.cos(angle) * side + np.sin(angle) * np.cross(d, side)


def layout_3d(tree, seed=0, angle="murray", angle_scale=1.0, fixed_angle=55,
              roll="random", roll_jitter=20, pull=0.12, outward=0.0, wobble=0,
              aa_angle=80):
    """Start and end point (um) of every vessel, indexed by vessel ID."""
    rng = np.random.default_rng(seed)
    n = len(tree.vessels)
    start, end = np.zeros((n, 3)), np.zeros((n, 3))

    u, _ = _basis(UP)
    # stack items: vessel, start point, direction, side vector of the parent's branching plane
    stack = [(tree.root, np.zeros(3), UP.copy(), u)]
    while stack:
        v, p0, d, plane = stack.pop()
        p1 = p0 + d * v.length
        start[v.ID], end[v.ID] = p0, p1
        if v.first_daughter is None:
            continue
        c1, c2 = v.first_daughter, v.second_daughter

        # KSABT side arteriole: AA sticks out, the vessel carries on
        if c1.is_side_aa:
            a = np.radians(aa_angle)
            s, w = _basis(d)
            phi = rng.uniform(0, 2 * np.pi)
            side = np.cos(phi) * s + np.sin(phi) * w
            stack.append((c1, p1, _unit(np.cos(a) * d + np.sin(a) * side), plane))
            nd = d
            if wobble:
                b = np.radians(rng.normal(0, wobble))
                phi = rng.uniform(0, 2 * np.pi)
                side = np.cos(phi) * s + np.sin(phi) * w
                nd = _unit(np.cos(b) * d + np.sin(b) * side)
            stack.append((c2, p1, nd, plane))
            continue

        # Real bifurcation: choose the branching plane
        plane = _unit(plane - np.dot(plane, d) * d) if np.linalg.norm(plane - np.dot(plane, d) * d) > 1e-6 else _basis(d)[0]
        if roll == "90":
            side = _rotate_perp(plane, d, np.radians(90 + rng.normal(0, roll_jitter)))
        else:
            side = _rotate_perp(plane, d, rng.uniform(0, 2 * np.pi))

        # Angles of the two daughters away from the parent direction
        d0, d1, d2 = v.diameter, c1.diameter, c2.diameter
        if angle == "murray":
            a1 = np.arccos(np.clip((d0**4 + d1**4 - d2**4) / (2 * d0**2 * d1**2), -1, 1))
            a2 = np.arccos(np.clip((d0**4 + d2**4 - d1**4) / (2 * d0**2 * d2**2), -1, 1))
            a1, a2 = angle_scale * a1, angle_scale * a2
        else:
            total = np.radians(2 * fixed_angle)
            a1 = total * d2 / (d1 + d2)       # wider daughter bends less
            a2 = total * d1 / (d1 + d2)

        # Away from the trunk axis (horizontal direction of this point)
        radial = np.array([p1[0], p1[1], 0.0])
        radial = _unit(radial) if np.linalg.norm(radial) > 1e-6 else np.zeros(3)

        for c, a, sgn in ((c1, a1, 1), (c2, a2, -1)):
            nd = _unit(np.cos(a) * d + sgn * np.sin(a) * side)
            nd = _unit(nd + pull * UP + outward * radial)
            stack.append((c, p1, nd, side))
    return start, end


def _tube_faces(p0, p1, r, k=8):
    """Side faces (k quads) of a cylinder from p0 to p1 with radius r, plus their normals."""
    d = _unit(p1 - p0)
    u, w = _basis(d)
    ang = np.linspace(0, 2 * np.pi, k + 1)
    ring = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w      # (k+1, 3)
    a, b = p0 + r * ring, p1 + r * ring
    faces = np.stack([a[:-1], a[1:], b[1:], b[:-1]], axis=1)       # (k, 4, 3)
    mid = 0.5 * (ang[:-1] + ang[1:])
    normals = np.cos(mid)[:, None] * u + np.sin(mid)[:, None] * w
    return faces, normals


def plot_tree_3d(tree, ax=None, filename=None, seed=0, layout="A_murray_random",
                 tube_scale=3.0, elev=10, azim=-60, title=None, **overrides):
    """Draw the tree as shaded tubes in 3D. `layout` is a key of LAYOUTS;
    any layout_3d keyword in `overrides` replaces the preset value."""
    opts = dict(LAYOUTS[layout]); opts.update(overrides)
    start, end = layout_3d(tree, seed=seed, **opts)
    diam, is_aa = tree.diameters, tree.is_aa

    own = ax is None
    if own:
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(projection="3d")

    # Vessels: shaded tubes. Light from the camera side, upper left.
    el, az = np.radians(elev + 30), np.radians(azim - 30)
    light = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    base = np.array([0.70, 0.02, 0.02])
    faces, colors = [], []
    for i in np.where(~is_aa)[0]:
        if np.allclose(start[i], end[i]):
            continue
        f, nrm = _tube_faces(start[i], end[i], tube_scale * diam[i] / 2)
        shade = 0.35 + 0.65 * np.clip(nrm @ light, 0, 1)
        faces.append(f)
        colors.append(np.clip(base[None, :] * shade[:, None] + 0.25 * shade[:, None]**8, 0, 1))
    ax.add_collection3d(Poly3DCollection(np.concatenate(faces), facecolors=np.concatenate(colors),
                                         linewidths=0))

    # Afferent arterioles: thin green lines with a glomerulus dot
    seg = np.stack([start, end], axis=1)
    ax.add_collection3d(Line3DCollection(seg[is_aa], colors="darkgreen", linewidths=0.5))
    ax.scatter(*end[is_aa].T, color="darkgreen", s=2, linewidths=0, depthshade=True)

    pts = np.vstack([start, end])
    lo, hi = pts.min(0), pts.max(0)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo, zoom=1.1)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=9)

    if own:
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        if filename:
            fig.savefig(filename, dpi=200)
        plt.show()
    return ax


def compare_layouts(model="KSABT", d_initial=200, seed=0, filename="tree3d_layouts.png", **kw):
    """One panel per layout preset, same tree."""
    import trees
    t = trees.VascularTree(seed=seed, model=model, d_initial=d_initial)
    t.grow_tree()
    fig = plt.figure(figsize=(4 * len(LAYOUTS), 4.5))
    for i, name in enumerate(LAYOUTS):
        ax = fig.add_subplot(1, len(LAYOUTS), i + 1, projection="3d")
        plot_tree_3d(t, ax=ax, seed=seed, layout=name, title=name, **kw)
    fig.suptitle(f"{model}, D_initial = {d_initial} um, seed {seed}")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.92, wspace=0)
    fig.savefig(filename, dpi=150)
    plt.show()


if __name__ == "__main__":
    import sys
    import trees
    sys.setrecursionlimit(100000)     # the tree is built and walked recursively

    # Chosen picture: KSABT, D_initial = 200 um, seed 1, layout A
    tree = trees.VascularTree(seed=1, model="KSABT", d_initial=200)
    tree.grow_tree()
    plot_tree_3d(tree, filename="tree3d_KSABT200_seed1.png", seed=1, layout="A_murray_random")

    # Optional: all layouts side by side for one tree
    # compare_layouts("KSABT", 200, seed=1, filename="tree3d_layouts_KSABT200_seed1.png")
