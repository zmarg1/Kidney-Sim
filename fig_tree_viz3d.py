"""3D pictures of the arterial tree (paper figures full_tree_submission, validation_trees).
 
Plotting only; nothing here changes the tree or any simulation. The tree model
(trees.py) gives each vessel a diameter, a length and a parent, but no direction
in space, and Postnov et al. (2016) do not say how they placed vessels for their
Figs 8-9. The layout rule here is our own choice for the picture:
  - At a bifurcation, each daughter leaves at Murray's minimum-work branching
    angle (Murray 1926; the wider daughter bends less), in a branching plane
    turned by a random amount around the parent.
  - Each daughter leans slightly toward straight up (PULL).
  - KSABT side arterioles leave at AA_ANGLE in a random direction; the vessel
    carries on straight.
Vessels are drawn as shaded tubes (radius exaggerated by tube_scale so they are
visible); arterioles are thin green lines with a dot for the glomerulus.
 
Usage
-----
python fig_tree_viz3d.py      (~15 s)
 
Output
------
figures/full_tree_submission.png   full tree (KSABT, 530 µm root, seed 0) in grey, one
                                   branch of ~4000 arterioles in colour
figures/validation_trees.png       five KSABT trees with 200 µm root, seeds 0-4
 
References
----------
Murray CD (1926) J Gen Physiol 9(6):835-841.
Postnov DD et al. (2016) PLoS Comput Biol 12(7):e1004922.
"""
 
import os
import sys
 
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
 
import trees
 
UP = np.array([0.0, 0.0, 1.0])
PULL = 0.12          # lean of each daughter toward straight up
AA_ANGLE = 80        # angle of side arterioles from their parent vessel [deg]
RED = np.array([0.70, 0.02, 0.02])
GREY = np.array([0.80, 0.80, 0.80])
 
 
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
 
 
def layout_3d(tree, seed=0):
    """Start and end point [µm] of every vessel, indexed by vessel ID (layout: see module doc)."""
    rng = np.random.default_rng(seed)
    n = len(tree.vessels)
    start, end = np.zeros((n, 3)), np.zeros((n, 3))
 
    u, _ = _basis(UP)
    # Stack items: vessel, start point, direction, side vector of the parent's branching plane
    stack = [(tree.root, np.zeros(3), UP.copy(), u)]
    while stack:
        v, p0, d, plane = stack.pop()
        p1 = p0 + d * v.length
        start[v.ID], end[v.ID] = p0, p1
        if v.first_daughter is None:
            continue
        c1, c2 = v.first_daughter, v.second_daughter
 
        # KSABT side arteriole: the AA sticks out, the vessel carries on
        if c1.is_side_aa:
            a = np.radians(AA_ANGLE)
            s, w = _basis(d)
            phi = rng.uniform(0, 2 * np.pi)
            side = np.cos(phi) * s + np.sin(phi) * w
            stack.append((c1, p1, _unit(np.cos(a) * d + np.sin(a) * side), plane))
            stack.append((c2, p1, d, plane))
            continue
 
        # Bifurcation: branching plane turned by a random amount around the parent
        in_plane = plane - np.dot(plane, d) * d
        plane = _unit(in_plane) if np.linalg.norm(in_plane) > 1e-6 else _basis(d)[0]
        side = _rotate_perp(plane, d, rng.uniform(0, 2 * np.pi))
 
        # Murray's branching angles of the two daughters from the parent direction
        d0, d1, d2 = v.diameter, c1.diameter, c2.diameter
        a1 = np.arccos(np.clip((d0**4 + d1**4 - d2**4) / (2 * d0**2 * d1**2), -1, 1))
        a2 = np.arccos(np.clip((d0**4 + d2**4 - d1**4) / (2 * d0**2 * d2**2), -1, 1))
        for c, a, sgn in ((c1, a1, 1), (c2, a2, -1)):
            nd = _unit(np.cos(a) * d + sgn * np.sin(a) * side)
            stack.append((c, p1, _unit(nd + PULL * UP), side))
    return start, end
 
 
def _tube_faces(p0, p1, r, k=8):
    """Side faces (k quads) of a cylinder from p0 to p1 with radius r, and their normals."""
    d = _unit(p1 - p0)
    u, w = _basis(d)
    ang = np.linspace(0, 2 * np.pi, k + 1)
    ring = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w      # (k+1, 3)
    a, b = p0 + r * ring, p1 + r * ring
    faces = np.stack([a[:-1], a[1:], b[1:], b[:-1]], axis=1)       # (k, 4, 3)
    mid = 0.5 * (ang[:-1] + ang[1:])
    normals = np.cos(mid)[:, None] * u + np.sin(mid)[:, None] * w
    return faces, normals
 
 
def _draw_tubes(ax, tree, start, end, tube_scale, elev, azim, highlight=None):
    """Non-AA vessels as shaded tubes, lit from the camera side, upper left.
 
    highlight : bool array, optional
        Vessels drawn red; the others are drawn flat light grey. None: all red.
    """
    el, az = np.radians(elev + 30), np.radians(azim - 30)
    light = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    faces, colors = [], []
    for i in np.where(~tree.is_aa)[0]:
        if np.allclose(start[i], end[i]):
            continue
        f, nrm = _tube_faces(start[i], end[i], tube_scale * tree.diameters[i] / 2)
        shade = 0.35 + 0.65 * np.clip(nrm @ light, 0, 1)
        if highlight is None or highlight[i]:
            c = RED[None, :] * shade[:, None] + 0.25 * shade[:, None]**8
        else:
            shade = 0.75 + 0.25 * shade      # flatter shading keeps grey in the background
            c = GREY[None, :] * shade[:, None] + 0.25 * shade[:, None]**8
        faces.append(f)
        colors.append(np.clip(c, 0, 1))
    ax.add_collection3d(Poly3DCollection(np.concatenate(faces),
                                         facecolors=np.concatenate(colors), linewidths=0))
 
 
def _finish_axes(ax, start, end, elev, azim):
    """Equal-aspect box around the tree, camera angle, no axes."""
    pts = np.vstack([start, end])
    lo, hi = pts.min(0), pts.max(0)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo, zoom=1.1)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
 
 
def plot_tree_3d(tree, ax, seed=0, tube_scale=3.0, elev=10, azim=-60):
    """Draw the whole tree in 3D on the 3D axes `ax`."""
    start, end = layout_3d(tree, seed=seed)
    _draw_tubes(ax, tree, start, end, tube_scale, elev, azim)
    is_aa = tree.is_aa
    seg = np.stack([start, end], axis=1)
    ax.add_collection3d(Line3DCollection(seg[is_aa], colors="darkgreen", linewidths=0.5))
    ax.scatter(*end[is_aa].T, color="darkgreen", s=2, linewidths=0, depthshade=True)
    _finish_axes(ax, start, end, elev, azim)
 
 
def pick_branch(tree, n_aa=4000):
    """ID of the non-AA vessel whose subtree holds closest to n_aa arterioles."""
    par, is_aa = tree.parent_ids, tree.is_aa
    cnt = is_aa.astype(int)
    for i in range(len(par) - 1, 0, -1):     # daughters have larger IDs than parents
        if par[i] >= 0:
            cnt[par[i]] += cnt[i]
    cand = np.where(~is_aa & (cnt > 0))[0]
    return int(cand[np.argmin(np.abs(cnt[cand] - n_aa))])
 
 
def plot_branch_highlight(tree, filename, n_aa=4000, seed=0, tube_scale=3.0, elev=10,
                          azim_offset=-35):
    """Whole tree in light grey, one branch (and its arterioles) in colour.
 
    The branch is the one whose subtree holds closest to n_aa arterioles. The camera
    faces the branch, turned by azim_offset degrees so it is seen a bit from the side.
    """
    start, end = layout_3d(tree, seed=seed)
    is_aa, par = tree.is_aa, tree.parent_ids
    branch = pick_branch(tree, n_aa)
    sub = np.zeros(len(par), bool)
    sub[branch] = True
    for i in range(len(par)):                # parents come before daughters
        if par[i] >= 0 and sub[par[i]]:
            sub[i] = True
    c = end[sub].mean(0)
    azim = float(np.degrees(np.arctan2(c[1], c[0]))) + azim_offset
 
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(projection="3d")
    _draw_tubes(ax, tree, start, end, tube_scale, elev, azim, highlight=sub)
    seg = np.stack([start, end], axis=1)
    ax.add_collection3d(Line3DCollection(seg[is_aa & ~sub], colors=[(0.6, 0.6, 0.6, 0.08)],
                                         linewidths=0.3))
    ax.add_collection3d(Line3DCollection(seg[is_aa & sub], colors="darkgreen", linewidths=0.4))
    ax.scatter(*end[is_aa & sub].T, color="darkgreen", s=1.5, linewidths=0) # type: ignore
    _finish_axes(ax, start, end, elev, azim)
    print(f"Highlighted vessel {branch}: {tree.diameters[branch]:.0f} µm, "
          f"{int((is_aa & sub).sum())} arterioles")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(filename, dpi=200)
    plt.close(fig)
    print(f"Saved {filename}")
 
 
def plot_five_trees(filename, model="KSABT", d_initial=200, seeds=(0, 1, 2, 3, 4)):
    """One panel per seed, side by side."""
    n = len(seeds)
    fig = plt.figure(figsize=(3.6 * n, 4.2))
    for i, seed in enumerate(seeds):
        tree = trees.VascularTree(seed=seed, model=model, d_initial=d_initial)
        tree.grow_tree()
        ax = fig.add_axes([i / n, 0.0, 1 / n, 0.88], projection="3d") # type: ignore
        plot_tree_3d(tree, ax, seed=seed)
    fig.savefig(filename, dpi=200)
    plt.close(fig)
    print(f"Saved {filename}")
 
 
if __name__ == "__main__":
    sys.setrecursionlimit(100000)     # trees are grown recursively
    trees.LENGTH_RULE = "piece"       # corrected lengths, as in all reported results
    os.makedirs("figures", exist_ok=True)
 
    full = trees.VascularTree(seed=0, model="KSABT", d_initial=530)
    full.grow_tree()
    plot_branch_highlight(full, "figures/full_tree_submission.png", n_aa=4000, seed=0)
 
    plot_five_trees("figures/validation_trees.png", model="KSABT", d_initial=200)
 