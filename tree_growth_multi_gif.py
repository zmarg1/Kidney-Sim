"""GIF of several vascular trees growing side by side, root first, in the same
style as tree_growth_gif.py (which this file reuses).

Default: 4 KSABT trees, D_initial = 200 um, seeds 1-4, layout "A_murray_random"
(seed 1 is the chosen tree). Each tree is a different random draw of the same
algorithm. All trees start and finish growing together (each on its own 0-1 clock).
Plotting only; trees.py is not changed.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from PIL import Image
from tqdm import tqdm

import trees
import tree_viz3d as tv
import tree_growth_gif as tg      # growth_times(); its ORDER setting is used too

# --- Settings ---
MODEL, D_INITIAL, LAYOUT = "KSABT", 200, "A_murray_random"
SEEDS = [1, 2, 3, 4]
tg.ORDER = "distance"     # "distance" (growth front from the root) or "algorithm"
N_GROW = 120              # frames while growing
N_HOLD = 40               # frames holding the finished trees (still turning)
FPS = 15
TUBE_SCALE = 3.0          # vessel radius drawn 3x, as in tree_viz3d.py
ELEV, AZIM_START, AZIM_TURN = 10, -60, 90   # camera: turns AZIM_TURN degrees over the GIF
PANEL_SIZE = 3.6          # inches per tree (100 px per inch)


def build(seed):
    tree = trees.VascularTree(seed=seed, model=MODEL, d_initial=D_INITIAL)
    tree.grow_tree()
    start, end = tv.layout_3d(tree, seed=seed, **tv.LAYOUTS[LAYOUT])
    t0, t1 = tg.growth_times(tree, start, end)
    pts = np.vstack([start, end])
    return dict(seed=seed, start=start, end=end, t0=t0, t1=t1, diam=tree.diameters,
                is_aa=tree.is_aa, lo=pts.min(0), hi=pts.max(0))


def draw(ax, T, clock, azim):
    """One tree at time `clock` (0-1)."""
    start, end, diam, is_aa = T["start"], T["end"], T["diam"], T["is_aa"]
    frac = np.clip((clock - T["t0"]) / np.maximum(T["t1"] - T["t0"], 1e-12), 0, 1)
    tip = start + frac[:, None] * (end - start)

    ax.cla()
    lo, hi = T["lo"], T["hi"]
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo, zoom=1.1)
    ax.view_init(elev=ELEV, azim=azim)
    ax.set_axis_off()

    el, az = np.radians(ELEV + 30), np.radians(azim - 30)
    light = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    base = np.array([0.70, 0.02, 0.02])
    faces, colors = [], []
    for i in np.where(~is_aa & (frac > 0))[0]:
        if np.linalg.norm(tip[i] - start[i]) < 1e-6:
            continue
        f, nrm = tv._tube_faces(start[i], tip[i], TUBE_SCALE * diam[i] / 2)
        shade = 0.35 + 0.65 * np.clip(nrm @ light, 0, 1)
        faces.append(f)
        colors.append(np.clip(base[None, :] * shade[:, None] + 0.25 * shade[:, None] ** 8, 0, 1))
    if faces:
        ax.add_collection3d(Poly3DCollection(np.concatenate(faces),
                                             facecolors=np.concatenate(colors), linewidths=0))
    grow_aa = is_aa & (frac > 0)
    if grow_aa.any():
        seg = np.stack([start[grow_aa], tip[grow_aa]], axis=1)
        ax.add_collection3d(Line3DCollection(seg, colors="darkgreen", linewidths=0.5))
    done_aa = is_aa & (frac >= 1)
    if done_aa.any():
        ax.scatter(*end[done_aa].T, color="darkgreen", s=1.5, linewidths=0, depthshade=True)
    return f"seed {T['seed']}"


def make_gif(filename="tree_growth_multi.gif"):
    sys.setrecursionlimit(100000)
    trees_ = [build(s) for s in SEEDS]
    for T in trees_:
        print(f"seed {T['seed']}")

    n = len(trees_)
    fig = plt.figure(figsize=(PANEL_SIZE * n, PANEL_SIZE + 0.5), dpi=100)
    axes = [fig.add_axes([i / n, 0.0, 1 / n, 0.84], projection="3d") for i in range(n)]
    labels = [fig.text((i + 0.5) / n, 0.86, "", fontsize=9, ha="center") for i in range(n)]

    n_frames = N_GROW + N_HOLD
    frames = []
    for k in tqdm(range(n_frames), desc="Frames"):
        clock = min(k / (N_GROW - 1), 1.0)
        azim = AZIM_START + AZIM_TURN * k / (n_frames - 1)
        for ax, lab, T in zip(axes, labels, trees_):
            lab.set_text(draw(ax, T, clock, azim))
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    plt.close(fig)

    picks = [frames[i] for i in np.linspace(N_GROW // 2, n_frames - 1, 8).astype(int)]
    sheet = Image.new("RGB", (picks[0].width, picks[0].height * len(picks)))
    for i, f in enumerate(picks):
        sheet.paste(f, (0, i * f.height))
    pal = sheet.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(filename, save_all=True, append_images=frames[1:],
                   duration=int(1000 / FPS), loop=0, optimize=True, disposal=1)
    print("Saved", filename)


if __name__ == "__main__":
    make_gif(*sys.argv[1:2])
