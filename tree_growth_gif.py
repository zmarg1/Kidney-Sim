"""GIF of the vascular tree growing, root first, in the 3D style of tree_viz3d.py.
 
Same tree and layout as the chosen picture: KSABT, D_initial = 200 um, seed 1,
layout "A_murray_random". Plotting only; trees.py is not changed.
 
Growth order (ORDER):
  "distance"  : a growth front moves out from the root along the vessels, so each
                vessel grows when the front reaches it (looks like a tree growing).
  "algorithm" : vessels appear in the order trees.py actually creates them
                (depth first: one branch is finished down to its arterioles before
                the next one starts), each vessel growing in turn.
Neither changes the final tree; they only choose the order in which it is drawn.
Arterioles (green) and their glomerulus dots appear as the front reaches them.
TRANSPARENT = True gives a see-through background for slides (title text is black).
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from PIL import Image
from tqdm import tqdm
 
import trees
import tree_viz3d as tv
 
# --- Tree and picture settings (the chosen tree) ---
MODEL, D_INITIAL, SEED, LAYOUT = "KSABT", 200, 1, "A_murray_random"
ORDER = "distance"        # "distance" or "algorithm" (see above)
N_GROW = 150              # frames while growing
N_HOLD = 40               # frames holding the finished tree (still turning)
FPS = 15
TUBE_SCALE = 3.0          # vessel radius drawn 3x, as in tree_viz3d.py
ELEV, AZIM_START, AZIM_TURN = 10, -60, 90   # camera: turns AZIM_TURN degrees over the GIF
TRANSPARENT = True        # transparent background (GIF allows only fully clear or solid pixels)
 
 
def growth_times(tree, start, end):
    """For every vessel, when it starts and finishes growing, on a 0-1 clock."""
    n = len(tree.vessels)
    length = np.linalg.norm(end - start, axis=1)
    if ORDER == "algorithm":
        cum = np.r_[0, np.cumsum(length)]                    # IDs are in creation order
        t0, t1 = cum[:-1], cum[1:]
    else:
        t0 = np.zeros(n)
        for v in tree.vessels:                              # parents have lower IDs
            if v.parent is not None:
                t0[v.ID] = t0[v.parent.ID] + length[v.parent.ID]
        t1 = t0 + length
    return t0 / t1.max(), t1 / t1.max()
 
 
def save_gif(frames, filename, palette_from):
    """Save RGBA frames as a GIF with one shared palette (small file, no colour flicker).
    With TRANSPARENT, nearly empty pixels (alpha < 40 of 255) become see-through."""
    picks = [frames[i] for i in np.linspace(min(palette_from), max(palette_from), 8).astype(int)]
    sheet = Image.fromarray(np.concatenate([f[..., :3] for f in picks], axis=0))
    n_col = 255 if TRANSPARENT else 128            # keep index 255 free for "transparent"
    pal = sheet.quantize(colors=n_col, method=Image.Quantize.MEDIANCUT)
    out = []
    for f in frames:
        q = Image.fromarray(f[..., :3]).quantize(palette=pal, dither=Image.Dither.NONE)
        if TRANSPARENT:
            idx = np.array(q)
            idx[f[..., 3] < 40] = 255
            q = Image.fromarray(idx, mode="P")
            q.putpalette(pal.getpalette()[:3 * 255] + [255, 255, 255])
        out.append(q)
    extra = dict(transparency=255, disposal=2, optimize=False) if TRANSPARENT else dict(optimize=True, disposal=1)
    out[0].save(filename, save_all=True, append_images=out[1:], duration=int(1000 / FPS), loop=0, **extra)
 
 
def make_gif(filename="tree_growth.gif"):
    sys.setrecursionlimit(100000)
    tree = trees.VascularTree(seed=SEED, model=MODEL, d_initial=D_INITIAL)
    tree.grow_tree()
    start, end = tv.layout_3d(tree, seed=SEED, **tv.LAYOUTS[LAYOUT])
    t0, t1 = growth_times(tree, start, end)
    diam, is_aa = tree.diameters, tree.is_aa
    print(f"{MODEL}, D_initial = {D_INITIAL} um, seed {SEED}: {len(diam)} vessels, "
          f"{is_aa.sum()} arterioles; order = {ORDER}")
 
    pts = np.vstack([start, end])
    lo, hi = pts.min(0), pts.max(0)
    base = np.array([0.70, 0.02, 0.02])
 
    fig = plt.figure(figsize=(6.4, 6.4), dpi=100)
    ax = fig.add_subplot(projection="3d")
    if TRANSPARENT:
        fig.patch.set_alpha(0)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    title = fig.text(0.04, 0.96, "", fontsize=12, weight="bold", va="top")
 
    n_frames = N_GROW + N_HOLD
    frames = []
    for k in tqdm(range(n_frames), desc="Frames"):
        clock = min(k / (N_GROW - 1), 1.0)
        azim = AZIM_START + AZIM_TURN * k / (n_frames - 1)
        frac = np.clip((clock - t0) / np.maximum(t1 - t0, 1e-12), 0, 1)
        tip = start + frac[:, None] * (end - start)
 
        ax.cla()
        if TRANSPARENT:
            ax.set_facecolor((1, 1, 1, 0))          # cla() resets the background
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(hi - lo, zoom=1.1)
        ax.view_init(elev=ELEV, azim=azim)
        ax.set_axis_off()
 
        # Vessels: shaded tubes up to their current tip; light follows the camera
        el, az = np.radians(ELEV + 30), np.radians(azim - 30)
        light = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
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
 
        # Arterioles: grow as thin green lines; dot once complete
        grow_aa = is_aa & (frac > 0)
        if grow_aa.any():
            seg = np.stack([start[grow_aa], tip[grow_aa]], axis=1)
            ax.add_collection3d(Line3DCollection(seg, colors="darkgreen", linewidths=0.7))
        done_aa = is_aa & (frac >= 1)
        if done_aa.any():
            ax.scatter(*end[done_aa].T, color="darkgreen", s=2, linewidths=0, depthshade=True)
 
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba()).copy())
    plt.close(fig)
 
    save_gif(frames, filename, palette_from=range(N_GROW // 2, n_frames))
    print("Saved", filename)
 
 
if __name__ == "__main__":
    make_gif(*sys.argv[1:2])
 