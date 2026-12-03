"""Looping GIF of the TGF rhythm in one nephron, drawn on the original Fig 6 of
Postnov et al. 2016 (PLOS Comput Biol 12:e1004922, CC BY 4.0).

Shown, in the order the feedback loop runs:
  proximal tubule     colour = tubular pressure Pt (what experiments record,
                      e.g. Holstein-Rathlou 1987)
  loop of Henle       ONE travelling flow signal. The model's delay chain (Eqs 11-13)
                      has the inflow F_hen at the entrance and stages X1, X2, X3 at
                      1/3, 2/3 and the end (macula densa). Colour along the loop is
                      interpolated between these 4 values by position, so the signal
                      is seen moving down the loop (X0 = F_hen * T / 3, the steady-state
                      value of X1, puts the inflow on the same scale as the stages).
  macula densa        colour (green) = TGF activation Psi (Eq 24): the "tighten" signal
  afferent arteriole  redrawn as a tube whose width follows radius r; changes
                      from r = 1 are exaggerated by RADIUS_EXAGGERATION for visibility
Everything else stays as in the figure. Steady arterial pressure; the GIF holds a
whole number of TGF cycles so it repeats without a jump.
The model is lumped: the whole proximal tubule has ONE pressure, so it changes colour
all at once. Plotting only; the model is not changed. Settings are set explicitly below.

Needs fig6.png: the Fig 6 image from the PDF, e.g.
    pdfimages -f 10 -l 10 -png postnov.pdf f6   ->  f6-000.png (1533 x 867 px)
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
from tqdm import tqdm

import nephron as n

# --- Model settings, set explicitly (the paper's nephron) ---
n.MYO_STRENGTH = 0.0      # myogenic response off, as in Postnov et al. 2016
n.ARTERIAL_SHARE = 0.0

PA = 12.0                 # kPa (90 mmHg): inside the oscillation window (11.6-13.0)
T_SETTLE = 300.0          # s, run before the shown part, so start-up is gone
N_CYCLES = 1              # whole TGF cycles in the GIF
DT_FRAME = 0.1            # model seconds per frame
FPS = 20
KPA_TO_MMHG = 7.50062
RADIUS_EXAGGERATION = 2.0  # arteriole width changes drawn 2x (r = 1.4 is drawn as 1.8); 1 = true scale

# --- Afferent arteriole in Fig 6 (pixels of the 1533 x 867 image, measured) ---
AFF_PATH = [(1068, 336), (1071, 345), (1088, 370), (1106, 395), (1121, 420), (1128, 445), (1134, 465)]
AFF_HALF_WIDTH = (8.0, 6.5)       # px at r = 1, at the start and end of AFF_PATH
PROX_SEEDS = [(1370, 250), (1060, 200), (1370, 480), (500, 345)]   # parts of the proximal tubule
MACULA_XY, MACULA_R = (1124, 381), 11   # marker disk on the macula densa (px)
PROX_GREEN_SEED = (500, 345)      # this part also holds the loop of Henle; only y < 330 is proximal


def run_model():
    """Steady Pa; returns exactly N_CYCLES cycles, starting when the proximal tubule is
    fullest (peak of Pt: the trigger of the feedback) and ending at the N-th next peak."""
    t_end = T_SETTLE + (N_CYCLES + 2) * 60
    sol = solve_ivp(n.nephron_rhs, (0, t_end), n.INITIAL_STATE, args=(PA,),
                    max_step=0.5, rtol=1e-7, atol=1e-9, dense_output=True)
    tf = np.arange(T_SETTLE, t_end, 0.1)
    ptf = sol.sol(tf)[0]
    peaks, _ = find_peaks(ptf, prominence=0.5 * (ptf.max() - ptf.min()))   # tubule fullest
    t0, t1 = tf[peaks[0]], tf[peaks[N_CYCLES]]
    period = (t1 - t0) / N_CYCLES
    n_frames = int(round((t1 - t0) / DT_FRAME))
    t = t0 + np.arange(n_frames) * (t1 - t0) / n_frames          # t1 left out: it equals t0
    y = sol.sol(t)
    X0 = n.henle_flow(y[0]) * n.T_DELAY / 3                     # inflow, on the X scale
    return dict(t=t - t0, Pt=y[0], r=y[1], X=np.vstack([X0, y[3:6]]),
                psi=n.tgf_activation(y[5]), period=period)


def polyline_distance(shape, pts, n_pts=400):
    """Distance of every pixel to a polyline, and the position (0-1) of the nearest point on it."""
    H, W = shape
    pts = np.asarray(pts, float)
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    s = np.linspace(0, L[-1], n_pts)
    xi = np.round(np.interp(s, L, pts[:, 0])).astype(int)
    yi = np.round(np.interp(s, L, pts[:, 1])).astype(int)
    free = np.ones((H, W), bool); free[yi, xi] = False
    d, (iy, ix) = ndi.distance_transform_edt(free, return_indices=True)
    pos = np.zeros((H, W)); pos[yi, xi] = s / L[-1]
    return d, pos[iy, ix]


def path_position(mask, entrance):
    """Distance along the tube from the entrance pixels, scaled to 0-1 (Dijkstra on pixels)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    H, W = mask.shape
    idx = -np.ones((H, W), int)
    ys, xs = np.nonzero(mask)
    idx[ys, xs] = np.arange(len(ys))
    rows, cols, wts = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y2, x2 = ys + dy, xs + dx
        ok = (y2 < H) & (x2 >= 0) & (x2 < W)
        ok[ok] &= mask[y2[ok], x2[ok]]
        rows.append(idx[ys[ok], xs[ok]]); cols.append(idx[y2[ok], x2[ok]])
        wts.append(np.full(ok.sum(), np.hypot(dy, dx)))
    g = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(len(ys), len(ys)))
    start = idx[entrance & mask]
    dist = dijkstra(g, directed=False, indices=start, min_only=True)
    pos = np.zeros((H, W))
    pos[ys, xs] = dist / dist[np.isfinite(dist)].max()
    return pos


def find_parts(img):
    H, W, _ = img.shape
    yy, xx = np.mgrid[0:H, 0:W]
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    gray = img.mean(2)
    lav = (B - G > 6) & (R > 200) & (B > 225)              # the light-purple tube fill
    lab, _ = ndi.label(lav)
    _, (ny, nx) = ndi.distance_transform_edt(lab == 0, return_indices=True)

    def comp(x, y):                                         # tube component nearest to a seed
        return lab == lab[ny[y, x], nx[y, x]]

    prox = np.zeros((H, W), bool)
    for seed in PROX_SEEDS:
        part = comp(*seed)
        if seed == PROX_GREEN_SEED:
            part &= yy < 330
        prox |= part

    # Loop of Henle: position along it (0 at the entrance, 1 at the macula densa),
    # from the shortest path inside the tube
    loop = comp(*PROX_GREEN_SEED) & (yy >= 330)
    loop_pos = path_position(loop, entrance=loop & (yy <= 332))
    macula = comp(1118, 385)                            # small patch where X3 meets the arteriole
    dm = np.hypot(xx - MACULA_XY[0], yy - MACULA_XY[1])
    mac_disk, mac_rim = dm <= MACULA_R, (dm > MACULA_R) & (dm <= MACULA_R + 2.5)

    # Afferent arteriole: dark pixels along its path; filled in from neighbours, then redrawn
    d_aff, s_aff = polyline_distance((H, W), AFF_PATH)
    aff = (d_aff < 15) & (gray < 215) & (yy >= 334) & (yy <= 462)
    _, (iy, ix) = ndi.distance_transform_edt(aff, return_indices=True)
    base = img[iy, ix].copy()
    return dict(base=base, prox=prox, loop=loop, loop_pos=loop_pos, macula=macula, mac_disk=mac_disk,
                mac_rim=mac_rim, d_aff=d_aff, s_aff=s_aff)


def make_gif(fig6_png="fig6.png", filename="fig6_tgf_rhythm.gif"):
    print(f"Settings: MYO_STRENGTH={n.MYO_STRENGTH}, ARTERIAL_SHARE={n.ARTERIAL_SHARE}, "
          f"T_DELAY={n.T_DELAY}, Pa={PA} kPa")
    d = run_model()
    t = d["t"]
    print(f"TGF period {d['period']:.1f} s; {len(t)} frames ({len(t) / FPS:.1f} s per loop)")

    img = np.array(Image.open(fig6_png).convert("RGB")).astype(float)
    P = find_parts(img)
    pt_lo, pt_hi = d["Pt"].min(), d["Pt"].max()
    x_lo, x_hi = d["X"].min(), d["X"].max()
    loop_pos = P["loop_pos"][P["loop"]]
    psi_lo, psi_hi = d["psi"].min(), d["psi"].max()
    half_w0 = np.interp(P["s_aff"], [0, 1], AFF_HALF_WIDTH)
    on_path = (P["s_aff"] > 0) & (P["s_aff"] < 0.995)

    def picture(k):
        out = P["base"].copy()
        v = (d["Pt"][k] - pt_lo) / (pt_hi - pt_lo)
        out[P["prox"]] = np.array(plt.cm.Blues(0.2 + 0.7 * v)[:3]) * 255
        # signal along the loop: interpolate entrance, X1, X2, X3 by position
        sig = np.interp(loop_pos, [0, 1 / 3, 2 / 3, 1], d["X"][:, k])
        vx = (sig - x_lo) / (x_hi - x_lo)
        out[P["loop"]] = plt.cm.Purples(0.15 + 0.75 * vx)[:, :3] * 255
        vp = (d["psi"][k] - psi_lo) / (psi_hi - psi_lo)
        mac = np.array(plt.cm.Greens(0.15 + 0.6 * vp)[:3]) * 255
        out[P["macula"]] = mac
        hw = half_w0 * (1 + RADIUS_EXAGGERATION * (d["r"][k] - 1))
        tube = (P["d_aff"] <= hw) & on_path
        out[tube] = (176, 0, 0)
        out[tube & (P["d_aff"] > hw - 2.0)] = (25, 25, 25)
        out[P["mac_rim"]] = (25, 25, 25)                    # marker disk, drawn last so the arteriole does not hide it
        out[P["mac_disk"]] = mac
        return out.astype(np.uint8)

    fig = plt.figure(figsize=(9.6, 5.4), dpi=100)            # 960 x 540 px (16:9)
    ax = fig.add_axes([0.0, 0.13, 1.0, 0.77]); ax.axis("off")
    im_artist = ax.imshow(picture(0))
    fig.text(0.02, 0.965, f"TGF Cycle",
             fontsize=13, weight="bold", va="top")
    fig.text(0.02, 0.115, "1  Blue: proximal tubule pressure.   2  Purple: flow signal travelling through the "
             "loop of Henle.\n3  Green: TGF signal at the macula densa.   "
             "4  Red tube width: afferent arteriole radius.", fontsize=8.5, color="0.2", va="top")
    fig.text(0.02, 0.015, "Figure: Postnov et al. 2016, Fig 6 Adapted "
             f"TGF cycle in a nephron (Arterial Pressure (Pa) = {PA * KPA_TO_MMHG:.0f} mmHg).", fontsize=7, color="0.5")


    frames = []
    for k in tqdm(range(len(t)), desc="Frames"):
        im_artist.set_data(picture(k))
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    plt.close(fig)

    # One shared palette keeps the file small and stops colours flickering
    picks = [frames[i] for i in np.linspace(0, len(frames) - 1, 16).astype(int)]
    sheet = Image.new("RGB", (picks[0].width, picks[0].height * len(picks)))
    for i, f in enumerate(picks):
        sheet.paste(f, (0, i * f.height))
    pal = sheet.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(filename, save_all=True, append_images=frames[1:], duration=int(1000 / FPS),
                   loop=0, optimize=True, disposal=1)
    print("Saved", filename)


if __name__ == "__main__":
    make_gif(*sys.argv[1:3])
