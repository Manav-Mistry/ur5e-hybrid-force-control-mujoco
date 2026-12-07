"""
Write letters (Z, S) on the table with hybrid force/motion control (same controller as hybrid_line.py).

Hybrid control needs only:
  * MOTION along the surface (t1, t2): the letter, as a time-parameterized path, and
  * FORCE along the normal (t3): f_d.
The letter is a list of STROKES, each made of straight lines and circular arcs. The pen stops at the end
of each stroke (still pressing) before starting the next, so a sharp corner (Z) never needs infinite
acceleration. A smooth curve (S) is a single stroke drawn without stopping.

The result is checked on a top view of the "paper": the ink (where the pen really touched) on top of the
intended letter, coloured by the contact force.

Usage:
    python hybrid_shapes.py --shape Z
    python hybrid_shapes.py --shape S
    python hybrid_shapes.py --shape S --rigid
    python hybrid_shapes.py --shape Z --view       # watch it, with the ink trail in the viewer

What works best (tested on the fast S, DRAW_SPEED = 0.05 m/s):
    python hybrid_shapes.py --shape S --spring-tip --hold-time 3
  * --spring-tip: friction makes the pen hop off the surface for 1-3 ms at high speed. That is too fast
    for any controller (raising --kfp or --wm made it WORSE), but a light spring-loaded tip follows it.
    
  * --hold-time 3: the tip spring is in series with the surface, so the force builds up more slowly;
    1s is not enough for f_d to settle before the stroke starts (springy plate mean 4.6 N -> 5.0 N).
  * Keep --kfp 0 and --kfi 0.002: larger force gains oscillate or bounce off the rigid table.
  * Without the spring tip, the only other fixes are writing slower or pressing harder (--fd 8 to 10).
"""

import numpy as np

import hybrid_line as hl
from compliance_line import HERE, min_jerk, kf_label

# ==========================================================================================
# ||                         USER PARAMETERS (what you specify)                           ||
# ||  The letter (motion along the surface) + how fast to write it. The force f_d and all ||
# ||  controller gains are the ones in hybrid_line.py (same command-line flags).          ||
# ==========================================================================================
LETTER_HEIGHT = 0.10      # [m]
LETTER_WIDTH = 0.08       # [m] (Z only; the S width follows from its two circles)
LETTER_CENTER = (0.0, 0.0)  # letter centre on the paper, relative to the nominal table point [m]
DRAW_SPEED = 0.05         # average pen speed along a stroke [m/s] (peak = 1.875 x this, min-jerk)
STROKE_PAUSE = 0.5        # pen stops, still pressing, between strokes [s]
INK_THRESHOLD = 0.5       # contact force that leaves ink [N] (for the plot)
# ==========================================================================================
# ||                               END OF USER PARAMETERS                                  ||
# ==========================================================================================


# ---- Path primitives on the "paper": u = right, v = up, as seen from the robot (u = world x, v = world y).
# Each primitive is (length, point(s)) with s = arc length from its start, 0 <= s <= length.
def line(p0, p1):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = np.linalg.norm(p1 - p0)
    return L, lambda s: p0 + (s / L) * (p1 - p0)


def arc(center, r, a0_deg, a1_deg):
    """Circular arc from angle a0 to a1 (degrees, counter-clockwise if a1 > a0, clockwise otherwise)."""
    c, a0, a1 = np.asarray(center, float), np.radians(a0_deg), np.radians(a1_deg)
    sign = np.sign(a1 - a0)
    return r * abs(a1 - a0), lambda s: c + r * np.array([np.cos(a0 + sign * s / r), np.sin(a0 + sign * s / r)])


def letter(name, w=LETTER_WIDTH, h=LETTER_HEIGHT):
    """Strokes of a letter, centred at (0, 0). A stroke = list of primitives drawn without stopping."""
    if name == "Z":
        tl, tr, bl, br = (-w / 2, h / 2), (w / 2, h / 2), (-w / 2, -h / 2), (w / 2, -h / 2)
        return [[line(tl, tr)], [line(tr, bl)], [line(bl, br)]]          # 3 strokes: stop at both corners
    if name == "S":
        r = h / 4                                                         # two stacked circles
        return [[arc((0, r), r, 30, 270),                                 # top: counter-clockwise to the middle
                 arc((0, -r), r, 90, -150)]]                              # bottom: clockwise (same tangent)
    raise ValueError(f"unknown letter {name!r}")


def make_path(strokes, speed=DRAW_SPEED, pause=STROKE_PAUSE, center=LETTER_CENTER):
    """Turn strokes into path(tau) -> [t1, t2] (task coords) for the controller, and its total time.
    Each stroke is followed with a min-jerk profile along its arc length: it starts and ends at rest."""
    timeline, t = [], 0.0                        # (start time, duration, stroke primitives, stroke length)
    for prims in strokes:
        L = sum(length for length, _ in prims)
        timeline.append((t, L / speed, prims, L))
        t += L / speed + pause
    total = t - pause

    def point_on_stroke(prims, s):
        for length, point in prims:
            if s <= length:
                return point(s)
            s -= length
        return prims[-1][1](prims[-1][0])        # past the end: last point

    def path(tau):
        tau = np.clip(tau, 0.0, total)
        for t0, T, prims, L in reversed(timeline):
            if tau >= t0:                        # inside this stroke, or in the pause after it
                u, v = point_on_stroke(prims, min_jerk((tau - t0) / T) * L) + np.asarray(center)
                return np.array([u, -v])         # paper (u, v) -> task (t1, t2): t1 = x = u, t2 = -y = -v
        raise AssertionError

    return path, total


def to_world_xy(x_t):
    """Task coords (t1, t2, ...) -> world (x, y) on the table, for the top-view plot."""
    R_t, o_t = hl.task_frame(None, 0.0)
    return (o_t + (R_t @ np.column_stack([x_t[:, 0], x_t[:, 1], np.zeros(len(x_t))]).T).T)[:, :2]


def shape_errors(ink_xy, planned_xy):
    """For each inked point, the distance to the nearest point of the intended letter [m]."""
    d = [np.min(np.linalg.norm(planned_xy - p, axis=1)) for p in ink_xy]
    return np.array(d)


def plot(log, path, total, args, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    t = log["t"]
    drawing = np.isin(log["phase"], [hl.PHASES.index(p) for p in hl.HYBRID_PHASES])
    ink = drawing & (log["f_contact"] > INK_THRESHOLD)
    planned = to_world_xy(np.array([path(tau) for tau in np.linspace(0, total, 2000)]))
    tip = to_world_xy(log["x_e_t"])

    fig = plt.figure(figsize=(12, 6.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1])
    ax_p = fig.add_subplot(gs[:, 0])
    ax_f = fig.add_subplot(gs[0, 1])
    ax_e = fig.add_subplot(gs[1, 1], sharex=ax_f)

    # ---- Paper (top view): intended letter vs. ink, ink coloured by contact force ----
    ax_p.plot(planned[:, 0] * 100, planned[:, 1] * 100, color="0.6", ls="--", lw=1, label="intended letter")
    segs, cols = [], []
    idx = np.flatnonzero(ink)
    for i, j in zip(idx[:-1], idx[1:]):
        if j == i + 1:                           # only join consecutive inked samples (gaps = no ink)
            segs.append([tip[i] * 100, tip[j] * 100])
            cols.append(log["f_contact"][j])
    lc = LineCollection(segs, cmap=plt.get_cmap("Blues"), lw=2.5)
    lc.set_array(np.array(cols))
    lc.set_clim(0, 2 * args.fd)
    ax_p.add_collection(lc)
    fig.colorbar(lc, ax=ax_p, shrink=0.7, label="contact force [N]")
    ax_p.plot(*planned[0] * 100, "o", color="0.3", ms=6, label="start")
    ax_p.set_aspect("equal")
    ax_p.margins(0.15)
    ax_p.set_xlabel("world x [cm]")
    ax_p.set_ylabel("world y [cm]  (away from robot)")
    ax_p.set_title("paper, top view (ink = contact force > %.1f N)" % INK_THRESHOLD, fontsize=10)
    ax_p.plot([], [], color=plt.get_cmap("Blues")(0.7), lw=2.5, label="ink (actual pen trace)")
    ax_p.legend(loc="lower right", fontsize=8)
    ax_p.grid(color="0.92")

    # ---- Normal force vs. time ----
    ax_f.plot(t, log["f_contact"], lw=0.8, label="contact force (solver)")
    ax_f.axhline(args.fd, color="r", ls=":", label="f_d")
    ax_f.set_ylabel("normal force [N]")
    ax_f.legend(loc="upper left", fontsize=8)
    ax_f.grid(color="0.92")

    # ---- Tracking error on the surface vs. time ----
    err = np.where(drawing, np.linalg.norm(log["x_plan_t"][:, :2] - log["x_e_t"][:, :2], axis=1), np.nan)
    ax_e.plot(t, err * 1000, lw=0.8)
    ax_e.set_ylabel("tracking error on surface [mm]")
    ax_e.set_xlabel("time [s]")
    ax_e.grid(color="0.92")
    for a in (ax_f, ax_e):
        a.axvspan(t[drawing][0], t[drawing][-1], color="tab:orange", alpha=0.08)

    fig.suptitle(f"Hybrid force/motion control: letter {args.shape}, f_d = {args.fd:.1f} N, "
                 f"K_f = {kf_label(args)}, avg speed {DRAW_SPEED*100:.1f} cm/s, {hl.tip_label(args)}")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"Saved plot -> {out}")


if __name__ == "__main__":
    ap = hl.make_parser(description=__doc__, plot_default="")
    ap.add_argument("--shape", choices=["Z", "S"], default="Z", help="letter to write")
    args = ap.parse_args()
    out = HERE / (args.plot or f"hybrid_{args.shape}.png")
    args.plot = ""                                # hybrid_line's own (straight-line) plot is not used here

    path, total = make_path(letter(args.shape))
    print(f"Letter {args.shape}: {len(letter(args.shape))} stroke(s), drawing time {total:.1f} s")
    log = hl.run(args, path=path, path_time=total)

    # Shape check: how far is the ink from the intended letter (independent of timing)?
    drawing = np.isin(log["phase"], [hl.PHASES.index(p) for p in hl.HYBRID_PHASES])
    ink = drawing & (log["f_contact"] > INK_THRESHOLD)
    planned = to_world_xy(np.array([path(tau) for tau in np.linspace(0, total, 4000)]))
    d = shape_errors(to_world_xy(log["x_e_t"][ink][::10]), planned)
    print(f"Shape: ink covers {ink.sum() / drawing.sum():.1%} of the drawing time;  distance of ink from the "
          f"intended letter: mean {d.mean()*1000:.3f} mm,  max {d.max()*1000:.3f} mm")
    plot(log, path, total, args, out)
