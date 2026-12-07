"""
Hybrid force/motion control (Villani, "Force Control", Chapter 4) on a UR5e drawing a 30 cm line.

Force-control the surface normal (t3), motion-control everything else (t1, t2 and orientation).
Same scenes as compliance_line.py / admittance_line.py.

Every control step:
  0. Task frame: R_t (columns t1, t2, t3; t3 = surface normal pointing INTO the surface), o_t on the surface.
  1. Selection: S = diag(0,0,1) in hybrid phases (t3 force-controlled), S = 0 in pure motion phases.
  2. Sensing: q, qdot, tip p_e, pdot_e; wrist F/T force f (world, tared, force ON the surface); f_t = R_t^T f.
  3. Force loop along t3 (PI in rate form):  zdot_c = k_fp d(df)/dt + k_fi df,  df = f_d - f_t[2]
  4. Reference in task coords:  x_ref = (I-S) x_plan + S [0, 0, z_c]
  5. Inner motion loop + inverse dynamics (Eq. 3.17):
         a_t = a_ref + K_Dm (v_ref - v_e,t) + K_Pm (x_ref - x_e,t);   a_p = R_t a_t
         qddot_cmd = J^-1 ([a_p; a_o] - Jdot qdot);   tau = M qddot_cmd + bias + J^T [f; 0]
  6. Phases: move -> approach (guarded move until contact) -> hold -> draw -> hold -> lift.

Usage:
    python hybrid_line.py                          # springy plate
    python hybrid_line.py --rigid                  # rigid wooden table
    python hybrid_line.py --surface-offset 0.005   # table 5 mm higher than the controller thinks
    python hybrid_line.py --fd 8                   # different desired force
"""

import argparse
import time

import mujoco
import numpy as np

from compliance_line import HERE, SCENE, SCENE_RIGID, orientation_error, min_jerk, kf_label
from admittance_line import dls_solve, contact_normal_force, reference_derivatives

# ==========================================================================================
# ||                         USER PARAMETERS (what you specify)                           ||
# ||                                                                                      ||
# ||  Hybrid control = you give MOTION along t1, t2 and FORCE along t3 (surface normal).  ||
# ||  Every value here is a default. [--flag] = can also be set on the command line.      ||
# ==========================================================================================

# ---------- A. WORLD MODEL: what the planner believes (may be wrong!) ---------------------
TABLE_TOP_NOMINAL = np.array([0.0, 0.45, 0.20])   # nominal point on the table top [m], world
                                                   # (the real table may differ: --surface-offset)

# ---------- B. MOTION along t1, t2: what to draw (task coordinates, metres) ---------------
LINE_START_T1 = -0.15     # line start along t1 [m]
LINE_END_T1 = 0.15        # line end along t1 [m]
LINE_T2 = 0.0             # line position along t2 [m]
LINE_TIME = 30.0          # [--line-time]  duration of the min-jerk stroke A -> B [s]

# ---------- C. FORCE along t3: how hard to press -------------------------------------------
F_D = 5.0                 # [--fd]  desired normal force f_d [N]

# ---------- D. TOUCHDOWN: guarded move (find the surface by force, not by its height) ------
HOVER = 0.03              # hover height above the NOMINAL table before descending [m]
MOVE_TIME = 3.0           # [--move-time]  start pose -> hover point [s]
MOVE_SETTLE = 0.5         # wait at the hover point before descending [s]
APPROACH_SPEED = 0.01     # [--approach-speed]  descent speed along t3 [m/s]
TOUCH_THRESHOLD = 0.5     # [--touch-threshold]  normal force that means "contact" [N]
MAX_SEARCH = 0.06         # [--max-search]  give up if no contact after this descent [m]
HOLD_TIME = 1.0           # [--hold-time]  hybrid hold before and after the stroke [s]

# ---------- E. LIFT-OFF: pure motion control after drawing -----------------------------------
LIFT_HEIGHT = 0.05        # lift to this height above the NOMINAL table [m]
LIFT_TIME = 2.0           # duration of the min-jerk lift [s]
LIFT_SETTLE = 1.0         # wait at the top before finishing [s]

# ---------- F. CONTROLLER GAINS -----------------------------------------------------------------
K_FP = 0.0                # [--kfp]  force loop P gain [m/N]   (>= 1e-4 bounces off --rigid)
K_FI = 0.002              # [--kfi]  force loop I gain [m/(N s)] (0.01 oscillates on --rigid)
MAX_ZDOT_C = 0.02         # [--max-speed]  speed limit on z_c, also the anti-windup [m/s]
W_M = 60.0                # [--wm]  inner motion loop bandwidth [rad/s] (K_Pm = w^2, K_Dm = 2w)

# ---------- G. OPTIONAL HARDWARE: spring-loaded pen tip [--spring-tip] ----------------------------
# A light tip on a spring inside the pen. It follows millisecond bumps (friction hops) that no
# controller can react to. The controller does NOT know about it (it measures the rigid pen body).
SPRING_TIP_K = 1000.0     # spring stiffness [N/m]  (5 N -> 5 mm compression)
SPRING_TIP_DAMPING = 2.2  # [N s/m]  (damping ratio ~0.5 with the 5 g tip)
SPRING_TIP_MASS = 0.005   # moving tip mass [kg]
SPRING_TIP_TRAVEL = 0.01  # spring travel, each way [m]

# ==========================================================================================
# ||                               END OF USER PARAMETERS                                  ||
# ==========================================================================================

PHASES = ["move", "approach", "hold", "draw", "hold2", "lift", "done"]
HYBRID_PHASES = {"hold", "draw", "hold2"}     # phases where t3 is force-controlled


# ---- 0. Task frame (replace this function for a curved surface) ----
def task_frame(p_e, t):
    """Flat table. Columns of R_t: t1 = world x (drawing direction), t2 = world -y,
    t3 = world -z (normal INTO the surface). t2 = -y (not +y) keeps R_t a proper rotation (det = +1)."""
    R_t = np.column_stack([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    return R_t, TABLE_TOP_NOMINAL


def add_spring_tip(spec):
    """Hardware option (--spring-tip): move the pen's contact sphere onto a light body that slides along
    the pen axis on a spring. The 'pen_tip' SITE (what the controller measures) stays on the rigid pen."""
    old = spec.geom("pen_tip")
    sphere = dict(type=old.type, size=old.size.copy(), pos=old.pos.copy(), rgba=old.rgba.copy(),
                  condim=old.condim, solref=old.solref.copy(), priority=old.priority)
    spec.delete(old)
    tip = spec.body("pen").add_body(name="pen_tip_body")
    tip.add_joint(name="pen_spring", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1],   # pen axis
                  stiffness=SPRING_TIP_K, damping=SPRING_TIP_DAMPING,
                  limited=mujoco.mjtLimited.mjLIMITED_TRUE, range=[-SPRING_TIP_TRAVEL, SPRING_TIP_TRAVEL])
    tip.explicitinertial = True
    tip.mass, tip.ipos, tip.inertia = SPRING_TIP_MASS, sphere["pos"], [1e-7, 1e-7, 1e-7]
    tip.add_geom(name="pen_tip", **sphere)


def tip_label(args):
    return f"spring tip ({SPRING_TIP_K:.0f} N/m)" if args.spring_tip else "rigid tip"


def straight_line(line_time):
    """Default drawing path: the line of section B. Returns path(tau) -> [t1, t2] (task coords, metres)."""
    A, B = np.array([LINE_START_T1, LINE_T2]), np.array([LINE_END_T1, LINE_T2])
    return lambda tau: A + min_jerk(tau / line_time) * (B - A)


def run(args, path=None, path_time=None):
    """Run the hybrid controller. path(tau) -> [t1, t2] is the planned pen position on the surface
    (task coords) for tau in [0, path_time]; t3 is always force-controlled while drawing.
    Default: the straight line of section B, drawn in args.line_time seconds. Returns the log."""
    if path is None:
        path, path_time = straight_line(args.line_time), args.line_time
    spec = mujoco.MjSpec.from_file(str(SCENE_RIGID if args.rigid else SCENE))
    if args.spring_tip:
        add_spring_tip(spec)                                   # optional hardware change
    model = spec.compile()
    data = mujoco.MjData(model)
    dt = model.opt.timestep

    # Environment (unknown to the controller): stiffness K_f and the surface offset.
    spring_j = model.joint("surface_spring")
    if not args.rigid:
        model.jnt_stiffness[spring_j.id] = args.kf
    surface = model.body("surface").id
    real_top = model.body_pos[surface][2] + model.geom("surface").size[2]
    assert abs(real_top - TABLE_TOP_NOMINAL[2]) < 1e-9, "scene changed: update TABLE_TOP_NOMINAL"
    model.body_pos[surface][2] += args.surface_offset          # move the table, don't tell the controller

    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    site = model.site("pen_tip").id
    site_body = model.site_bodyid[site]
    ft_site = model.site("attachment_site").id
    arm = slice(0, 6)

    # F/T sensor tare (hold still in free space), as in admittance_line.py
    data.ctrl[:] = data.qfrc_bias[arm]
    mujoco.mj_forward(model, data)
    tare = data.site_xmat[ft_site].reshape(3, 3) @ data.sensor("wrist_force").data

    # Desired orientation: keep the pen's pose relative to the task frame it starts with (pen along t3)
    R_t0, o_t0 = task_frame(data.site_xpos[site], 0.0)
    R_rel = R_t0.T @ data.site_xmat[site].reshape(3, 3)

    # --- Gains ---
    K_Pm, K_Dm = args.wm**2, 2 * args.wm                 # inner loop [1/s^2], [1/s]
    k_fp, k_fi = args.kfp, args.kfi                       # force loop [m/N], [m/(N s)]
    I3 = np.eye(3)
    S_hybrid = np.diag([0.0, 0.0, 1.0])

    # --- Phase state (event driven) ---
    phase = "move"
    t_phase = 0.0                                         # time the current phase started
    x_start_t = R_t0.T @ (data.site_xpos[site] - o_t0)    # tip in task coords at t = 0
    x_hover_t = np.array([*path(0.0), -HOVER])            # hover above the start of the path
    x_from_t = x_start_t.copy()                           # start point of the current motion segment
    z_c, df_prev = 0.0, 0.0                               # force-loop memory (set at touchdown)
    t_touch = None

    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    jdp, jdr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    M_full = np.zeros((model.nv, model.nv))
    log = {k: [] for k in ["t", "phase", "x_e_t", "x_plan_t", "z_c", "f_n", "f_contact"]}
    trail = []                                            # ink trail for the viewer

    viewer = None
    if args.view:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(model, data)

    step = 0
    while phase != "done" and data.time < args.max_time:
        mujoco.mj_step1(model, data)
        t = data.time
        tau_p = t - t_phase                                   # time inside the current phase

        # ---- 0. Task frame ----
        R_t, o_t = task_frame(data.site_xpos[site], t)

        # ---- 2. Sensing (world -> task coordinates) ----
        qd = data.qvel[arm]
        p_e = data.site_xpos[site].copy()
        R = data.site_xmat[site].reshape(3, 3)
        mujoco.mj_jacSite(model, data, jacp, jacr, site)
        J = np.vstack([jacp[:, arm], jacr[:, arm]])
        x_e_t = R_t.T @ (p_e - o_t)
        v_e_t = R_t.T @ (jacp[:, arm] @ qd)
        w_e = jacr[:, arm] @ qd
        f = data.site_xmat[ft_site].reshape(3, 3) @ data.sensor("wrist_force").data - tare
        f_t = R_t.T @ f                                       # f_t[2] > 0: pen presses on the surface

        # ---- 6. Phases: planned motion x_plan (task coords) and phase switching ----
        # Each phase defines plan(tau): planned position in task coords vs. time inside the phase.
        if phase == "move":                                   # go to the hover point above the path start
            plan = lambda tau: x_from_t + min_jerk(tau / args.move_time) * (x_hover_t - x_from_t)
            if tau_p > args.move_time + MOVE_SETTLE:
                phase, t_phase = "approach", t
        elif phase == "approach":                             # guarded move: descend along t3 until contact
            plan = lambda tau: x_hover_t + np.array([0.0, 0.0, args.approach_speed * tau])
            if f_t[2] > args.touch_threshold:
                # Bumpless transfer: z_c starts at the tip, the integral starts at 0,
                # and df_prev = df so the derivative term gives no kick at the switch.
                phase, t_phase, t_touch = "hold", t, t
                z_c = x_e_t[2]
                df_prev = args.fd - f_t[2]
                x_from_t = x_e_t.copy()
            elif tau_p * args.approach_speed > args.max_search:
                raise RuntimeError("no contact found within --max-search: is there a surface?")
        elif phase in HYBRID_PHASES:                          # t1, t2: hold at start, follow path, hold at end
            if phase == "hold":
                plan = lambda tau: np.array([*path(0.0), 0.0])
                if tau_p > args.hold_time:
                    phase, t_phase = "draw", t
            elif phase == "draw":
                plan = lambda tau: np.array([*path(tau), 0.0])
                if tau_p > path_time:
                    phase, t_phase = "hold2", t
            else:                                             # hold2
                plan = lambda tau: np.array([*path(path_time), 0.0])
                if tau_p > args.hold_time:
                    phase, t_phase = "lift", t
                    x_from_t = x_e_t.copy()                   # bumpless back to motion control
        else:                                                 # lift: pure motion, back up along -t3
            x_to = np.array([x_from_t[0], x_from_t[1], -LIFT_HEIGHT])
            plan = lambda tau: x_from_t + min_jerk(tau / LIFT_TIME) * (x_to - x_from_t)
            if tau_p > LIFT_TIME + LIFT_SETTLE:
                phase = "done"
        # (t3 of the plan is ignored in hybrid phases: S picks z_c there)
        x_plan, v_plan, a_plan = reference_derivatives(plan, tau_p)

        # ---- 1. Selection matrix ----
        S = S_hybrid if phase in HYBRID_PHASES else np.zeros((3, 3))

        # ---- 3. Force loop along t3 (rate form; clipping zdot_c is the anti-windup) ----
        zd_c = 0.0
        if S[2, 2] == 1.0:
            df = args.fd - f_t[2]
            zd_c = k_fp * (df - df_prev) / dt + k_fi * df
            zd_c = np.clip(zd_c, -args.max_speed, args.max_speed)
            z_c += zd_c * dt
            df_prev = df

        # ---- 4. Combined reference in task coordinates ----
        x_ref = (I3 - S) @ x_plan + S @ np.array([0.0, 0.0, z_c])
        v_ref = (I3 - S) @ v_plan + S @ np.array([0.0, 0.0, zd_c])
        a_ref = (I3 - S) @ a_plan                             # force direction: acceleration 0

        # ---- 5. Inner motion loop (task frame) + inverse dynamics (Eq. 3.17) ----
        a_t = a_ref + K_Dm * (v_ref - v_e_t) + K_Pm * (x_ref - x_e_t)
        a_p = R_t @ a_t
        a_o = K_Pm * orientation_error(R, R_t @ R_rel) - K_Dm * w_e
        mujoco.mj_jacDot(model, data, jdp, jdr, p_e, site_body)
        Jdot_qd = np.vstack([jdp[:, arm], jdr[:, arm]]) @ qd
        qdd_cmd = dls_solve(J, np.concatenate([a_p, a_o]) - Jdot_qd)
        mujoco.mj_fullM(model, data, M_full)
        data.ctrl[:] = M_full[arm, arm] @ qdd_cmd + data.qfrc_bias[arm] + J.T @ np.concatenate([f, np.zeros(3)])

        mujoco.mj_step2(model, data)

        # ---- Logging (evaluation only) ----
        log["t"].append(t)
        log["phase"].append(PHASES.index(phase))
        log["x_e_t"].append(x_e_t)
        log["x_plan_t"].append(x_plan)
        log["z_c"].append(z_c if S[2, 2] else np.nan)
        log["f_n"].append(f_t[2])
        log["f_contact"].append(contact_normal_force(model, data))

        if viewer is not None:
            if not viewer.is_running():
                break
            if step % 20 == 0:                                # ink: every 20 ms, only while in contact
                trail.append(p_e + np.array([0.0, 0.0, 0.0005]) if log["f_contact"][-1] > 0.5 else None)
            with viewer.lock():
                scn = viewer.user_scn
                scn.ngeom = 0
                for a, b in zip(trail[:-1], trail[1:]):
                    if a is None or b is None or scn.ngeom >= scn.maxgeom:
                        continue
                    g = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                                        np.zeros(9), np.array([0.1, 0.2, 0.9, 1.0], dtype=np.float32))
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0015, a, b)
                    scn.ngeom += 1
            viewer.sync()
            time.sleep(dt * args.view_slowdown)
        step += 1

    if t_touch is None:
        raise RuntimeError("never touched the surface")
    for k in log:
        log[k] = np.array(log[k])

    # ---- Summary ----
    t = log["t"]
    drawing = log["phase"] == PHASES.index("draw")
    f_draw = log["f_contact"][drawing]
    err_surf = np.linalg.norm(log["x_plan_t"][drawing, :2] - log["x_e_t"][drawing, :2], axis=1)
    touch = (t >= t_touch - 0.1) & (t <= t_touch + args.hold_time)
    print(f"\nf_d = {args.fd:.1f} N,  k_fp = {k_fp:g} m/N,  k_fi = {k_fi:g} m/(N s),  "
          f"w_m = {args.wm:.0f} rad/s,  max zdot_c = {args.max_speed*100:.1f} cm/s")
    print(f"K_f = {kf_label(args)},  surface offset (unknown to controller) = {args.surface_offset*1000:+.1f} mm,"
          f"  drawing time = {path_time:.1f} s,  pen: {tip_label(args)}")
    print(f"Touchdown at t = {t_touch:.3f} s, tip {log['x_e_t'][t >= t_touch][0, 2]*1000:+.2f} mm along t3 "
          f"from the nominal table;  max force at touchdown {log['f_contact'][touch].max():.3f} N")
    print(f"While drawing: contact force mean {f_draw.mean():.3f} N,  std {f_draw.std():.3f} N,"
          f"  min {f_draw.min():.3f} N,  max {f_draw.max():.3f} N")
    print(f"While drawing: F/T sensor f_n   mean {log['f_n'][drawing].mean():.3f} N")
    print(f"While drawing: max tracking error on the surface (t1, t2) = {err_surf.max()*1000:.3f} mm")

    if args.plot:
        plot(log, args)
    return log


def plot(log, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = log["t"]
    fig, ax = plt.subplots(4, 1, figsize=(9, 11), sharex=True)

    # Shade: blue = pure motion control (S = 0), orange = hybrid (S = diag(0,0,1))
    hybrid = np.isin(log["phase"], [PHASES.index(p) for p in HYBRID_PHASES])
    edges = np.flatnonzero(np.diff(hybrid.astype(int))) + 1
    for a in ax:
        for seg in np.split(np.arange(len(t)), edges):
            color, lab = ("tab:orange", "hybrid: t3 force") if hybrid[seg[0]] else ("tab:blue", "motion only")
            a.axvspan(t[seg[0]], t[seg[-1]], color=color, alpha=0.08, label=lab)
        draw = np.flatnonzero(log["phase"] == PHASES.index("draw"))
        a.axvline(t[draw[0]], color="0.5", lw=0.6)
        a.axvline(t[draw[-1]], color="0.5", lw=0.6)

    def dedup_legend(a, loc):
        h, l = a.get_legend_handles_labels()
        keep = dict(zip(l, h))
        a.legend(keep.values(), keep.keys(), loc=loc, fontsize=8)

    ax[0].plot(t, log["f_contact"], label="contact force (solver, evaluation)")
    ax[0].plot(t, log["f_n"], lw=0.8, alpha=0.8, label="f_n = f_t[2] (F/T sensor, used by controller)")
    ax[0].axhline(args.fd, color="r", ls=":", label="f_d")
    ax[0].set_ylabel("normal force [N]")
    dedup_legend(ax[0], "upper left")

    ax[1].plot(t, log["x_e_t"][:, 2] * 1000, label="tip along t3")
    ax[1].plot(t, log["z_c"] * 1000, "--", label="z_c (force loop reference)")
    ax[1].axhline(0, color="k", lw=0.8, label="nominal table")
    ax[1].axhline(-args.surface_offset * 1000, color="k", ls=":", lw=0.8, label="real table (rest)")
    ax[1].set_ylabel("t3 [mm]  (+ = into table)")
    ax[1].set_ylim(-60, 15)
    dedup_legend(ax[1], "lower right")

    ax[2].plot(t, log["x_e_t"][:, 0] * 100, label="t1 actual")
    ax[2].plot(t, log["x_plan_t"][:, 0] * 100, "--", label="t1 planned")
    ax[2].set_ylabel("t1 [cm]")
    dedup_legend(ax[2], "upper left")

    ax[3].plot(t, (log["x_plan_t"][:, 0] - log["x_e_t"][:, 0]) * 1000, label="t1 error (planned - actual)")
    ax[3].set_ylabel("t1 error [mm]")
    ax[3].set_xlabel("time [s]")
    dedup_legend(ax[3], "upper left")

    fig.suptitle(f"UR5e hybrid force/motion control: f_d={args.fd:.1f} N, k_fp={args.kfp:g}, k_fi={args.kfi:g}\n"
                 f"K_f={kf_label(args)}, surface offset {args.surface_offset*1000:+.1f} mm, "
                 f"line in {args.line_time:.1f} s, {tip_label(args)}")
    fig.tight_layout()
    out = HERE / args.plot
    fig.savefig(out, dpi=120)
    print(f"Saved plot -> {out}")


def make_parser(description=__doc__, plot_default="hybrid.png"):
    """Command-line options of the hybrid controller (also used by hybrid_shapes.py)."""
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Defaults come from the USER PARAMETERS block at the top of the file.
    task = ap.add_argument_group("task (motion along t1/t2, force along t3)")
    task.add_argument("--fd", type=float, default=F_D, help="desired normal force f_d [N]")
    task.add_argument("--line-time", type=float, default=LINE_TIME, help="seconds to draw the 30 cm line")

    touch = ap.add_argument_group("touchdown (guarded move)")
    touch.add_argument("--move-time", type=float, default=MOVE_TIME, help="seconds to reach the hover point")
    touch.add_argument("--approach-speed", type=float, default=APPROACH_SPEED, help="guarded-move speed [m/s]")
    touch.add_argument("--touch-threshold", type=float, default=TOUCH_THRESHOLD,
                       help="contact detection threshold [N]")
    touch.add_argument("--max-search", type=float, default=MAX_SEARCH, help="give up the guarded move after [m]")
    touch.add_argument("--hold-time", type=float, default=HOLD_TIME,
                       help="hybrid hold before and after the line [s]")

    gains = ap.add_argument_group("controller gains")
    gains.add_argument("--kfp", type=float, default=K_FP,
                       help="force loop proportional gain k_fp [m/N] (any k_fp >= 1e-4 bounces off --rigid)")
    gains.add_argument("--kfi", type=float, default=K_FI,
                       help="force loop integral gain k_fi [m/(N s)] (0.01 already oscillates on --rigid)")
    gains.add_argument("--max-speed", type=float, default=MAX_ZDOT_C, help="limit on |zdot_c| [m/s]")
    gains.add_argument("--wm", type=float, default=W_M, help="inner motion loop bandwidth w_m [rad/s]")

    hw = ap.add_argument_group("tool hardware")
    hw.add_argument("--spring-tip", action="store_true",
                    help="spring-loaded pen tip (see section G); default: rigid tip")

    # NOT controller inputs: these change the simulated world, which the controller does not know.
    env = ap.add_argument_group("simulated environment (unknown to the controller)")
    env.add_argument("--kf", type=float, default=1000.0, help="environment stiffness K_f [N/m]")
    env.add_argument("--rigid", action="store_true",
                     help="rigid wooden table (models/scene_line_rigid.xml) instead of the springy plate")
    env.add_argument("--surface-offset", type=float, default=0.0,
                     help="move the real surface up (+) / down (-) [m] WITHOUT telling the controller")

    sim = ap.add_argument_group("simulation and output")
    sim.add_argument("--max-time", type=float, default=80.0, help="safety limit on simulated time [s]")
    sim.add_argument("--plot", default=plot_default, help="output plot file ('' to skip)")
    sim.add_argument("--view", action="store_true", help="open the interactive viewer")
    sim.add_argument("--view-slowdown", type=float, default=1.0, help="1.0 = real time")
    return ap


if __name__ == "__main__":
    run(make_parser().parse_args())
