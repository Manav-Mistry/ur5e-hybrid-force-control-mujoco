"""
Compliance control (Villani, "Force Control", Chapter 3, Section 1) on a UR5e in MuJoCo.

Task: draw a 30 cm straight line on a soft, frictionless surface with a pen.

Control law (PD + gravity compensation in the operational space):
    tau = J^T(q) * [ K_Pp (p_d - p_e) - K_Dp v_e ;  K_Po e_o - K_Do w_e ] + g(q)

Environment (Eq. 3.9): a plate on a vertical spring with stiffness K_f, rest position p_o.

Prediction for the normal (z) direction, Eq. (3.11)-(3.12) in 1D:
    p_e,inf = (K_Pz * p_dz + K_f * p_oz) / (K_Pz + K_f)
    f_inf   = K_Pz*K_f / (K_Pz + K_f) * (p_oz - p_dz)      (pen pushing down into the plate)

Usage:
    python compliance_line.py                       # slow (quasi-static) line, 30 s
    python compliance_line.py --line-time 1.0       # fast line: watch the theory break down
    python compliance_line.py --kp-z 3000           # stiffer robot: the environment complies more
    python compliance_line.py --view                # open the interactive MuJoCo viewer
    python compliance_line.py --rigid               # rigid wooden table instead of the springy plate
"""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
SCENE = HERE / "models" / "scene_line.xml"               # springy plate, K_f from --kf
SCENE_RIGID = HERE / "models" / "scene_line_rigid.xml"   # heavy, very stiff wooden table


def kf_label(args):
    """How K_f is shown in the summary and plot title."""
    return "rigid" if args.rigid else f"{args.kf:.0f} N/m"


def min_jerk(s):
    """Smooth 0 -> 1 profile (zero velocity and acceleration at both ends): the 'ramp' for p_d."""
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def orientation_error(R, R_d):
    """Small-angle orientation error (world frame) that rotates R toward R_d.
    The book uses Euler angles (with the T matrix of Eq. 3.8); this axis-based error avoids T."""
    return 0.5 * sum(np.cross(R[:, i], R_d[:, i]) for i in range(3))


def build_reference(args, p_start, p_o_z):
    """Return a function t -> p_d(t) and the phase boundaries."""
    A = np.array([-0.15, 0.45, 0.0])
    B = np.array([0.15, 0.45, 0.0])
    z_above = p_o_z + 0.05            # hover 5 cm above the surface
    z_press = p_o_z - args.depth      # p_d is commanded INSIDE the surface

    T_approach, T_descend, T_line, T_lift = 3.0, 3.0, args.line_time, 2.0
    t1 = T_approach
    t2 = t1 + T_descend
    t3 = t2 + T_line
    t4 = t3 + T_lift
    hold = 1.0                        # settle time after each phase

    above_A = np.array([A[0], A[1], z_above])
    press_A = np.array([A[0], A[1], z_press])
    press_B = np.array([B[0], B[1], z_press])
    above_B = np.array([B[0], B[1], z_above])

    def p_d(t):
        if t < t1:
            return p_start + min_jerk(t / T_approach) * (above_A - p_start)
        if t < t1 + hold:
            return above_A
        if t < t2 + hold:
            return above_A + min_jerk((t - t1 - hold) / T_descend) * (press_A - above_A)
        if t < t2 + 2 * hold:
            return press_A
        if t < t3 + 2 * hold:
            return press_A + min_jerk((t - t2 - 2 * hold) / T_line) * (press_B - press_A)
        if t < t3 + 3 * hold:
            return press_B
        return press_B + min_jerk((t - t3 - 3 * hold) / T_lift) * (above_B - press_B)

    phases = {"line_start": t2 + 2 * hold, "line_end": t3 + 2 * hold, "end": t4 + 3 * hold}
    return p_d, phases


def run(args):
    model = mujoco.MjModel.from_xml_path(str(SCENE_RIGID if args.rigid else SCENE))
    data = mujoco.MjData(model)

    # Environment stiffness K_f lives in the plate's spring joint.
    # Springy plate: K_f comes from --kf. Rigid table: keep the very stiff value from the XML.
    spring_j = model.joint("surface_spring")
    if not args.rigid:
        model.jnt_stiffness[spring_j.id] = args.kf
    k_f = model.jnt_stiffness[spring_j.id]
    spring_qadr = spring_j.qposadr[0]

    mujoco.mj_resetDataKeyframe(model, data, 0)       # "home" pose, pen pointing down
    mujoco.mj_forward(model, data)

    site = model.site("pen_tip").id
    p_o_z = data.body("surface").xpos[2] + model.geom("surface").size[2]      # rest position of the surface top face
    R_d = data.site_xmat[site].reshape(3, 3).copy()    # keep the pen vertical
    p_d_fn, phases = build_reference(args, data.site_xpos[site].copy(), p_o_z)

    # --- Controller gains (YOUR design choices) ---
    K_Pp = np.diag([args.kp_xy, args.kp_xy, args.kp_z])   # N/m
    K_Dp = np.diag([args.kd_xy, args.kd_xy, args.kd_z])   # N s/m
    K_Po = np.eye(3) * 60.0                               # N m/rad
    K_Do = np.eye(3) * 4.0                                # N m s/rad

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    arm = slice(0, 6)                                     # dofs 0..5 = UR5e, dof 6 = plate spring

    # Theory (normal direction only)
    p_dz = p_o_z - args.depth
    if args.rigid:
        # K_f -> infinity limits of (3.11)-(3.12): the tip stops at the surface,
        # and the force is just the robot's virtual spring stretched from p_o to p_d.
        pz_inf = p_o_z
        f_inf = args.kp_z * (p_o_z - p_dz)
    else:
        pz_inf = (args.kp_z * p_dz + args.kf * p_o_z) / (args.kp_z + args.kf)
        f_inf = args.kp_z * args.kf / (args.kp_z + args.kf) * (p_o_z - p_dz)

    log = {k: [] for k in ["t", "p", "p_d", "f_contact", "f_spring"]}

    viewer = None
    if args.view:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(model, data)

    n_steps = int(phases["end"] / model.opt.timestep)
    # for line drawing
    trail = []            # points where the pen touched the surface
    step_count = 0
    for _ in range(n_steps):
        t = data.time
        p_d = p_d_fn(t)

        # End-effector state
        p_e = data.site_xpos[site]
        R = data.site_xmat[site].reshape(3, 3)
        mujoco.mj_jacSite(model, data, jacp, jacr, site)
        J = np.vstack([jacp[:, arm], jacr[:, arm]])        # 6x6 geometric Jacobian
        twist = J @ data.qvel[arm]
        v_e, w_e = twist[:3], twist[3:]

        # Compliance control: virtual spring-damper at the tip + gravity compensation
        F = np.concatenate([
            K_Pp @ (p_d - p_e) - K_Dp @ v_e,
            K_Po @ orientation_error(R, R_d) - K_Do @ w_e,
        ])
        g_comp = data.qfrc_bias[arm]                        # gravity (+ small Coriolis) from MuJoCo
        data.ctrl[:] = J.T @ F + g_comp

        mujoco.mj_step(model, data)

        # Measure the contact force between pen and surface (normal component)
        f_contact = 0.0
        for i in range(data.ncon):
            c = data.contact[i]
            names = {model.geom(c.geom1).name, model.geom(c.geom2).name}
            if names == {"pen_tip", "surface"}:
                f6 = np.zeros(6)
                mujoco.mj_contactForce(model, data, i, f6)
                f_contact += f6[0]

        # Ink trail for the viewer (uses f_contact, so it must come after the measurement above)
        step_count += 1
        if step_count % 20 == 0:                       # record every 20 ms
            if f_contact > 0.5:                        # in contact → ink
                tip = data.site_xpos[site].copy()
                tip[2] = p_o_z + 0.0005                # draw just above the REST surface
                trail.append(tip)
            else:
                trail.append(None)                     # lift-off → break the line

        log["t"].append(data.time)
        log["p"].append(data.site_xpos[site].copy())
        log["p_d"].append(p_d.copy())
        log["f_contact"].append(f_contact)
        log["f_spring"].append(-k_f * data.qpos[spring_qadr])      # K_f * compression

        if viewer is not None:
            if not viewer.is_running():
                break
            with viewer.lock():
                scn = viewer.user_scn
                scn.ngeom = 0
                for a, b in zip(trail[:-1], trail[1:]):
                    if a is None or b is None or scn.ngeom >= scn.maxgeom:
                        continue
                    g = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                                        np.zeros(3), np.zeros(9),
                                        np.array([0.1, 0.2, 0.9, 1.0], dtype=np.float32))
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0015, a, b)
                    scn.ngeom += 1
            viewer.sync()
            time.sleep(model.opt.timestep * args.view_slowdown)
            if step_count % 1000 == 0:
                print(len(trail), scn.ngeom)

    for k in log:
        log[k] = np.array(log[k])

    # Summary over the drawing phase
    t = log["t"]
    on_line = (t > phases["line_start"]) & (t < phases["line_end"])
    f_line = log["f_contact"][on_line]
    pz_line = log["p"][on_line, 2]
    print(f"\nK_Pz = {args.kp_z:.0f} N/m,  K_f = {kf_label(args)},  depth = {args.depth*100:.1f} cm,"
          f"  line time = {args.line_time:.1f} s")
    print(f"Theory  (3.11): p_e,inf below surface = {(p_o_z - pz_inf)*100:.3f} cm")
    print(f"Theory  (3.12): f_inf                  = {f_inf:.3f} N")
    print(f"Sim, during line: tip below surface  mean {np.mean(p_o_z - pz_line)*100:.3f} cm")
    print(f"Sim, during line: contact force      mean {f_line.mean():.3f} N,"
          f"  min {f_line.min():.3f} N,  max {f_line.max():.3f} N")
    print(f"Sim, whole run:   peak contact force {log['f_contact'].max():.3f} N")

    if args.plot:
        plot(log, phases, p_o_z, f_inf, pz_inf, args)


def plot(log, phases, p_o_z, f_inf, pz_inf, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = log["t"]
    fig, ax = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    for a in ax:
        a.axvspan(phases["line_start"], phases["line_end"], color="0.92", label="drawing phase")

    ax[0].plot(t, log["p"][:, 0] * 100, label="x actual")
    ax[0].plot(t, log["p_d"][:, 0] * 100, "--", label="x desired")
    ax[0].set_ylabel("x [cm]")
    ax[0].legend(loc="upper left")

    ax[1].plot(t, (log["p"][:, 2] - p_o_z) * 100, label="p_e,z (actual)")
    ax[1].plot(t, (log["p_d"][:, 2] - p_o_z) * 100, "--", label="p_d,z (commanded)")
    ax[1].axhline((pz_inf - p_o_z) * 100, color="r", ls=":", label="p_e,inf from (3.11)")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_ylabel("height above p_o [cm]")
    ax[1].legend(loc="upper right")

    ax[2].plot(t, log["f_contact"], label="contact force (sim)")
    ax[2].axhline(f_inf, color="r", ls=":", label="f_inf from (3.12)")
    ax[2].set_ylabel("normal force [N]")
    ax[2].set_xlabel("time [s]")
    ax[2].legend(loc="upper left")

    fig.suptitle(f"UR5e compliance control: K_Pz={args.kp_z:.0f} N/m, K_f={kf_label(args)}, "
                 f"line in {args.line_time:.1f} s")
    fig.tight_layout()
    out = HERE / args.plot
    fig.savefig(out, dpi=120)
    print(f"Saved plot -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--line-time", type=float, default=30.0, help="seconds to draw the 30 cm line")
    ap.add_argument("--depth", type=float, default=0.01, help="how far below p_o the target p_d is [m]")
    ap.add_argument("--kf", type=float, default=1000.0, help="environment stiffness K_f [N/m]")
    ap.add_argument("--kp-z", type=float, default=1000.0, help="controller stiffness normal to surface [N/m]")
    ap.add_argument("--kp-xy", type=float, default=2000.0, help="controller stiffness along surface [N/m]")
    ap.add_argument("--kd-z", type=float, default=60.0, help="controller damping normal to surface [N s/m]")
    ap.add_argument("--kd-xy", type=float, default=90.0, help="controller damping along surface [N s/m]")
    ap.add_argument("--rigid", action="store_true",
                    help="rigid wooden table (models/scene_line_rigid.xml) instead of the springy plate")
    ap.add_argument("--plot", default="result.png", help="output plot file ('' to skip)")
    ap.add_argument("--view", action="store_true", help="open the interactive viewer")
    ap.add_argument("--view-slowdown", type=float, default=1.0, help="1.0 = real time")
    run(ap.parse_args())
