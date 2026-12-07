"""
Admittance control = impedance control with an inner motion control loop
(Villani, "Force Control", Chapter 3, Fig. 3.4) on a UR5e drawing a 30 cm line.

Same task, scenes and reference trajectory p_d(t) as compliance_line.py.

Every control step:
  1. Sensing: q, qdot; tip position x_e and velocity xdot_e; contact force h from the wrist F/T sensor
     (world frame, pen weight tared out, h = force the pen exerts ON the environment -> pressing gives h_z < 0).
  2. Outer loop (impedance of a virtual "compliant frame" x_c):
         xddot_c = xddot_d + K_M^-1 [ K_D (xdot_d - xdot_c) + K_P (x_d - x_c) - h ]
  3. Inner loop (stiff motion control, tracks x_c and keeps the pen vertical):
         a_p = xddot_c + K_Dm (xdot_c - xdot_e) + K_Pm (x_c - x_e)
         a_o = K_Po_m e_o - K_Do_m w_e
         qddot_cmd = J^-1 ([a_p; a_o] - Jdot qdot)
  4. Inverse dynamics with force compensation (Eq. 3.17):
         tau = M(q) qddot_cmd + C(q,qdot) qdot + g(q) + J^T h

At steady state on the springy plate, x_c obeys (3.11)-(3.12) with K_P in place of K_Pz.

Usage:
    python admittance_line.py                       # springy plate, 30 s line
    python admittance_line.py --rigid               # rigid wooden table: K_M = 2 kg chatters (unstable)
    python admittance_line.py --rigid --km 10       # heavier virtual mass: stable on the rigid table
    python admittance_line.py --model-error 0.3     # controller's M and bias are 30% too large
    python admittance_line.py --view                # interactive viewer
"""

import argparse
import time

import mujoco
import numpy as np

from compliance_line import HERE, SCENE, SCENE_RIGID, build_reference, orientation_error, kf_label


def reference_derivatives(p_d_fn, t, eps=1e-4):
    """x_d, xdot_d, xddot_d of the reference p_d(t), by central finite differences."""
    p, p_next, p_prev = p_d_fn(t), p_d_fn(t + eps), p_d_fn(t - eps)
    return p, (p_next - p_prev) / (2 * eps), (p_next - 2 * p + p_prev) / eps**2


def dls_solve(J, b, eps=0.05, lam_max=0.05):
    """Solve J x = b. Exact (lambda = 0) away from singularities; damped least squares near them."""
    sigma_min = np.linalg.svd(J, compute_uv=False)[-1]
    lam2 = 0.0 if sigma_min >= eps else lam_max**2 * (1 - (sigma_min / eps) ** 2)
    return J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), b)


def contact_normal_force(model, data):
    """Pen-surface normal force from the contact solver. Used ONLY for evaluation, never for control."""
    f = 0.0
    f6 = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        if {model.geom(c.geom1).name, model.geom(c.geom2).name} == {"pen_tip", "surface"}:
            mujoco.mj_contactForce(model, data, i, f6)
            f += f6[0]
    return f


def run(args):
    model = mujoco.MjModel.from_xml_path(str(SCENE_RIGID if args.rigid else SCENE))
    data = mujoco.MjData(model)
    dt = model.opt.timestep

    # Environment stiffness K_f (same as compliance_line.py)
    spring_j = model.joint("surface_spring")
    if not args.rigid:
        model.jnt_stiffness[spring_j.id] = args.kf
    k_f = model.jnt_stiffness[spring_j.id]
    spring_qadr = spring_j.qposadr[0]

    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    site = model.site("pen_tip").id
    site_body = model.site_bodyid[site]
    ft_site = model.site("attachment_site").id
    arm = slice(0, 6)                                     # dofs 0..5 = UR5e, dof 6 = plate spring

    p_o_z = data.body("surface").xpos[2] + model.geom("surface").size[2]
    R_d = data.site_xmat[site].reshape(3, 3).copy()
    p_d_fn, phases = build_reference(args, data.site_xpos[site].copy(), p_o_z)

    # F/T sensor tare: hold the robot still in free space (ctrl = gravity), read the static weight.
    data.ctrl[:] = data.qfrc_bias[arm]
    mujoco.mj_forward(model, data)
    tare = data.site_xmat[ft_site].reshape(3, 3) @ data.sensor("wrist_force").data

    # --- Gains ---
    K_M = np.eye(3) * args.km                             # kg
    K_P = np.eye(3) * args.kp                             # N/m
    if args.kd is not None:
        kd = args.kd
    elif args.rigid:
        # The rigid table pins x_e (and so x_c) in z: x_c never "feels" the table's huge K_f,
        # so damp the impedance K_M, K_P alone. 2*sqrt(K_M*(K_P+1e6)) would make x_c lag x_d by cm.
        kd = 2 * np.sqrt(args.km * args.kp)
    else:
        kd = 2 * np.sqrt(args.km * (args.kp + k_f))       # critical damping in contact with the plate
    K_D = np.eye(3) * kd                                  # N s/m
    K_M_inv = np.linalg.inv(K_M)
    K_Pm, K_Dm = args.wm**2, 2 * args.wm                  # inner loop (per unit mass), 1/s^2 and 1/s
    K_Po_m, K_Do_m = args.wm**2, 2 * args.wm              # same bandwidth for orientation
    model_scale = 1.0 + args.model_error                  # controller's belief about M and bias

    # Theory, normal direction (Eqs. 3.11-3.12 with K_P as the robot stiffness)
    p_dz = p_o_z - args.depth
    if args.rigid:
        pz_inf = p_o_z
        f_inf = args.kp * (p_o_z - p_dz)
    else:
        pz_inf = (args.kp * p_dz + k_f * p_o_z) / (args.kp + k_f)
        f_inf = args.kp * k_f / (args.kp + k_f) * (p_o_z - p_dz)

    # Compliant frame state, stored between steps
    x_c = p_d_fn(0.0).copy()
    xd_c = np.zeros(3)

    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    jdp, jdr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    M_full = np.zeros((model.nv, model.nv))

    log = {k: [] for k in ["t", "p", "p_d", "x_c", "f_contact", "h", "f_spring"]}

    viewer = None
    if args.view:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(model, data)
    trail = []

    n_steps = int(phases["end"] / dt)
    for step in range(n_steps):
        # mj_step1 computes positions, velocities, J, M, bias for the CURRENT state;
        # mj_step2 applies our torques and integrates. The F/T reading in sensordata comes from
        # the previous step's mj_step2 (one sample of delay, like a real sensor).
        mujoco.mj_step1(model, data)
        t = data.time
        x_d, xd_d, xdd_d = reference_derivatives(p_d_fn, t)

        # ---- 1. Sensing ----
        qd = data.qvel[arm]
        x_e = data.site_xpos[site].copy()
        R = data.site_xmat[site].reshape(3, 3)
        mujoco.mj_jacSite(model, data, jacp, jacr, site)
        J = np.vstack([jacp[:, arm], jacr[:, arm]])          # 6x6 geometric Jacobian
        xd_e, w_e = jacp[:, arm] @ qd, jacr[:, arm] @ qd
        R_ft = data.site_xmat[ft_site].reshape(3, 3)
        h = R_ft @ data.sensor("wrist_force").data - tare     # force ON the environment, world frame

        # ---- 2. Outer loop: impedance of the compliant frame x_c ----
        xdd_c = xdd_d + K_M_inv @ (K_D @ (xd_d - xd_c) + K_P @ (x_d - x_c) - h)
        xd_c = xd_c + xdd_c * dt
        x_c = x_c + xd_c * dt

        # ---- 3. Inner loop: stiff motion control tracking x_c ----
        a_p = xdd_c + K_Dm * (xd_c - xd_e) + K_Pm * (x_c - x_e)
        a_o = K_Po_m * orientation_error(R, R_d) - K_Do_m * w_e
        mujoco.mj_jacDot(model, data, jdp, jdr, x_e, site_body)
        Jdot_qd = np.vstack([jdp[:, arm], jdr[:, arm]]) @ qd
        qdd_cmd = dls_solve(J, np.concatenate([a_p, a_o]) - Jdot_qd)

        # ---- 4. Inverse dynamics with force compensation (Eq. 3.17) ----
        mujoco.mj_fullM(model, data, M_full)
        M = M_full[arm, arm] * model_scale
        bias = data.qfrc_bias[arm] * model_scale              # C qdot + g
        h6 = np.concatenate([h, np.zeros(3)])
        data.ctrl[:] = M @ qdd_cmd + bias + J.T @ h6

        mujoco.mj_step2(model, data)

        # ---- Logging (evaluation only) ----
        f_contact = contact_normal_force(model, data)
        log["t"].append(t)
        log["p"].append(x_e)
        log["p_d"].append(x_d.copy())
        log["x_c"].append(x_c.copy())
        log["f_contact"].append(f_contact)
        log["h"].append(h.copy())
        log["f_spring"].append(-k_f * data.qpos[spring_qadr])

        if viewer is not None:
            if not viewer.is_running():
                break
            if step % 20 == 0:
                trail.append(np.array([x_e[0], x_e[1], p_o_z + 0.0005]) if f_contact > 0.5 else None)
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

    for k in log:
        log[k] = np.array(log[k])

    # Summary over the drawing phase
    t = log["t"]
    on_line = (t > phases["line_start"]) & (t < phases["line_end"])
    f_line = log["f_contact"][on_line]
    pz_line = log["p"][on_line, 2]
    xc_xd = np.linalg.norm(log["x_c"][on_line] - log["p_d"][on_line], axis=1)
    xc_xe = np.linalg.norm(log["x_c"][on_line] - log["p"][on_line], axis=1)
    print(f"\nK_P = {args.kp:.0f} N/m,  K_M = {args.km:.1f} kg,  K_D = {kd:.1f} N s/m,  "
          f"w_m = {args.wm:.0f} rad/s,  model error = {args.model_error:+.0%}")
    print(f"K_f = {kf_label(args)},  depth = {args.depth*100:.1f} cm,  line time = {args.line_time:.1f} s")
    print(f"Theory  (3.11): p_e,inf below surface = {(p_o_z - pz_inf)*100:.3f} cm")
    print(f"Theory  (3.12): f_inf                  = {f_inf:.3f} N")
    print(f"Sim, during line: tip below surface  mean {np.mean(p_o_z - pz_line)*100:.3f} cm")
    print(f"Sim, during line: contact force      mean {f_line.mean():.3f} N,"
          f"  min {f_line.min():.3f} N,  max {f_line.max():.3f} N")
    print(f"Sim, during line: F/T sensor -h_z    mean {-log['h'][on_line, 2].mean():.3f} N")
    print(f"Sim, during line: mean |x_c - x_d| = {xc_xd.mean()*100:.3f} cm,"
          f"  mean |x_c - x_e| = {xc_xe.mean()*100:.3f} cm")
    print(f"Sim, whole run:   peak contact force {log['f_contact'].max():.3f} N")

    if args.plot:
        plot(log, phases, p_o_z, f_inf, pz_inf, kd, args)


def plot(log, phases, p_o_z, f_inf, pz_inf, kd, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = log["t"]
    fig, ax = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    for a in ax:
        a.axvspan(phases["line_start"], phases["line_end"], color="0.92", label="drawing phase")

    ax[0].plot(t, log["p"][:, 0] * 100, label="x_e (actual)")
    ax[0].plot(t, log["x_c"][:, 0] * 100, "-.", label="x_c (compliant frame)")
    ax[0].plot(t, log["p_d"][:, 0] * 100, "--", label="x_d (desired)")
    ax[0].set_ylabel("x [cm]")
    ax[0].legend(loc="upper left")

    ax[1].plot(t, (log["p"][:, 2] - p_o_z) * 100, label="x_e,z (actual)")
    ax[1].plot(t, (log["x_c"][:, 2] - p_o_z) * 100, "-.", label="x_c,z (compliant frame)")
    ax[1].plot(t, (log["p_d"][:, 2] - p_o_z) * 100, "--", label="x_d,z (commanded)")
    ax[1].axhline((pz_inf - p_o_z) * 100, color="r", ls=":", label="p_e,inf from (3.11)")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_ylabel("height above p_o [cm]")
    ax[1].legend(loc="upper right")

    ax[2].plot(t, log["f_contact"], label="contact force (solver, evaluation)")
    ax[2].plot(t, -log["h"][:, 2], lw=0.8, alpha=0.8, label="-h_z (F/T sensor, used by controller)")
    ax[2].axhline(f_inf, color="r", ls=":", label="f_inf from (3.12)")
    ax[2].set_ylabel("normal force [N]")
    ax[2].set_xlabel("time [s]")
    ax[2].legend(loc="upper left")

    fig.suptitle(f"UR5e admittance control: K_P={args.kp:.0f} N/m, K_M={args.km:.1f} kg, K_D={kd:.0f} N s/m\n"
                 f"K_f={kf_label(args)}, model error {args.model_error:+.0%}, line in {args.line_time:.1f} s")
    fig.tight_layout()
    out = HERE / args.plot
    fig.savefig(out, dpi=120)
    print(f"Saved plot -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--line-time", type=float, default=30.0, help="seconds to draw the 30 cm line")
    ap.add_argument("--depth", type=float, default=0.01, help="how far below p_o the target x_d is [m]")
    ap.add_argument("--kf", type=float, default=1000.0, help="environment stiffness K_f [N/m]")
    ap.add_argument("--rigid", action="store_true",
                    help="rigid wooden table (models/scene_line_rigid.xml) instead of the springy plate")
    ap.add_argument("--km", type=float, default=2.0, help="impedance mass K_M [kg]")
    ap.add_argument("--kp", type=float, default=1000.0, help="impedance stiffness K_P [N/m]")
    ap.add_argument("--kd", type=float, default=None,
                    help="impedance damping K_D [N s/m] (default: 2*sqrt(K_M*(K_P+K_f)), critical in contact;"
                         " with --rigid: 2*sqrt(K_M*K_P))")
    ap.add_argument("--wm", type=float, default=60.0, help="inner motion loop bandwidth w_m [rad/s]")
    ap.add_argument("--model-error", type=float, default=0.0,
                    help="controller uses M*(1+E) and bias*(1+E) instead of the true values")
    ap.add_argument("--plot", default="admittance.png", help="output plot file ('' to skip)")
    ap.add_argument("--view", action="store_true", help="open the interactive viewer")
    ap.add_argument("--view-slowdown", type=float, default=1.0, help="1.0 = real time")
    run(ap.parse_args())
