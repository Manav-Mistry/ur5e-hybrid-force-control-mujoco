# UR5e Force Control in MuJoCo

A learning project following Villani & De Schutter, *Force Control* (Chapters 3 and 4). A UR5e with a pen
draws on a table in MuJoCo, using three controllers of increasing capability:

| Script | Controller | What it shows |
|---|---|---|
| [compliance_line.py](compliance_line.py) | **Compliance control** (§3.1): PD + gravity compensation | The contact force follows Eqs. 3.11–3.12: it depends on the surface stiffness $K_f$ and on where the surface is |
| [admittance_line.py](admittance_line.py) | **Admittance control** (§3.3, Fig. 3.4): impedance outer loop + stiff inner motion loop | Robust to model errors (`--model-error`), but can chatter on stiff surfaces |
| [hybrid_line.py](hybrid_line.py) | **Hybrid force/motion control** (Ch. 4): force loop along the surface normal, motion along the surface | The force stays at $f_d$ regardless of $K_f$ and the surface height |
| [hybrid_shapes.py](hybrid_shapes.py) | Same hybrid controller | Writes the letters Z and S; checks the ink against the intended letter |

The hybrid controller is explained step by step, with equations in the same notation as the code, in
**[README_hybrid.md](README_hybrid.md)**.

## Setup

Use a virtual environment (this project uses `.f_control_mujoco`):

```bash
python3 -m venv .f_control_mujoco
source .f_control_mujoco/bin/activate
pip install mujoco matplotlib numpy
```

Tested with MuJoCo 4.0.1.

## Run

All scripts run headless and save a plot; add `--view` to watch in the MuJoCo viewer, and `-h` for all options.

```bash
# Compliance control
python compliance_line.py                       # springy plate, 30 s line
python compliance_line.py --rigid               # rigid table: force doubles (K_f -> infinity limit)
python compliance_line.py --line-time 1.0       # fast line: the quasi-static assumption breaks down

# Admittance control
python admittance_line.py                       # springy plate
python admittance_line.py --rigid --km 10       # rigid table (K_M = 2 kg chatters there)
python admittance_line.py --model-error 0.3     # controller's M and bias 30% wrong

# Hybrid force/motion control
python hybrid_line.py                           # springy plate, f_d = 5 N
python hybrid_line.py --rigid --surface-offset 0.005   # rigid table, 5 mm higher than expected
python hybrid_shapes.py --shape Z
python hybrid_shapes.py --shape S --spring-tip --hold-time 3   # fast S, recommended settings
```

Two flags are shared by all scripts:

- `--rigid`: use the rigid table (`models/scene_line_rigid.xml`) instead of the springy plate.
- `--kf`: stiffness $K_f$ of the springy plate (default 1000 N/m).

## Main results

| Setup (30 cm line, springy plate unless noted) | Compliance | Hybrid |
|---|---|---|
| Springy plate, $K_f$ = 1000 N/m | ≈ 5 N (Eq. 3.12) | 5 N ($f_d$) |
| Rigid table | ≈ 10 N | 5 N |
| Table 5 mm higher than the controller expects | ≈ 7.5 N | 5 N |
| Tracking error along the line | 3–6 mm | < 0.02 mm |

Compliance control gives exactly what the book predicts, so its force changes with the environment. The
hybrid controller closes a loop on the measured force, so it does not. With a 30% model error,
compliance control lost contact entirely, while admittance control still pressed at 4.7 N.

Lessons learned along the way:

- **Friction makes the pen hop at high speed.** The contact has friction (coefficient 1.0). At high
  writing speed the pen hops off the surface for 1–3 ms at a time. No controller can react that fast;
  a spring-loaded tip (`--spring-tip` in the hybrid scripts) fixes it mechanically.
- **The stiffest environment limits the force gains.** Gains that work on a soft plate can oscillate on
  a rigid table. Admittance control needed $K_M \ge 3$ kg there, and the hybrid force loop needs a small
  integral gain and no proportional gain.

## Files

- `compliance_line.py`, `admittance_line.py`, `hybrid_line.py`, `hybrid_shapes.py`: controllers (see the table above)
- `README_hybrid.md`: the hybrid controller explained, with equations
- `models/scene_line.xml`: springy plate on a vertical spring joint (`surface_spring`, $K_f$), top face at $p_o$ = 0.20 m
- `models/scene_line_rigid.xml`: the same scene with a very stiff, heavy "wooden table" (10⁶ N/m)
- `models/ur5e_pen.xml`: MuJoCo Menagerie UR5e with a pen tool, joint-torque motors, and a wrist force/torque sensor (`wrist_force`, `wrist_torque` at `attachment_site`)
- `models/assets/`, `models/LICENSE_menagerie_ur5e`: meshes and license (Apache-2.0)
- `plots/`: saved result plots (git-ignored)

## Notes

- **Friction:** the pen-surface contact has friction (`condim="3"`). The comments in `compliance_line.py`
  and `models/scene_line.xml` that call the surface "frictionless" are out of date.
- **Where plots are saved:** the scripts save plots in the project folder (`--plot <file>`); move them into
  `plots/` to keep the repository clean.
- **What the numbers depend on:** the results above were measured during development. Exact values
  depend on the pen-tip contact softness (`solref` of `pen_tip` in `models/ur5e_pen.xml`).
