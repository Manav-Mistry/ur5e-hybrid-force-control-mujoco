# UR5e Compliance Control: Straight-Line Drawing (MuJoCo)

Learning project for Villani, *Force Control*, Chapter 3 (compliance control, Eqs. 3.9 to 3.12).

## Setup

```bash
pip install mujoco matplotlib numpy
```

## Run

```bash
python compliance_line.py                      # slow (quasi-static) line, 30 s, saves result.png
python compliance_line.py --view               # same, with the interactive MuJoCo viewer
python compliance_line.py --line-time 0.5      # fast line: quasi-static assumption breaks down
python compliance_line.py --kp-z 3000          # stiffer robot: environment complies more
python compliance_line.py --kf 5000            # stiffer environment
python compliance_line.py -h                   # all options
```

The script prints the theoretical p_e,inf (3.11) and f_inf (3.12) next to the simulated values.

## Files

- `compliance_line.py`: controller, trajectory (smooth p_d ramp), logging, plots
- `models/scene_line.xml`: scene with the spring-mounted frictionless plate (K_f, p_o = 0.20 m)
- `models/ur5e_pen.xml`: MuJoCo Menagerie UR5e with a pen tool and joint-torque motors
- `models/assets/`, `models/LICENSE_menagerie_ur5e`: meshes and license (Apache-2.0)

## What the controller does

    tau = J^T [ K_Pp (p_d - p_e) - K_Dp v_e ;  K_Po e_o - K_Do w_e ] + g(q)

PD control with gravity compensation in the operational space. The pen orientation is held vertical
with an axis-based orientation error instead of the book's Euler angles.
