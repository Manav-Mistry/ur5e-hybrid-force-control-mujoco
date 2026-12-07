# Hybrid Force/Motion Control: How the Code Works

This document explains the hybrid force/motion controller in [hybrid_line.py](hybrid_line.py) and the
letter-writing extension in [hybrid_shapes.py](hybrid_shapes.py). Every symbol is named after the
variable that holds it in the code, so you can read this first and then follow the code line by line.
The step numbers **0–6** match the `# ---- N. ... ----` comments inside the control loop of `run()`.

Background: Villani & De Schutter, *Force Control* (Chapter 3 for the inverse-dynamics inner loop,
Eq. 3.17; Chapter 4 for the hybrid force/motion idea).

---

## 1. The idea in one paragraph

A pen writing on a table has two very different jobs. **Along the surface** (where the letter goes) it
must follow a path precisely: that is a *motion* task. **Normal to the surface** it must press with a
fixed force no matter where exactly the table is or how stiff it is: that is a *force* task. Hybrid
control splits the 3D space into these two subspaces with a **selection matrix** $S$, runs a
**force loop** in the force direction and the planned **motion** in the others, and hands the
combined reference to one stiff **inner motion loop**.

```
                          f_d ──► Force loop (t3) ──► z_c, ż_c ─┐
                                    ▲                           │  S
   path(τ) ──► x_plan, v_plan, a_plan (t1, t2) ─────────────────┼──► x_ref, v_ref, a_ref
                                    │                     (I−S) │          │
                              f_t (F/T sensor)                  │          ▼
                                    ▲                           │   Inner motion loop
                                    │                           │   + inverse dynamics ──► u (torques)
                               Robot + pen + surface ◄──────────┴──────────────────────────┘
```

How to run:

```bash
python hybrid_line.py                                        # 30 cm line, springy plate
python hybrid_line.py --rigid --surface-offset 0.005         # rigid table, 5 mm higher than expected
python hybrid_shapes.py --shape S --spring-tip --hold-time 3 # fast letter S (recommended settings)
python hybrid_shapes.py --shape Z --view                     # watch it, with the ink trail
```

---

## 2. Notation (symbol ↔ code)

Subscript $t$ means **task-frame coordinates**; no subscript means **world coordinates**.
Python indexes from 0, so the third component (along $t_3$) is `[2]` in the code.

| Symbol | Code | Meaning | Unit |
|---|---|---|---|
| $R_t$ | `R_t` | rotation, columns = task axes $t_1, t_2, t_3$ in world coordinates | – |
| $o_t$ | `o_t` | origin of the task frame (a point on the *nominal* table) | m |
| $S$ | `S`, `S_hybrid` | selection matrix (1 = force-controlled axis) | – |
| $q,\ \dot q$ | `data.qpos`, `qd` | joint positions / velocities of the 6 arm joints (`arm`) | rad, rad/s |
| $p_e$ | `p_e` | pen tip position (site `pen_tip`), world | m |
| $x_{e,t}$ | `x_e_t` | pen tip position, task frame | m |
| $v_{e,t}$ | `v_e_t` | pen tip velocity, task frame | m/s |
| $R,\ \omega_e$ | `R`, `w_e` | pen orientation and angular velocity, world | –, rad/s |
| $J,\ \dot J\dot q$ | `J`, `Jdot_qd` | 6×6 geometric Jacobian at `pen_tip`, and its bias term | – |
| $f$ | `f` | measured force the pen exerts **on** the surface, world | N |
| $f_t$ | `f_t` | the same force in the task frame; $f_{t,3}$ = `f_t[2]` > 0 when pressing | N |
| $f_d$ | `args.fd` (`F_D`) | desired normal force | N |
| $\Delta f$ | `df` | force error $f_d - f_{t,3}$ | N |
| $z_c,\ \dot z_c$ | `z_c`, `zd_c` | compliant reference position/velocity along $t_3$ (force loop state) | m, m/s |
| $k_{fp},\ k_{fi}$ | `k_fp`, `k_fi` | force-loop P and I gains | m/N, m/(N·s) |
| $x_{plan}, v_{plan}, a_{plan}$ | `x_plan`, `v_plan`, `a_plan` | planned motion (task frame) | m, m/s, m/s² |
| $x_{ref}, v_{ref}, a_{ref}$ | `x_ref`, `v_ref`, `a_ref` | combined reference for the inner loop | m, m/s, m/s² |
| $\omega_m$ | `args.wm` (`W_M`) | inner-loop bandwidth | rad/s |
| $K_{Pm},\ K_{Dm}$ | `K_Pm`, `K_Dm` | inner-loop gains $\omega_m^2,\ 2\omega_m$ | 1/s², 1/s |
| $a_t,\ a_p,\ a_o$ | `a_t`, `a_p`, `a_o` | commanded tip acceleration (task / world) and angular acceleration | m/s², rad/s² |
| $e_o$ | `orientation_error(R, R_d)` | orientation error | rad |
| $\ddot q_{cmd}$ | `qdd_cmd` | commanded joint acceleration | rad/s² |
| $M,\ h_{bias}$ | `M_full[arm, arm]`, `data.qfrc_bias[arm]` | inertia matrix; Coriolis + gravity torques | – , N·m |
| $u$ | `data.ctrl` | joint torques sent to the motors | N·m |
| $\tau$ | `tau`, `tau_p` | time since the current **phase** started (not a torque!) | s |
| $\Delta t$ | `dt` | control and physics time step (1 ms) | s |

---

## 3. Step 0: the task frame

`task_frame(p_e, t)` returns $(R_t, o_t)$. It is the **only** function that knows the surface is flat;
replacing it is all you need for a curved surface. For the table:

$$
R_t = \begin{bmatrix} t_1 & t_2 & t_3 \end{bmatrix}
    = \begin{bmatrix} 1 & 0 & 0 \\ 0 & -1 & 0 \\ 0 & 0 & -1 \end{bmatrix},
\qquad o_t = (0,\ 0.45,\ 0.20)\ \text{m}
$$

($o_t$ is the constant `TABLE_TOP_NOMINAL`.)

- $t_1$ = world $x$ (drawing direction), $t_3$ = world $-z$ (**into** the surface), so a pressing force
  is positive along $t_3$.
- $t_2 = -y$ (not $+y$) so that $\det R_t = +1$: a proper rotation, not a mirror.
- $o_t$ is what the planner *believes* about the table (like a CAD model). The real table may be
  elsewhere (`--surface-offset`); the controller copes because $t_3$ is force-controlled.

Any world vector $w$ becomes task coordinates with $R_t^\top w$, and back with $R_t\, w_t$.

---

## 4. Step 1: the selection matrix

$$
S = \begin{cases}
\operatorname{diag}(0,\,0,\,1) & \text{in hybrid phases (hold, draw, hold2): } t_3 \text{ force-controlled} \\
0_{3\times 3} & \text{in motion phases (move, approach, lift)}
\end{cases}
$$

$I-S$ selects the motion-controlled axes. Orientation is always motion-controlled.

---

## 5. Step 2: sensing

Positions and velocities, converted to the task frame:

$$
x_{e,t} = R_t^\top (p_e - o_t), \qquad
v_{e,t} = R_t^\top J_p\,\dot q, \qquad
\omega_e = J_o\,\dot q
$$

where $J = \begin{bmatrix} J_p \\ J_o \end{bmatrix}$ (`jacp`, `jacr` from `mj_jacSite`).

The **force** comes from the simulated wrist F/T sensor at `attachment_site`, never from the contact
solver (that one is used only for evaluation plots). The raw reading $f_s$ is in the sensor frame:

$$
f = R_{ft}\, f_s - f_{tare}, \qquad f_t = R_t^\top f
$$

- $R_{ft}$ = `data.site_xmat[ft_site]`; $f_{tare}$ = `tare`, measured once at the start while holding
  still in free space (it removes the weight of the pen and the last wrist link).
- Sign convention: $f$ is the force the pen exerts **on** the surface. Pressing down gives
  $f_z < 0$ in the world and $f_{t,3} > 0$ in the task frame.
- The reading is one time step old (computed by the previous `mj_step2`), like a real sensor.

---

## 6. Step 3: the force loop (along $t_3$ only)

The force loop moves a **compliant reference position** $z_c$ along $t_3$ until the measured force
equals $f_d$. It is a PI controller written in **rate (velocity) form**:

$$
\Delta f = f_d - f_{t,3}
$$

$$
\dot z_c = k_{fp}\,\frac{\Delta f_k - \Delta f_{k-1}}{\Delta t} + k_{fi}\,\Delta f_k,
\qquad
\dot z_c \leftarrow \operatorname{clip}\!\left(\dot z_c,\ -\dot z_{max},\ \dot z_{max}\right),
\qquad
z_c \leftarrow z_c + \dot z_c\,\Delta t
$$

with $\dot z_{max}$ = `args.max_speed`. Summing the rate form over time gives the familiar position form

$$
z_c = z_{c,0} + k_{fp}\,\Delta f + k_{fi} \int \Delta f\, dt .
$$

**Units.** $k_{fi}$ [m/(N·s)]: each newton of error moves $z_c$ at $k_{fi}$ metres per second
(0.002 → 2 mm/s per N). $k_{fp}$ [m/N]: each newton of error shifts $z_c$ by $k_{fp}$ metres.

**Anti-windup.** $z_c$ *is* the integral. Clipping $\dot z_c$ (like the speed limit in UR's force mode)
means the integral can never run away faster than $\dot z_{max}$, so no separate anti-windup is needed.

**Bumpless transfer** (at touchdown, in the `approach` branch): $z_c \leftarrow x_{e,t,3}$ (start at the
real tip), the integral starts at zero, and $\Delta f_{k-1} \leftarrow \Delta f_k$ (`df_prev = df`) so the
P term gives no kick on the first step.

### Why the force settles at exactly $f_d$

At steady state $\dot z_c = 0$, which with $k_{fp}$ = 0 means $k_{fi}\,\Delta f = 0$, i.e.

$$
f_{t,3} = f_d .
$$

Neither the surface stiffness $K_f$ nor the surface height appears in this condition. They only
decide *where* $z_c$ ends up and *how fast* it gets there. Compare with compliance control, where the
force is $K_P$ times the (unknown) penetration and changes with both.

### Speed and stability of the force loop

If the tip tracks $z_c$ well and the environment acts like a spring of stiffness $k_{env}$ above the
surface height $s$, then $f_{t,3} \approx k_{env}(z_c - s)$ and

$$
\dot z_c = k_{fi}\big(f_d - k_{env}(z_c - s)\big)
\quad\Rightarrow\quad
\text{time constant } T_f = \frac{1}{k_{fi}\,k_{env}} .
$$

| Environment | $k_{env}$ | $T_f$ with $k_{fi}$ = 0.002 |
|---|---|---|
| springy plate | $K_f$ = 1000 N/m | 0.5 s |
| plate + spring tip in series | $\left(\tfrac{1}{K_f} + \tfrac{1}{k_{tip}}\right)^{-1}$ = 500 N/m | 1 s (use `--hold-time 3`) |
| rigid table | very large | very fast, limited by the 1 ms step and sensor delay |

The stiffest surface sets the limit: $k_{fi}$ = 0.01 already oscillated on the rigid table.
$k_{fp}$ is 0 because the P term reacts to every 1 ms jump of the force signal multiplied by
$1/\Delta t$ = 1000; even $k_{fp}$ = $10^{-4}$ m/N bounced the pen off the rigid table.

---

## 7. Step 4: the combined reference

The selection matrix picks, axis by axis, either the planned motion or the force loop's output:

$$
x_{ref} = (I - S)\,x_{plan} + S\begin{bmatrix}0\\0\\z_c\end{bmatrix}, \qquad
v_{ref} = (I - S)\,v_{plan} + S\begin{bmatrix}0\\0\\\dot z_c\end{bmatrix}, \qquad
a_{ref} = (I - S)\,a_{plan}
$$

In the force direction the reference acceleration is zero. In motion phases ($S = 0$) this is just the
planned motion.

---

## 8. Step 5: inner motion loop and inverse dynamics

**Task-space acceleration command** (a PD on the reference plus feed-forward), in the task frame, then
rotated to the world:

$$
a_t = a_{ref} + K_{Dm}\,(v_{ref} - v_{e,t}) + K_{Pm}\,(x_{ref} - x_{e,t}),
\qquad a_p = R_t\, a_t
$$

with $K_{Pm} = \omega_m^2$, $K_{Dm} = 2\omega_m$ (critically damped, bandwidth $\omega_m$ = 60 rad/s).

**Orientation** (keep the pen along $t_3$):

$$
a_o = K_{Pm}\, e_o - K_{Dm}\,\omega_e, \qquad
e_o = \tfrac{1}{2}\sum_{i=1}^{3} r_i \times r_{d,i}
$$

where $r_i$, $r_{d,i}$ are the columns of $R$ and of the desired orientation $R_d = R_t R_{rel}$
(`R_t @ R_rel`; `R_rel` is the pen's starting orientation relative to the task frame).

**Joint accelerations** by inverting the differential kinematics
$\begin{bmatrix} a_p \\ a_o \end{bmatrix} = J\ddot q + \dot J \dot q$:

$$
\ddot q_{cmd} = J^{\#}\!\left(\begin{bmatrix} a_p \\ a_o \end{bmatrix} - \dot J\dot q\right),
\qquad
J^{\#} = J^\top\!\left(J J^\top + \lambda^2 I\right)^{-1}
$$

`dls_solve` uses $\lambda$ = 0 (exact inverse) unless the smallest singular value of $J$ drops below
0.05, i.e. damped least squares only near singularities. $\dot J\dot q$ comes from `mj_jacDot`.

**Joint torques** (Villani Eq. 3.17):

$$
u = M(q)\,\ddot q_{cmd} + h_{bias}(q,\dot q) + J^\top \begin{bmatrix} f \\ 0 \end{bmatrix}
$$

- $M\ddot q_{cmd} + h_{bias}$ is computed-torque control: it makes the arm behave like a unit mass in
  every task direction.
- $J^\top [f;\,0]$ cancels the measured contact force (including friction along the surface).
- Together, each motion axis then obeys
  $\ddot e + K_{Dm}\dot e + K_{Pm} e = 0$ with $e = x_{ref} - x_{e,t}$, a stiff, well-damped tracker. That
  is why the tracking error along the letter is only about 0.01–0.03 mm.

---

## 9. Step 6: phases (a guarded move, then hybrid, then lift)

Each phase defines `plan(τ)`, the planned position in task coordinates as a function of the time
$\tau$ since the phase started. `reference_derivatives(plan, τ)` turns it into
$x_{plan}, v_{plan}, a_{plan}$ by central finite differences. Smooth motions use the min-jerk profile

$$
s(\sigma) = 10\sigma^3 - 15\sigma^4 + 6\sigma^5, \qquad \sigma = \tau / T \in [0, 1]
$$

(`min_jerk`), which starts and ends with zero velocity and acceleration.

| Phase | $S$ | Plan along $t_1, t_2$ | Along $t_3$ | Ends when |
|---|---|---|---|---|
| `move` | 0 | min-jerk to the hover point above `path(0)` | to $-$`HOVER` (3 cm above the **nominal** table) | `MOVE_TIME` + `MOVE_SETTLE` |
| `approach` | 0 | hold | descend at `APPROACH_SPEED` (1 cm/s) | $f_{t,3}$ > `TOUCH_THRESHOLD` (0.5 N) → **bumpless switch** |
| `hold` | diag(0,0,1) | hold at `path(0)` | force loop | `HOLD_TIME` |
| `draw` | diag(0,0,1) | `path(τ)` | force loop | `path_time` |
| `hold2` | diag(0,0,1) | hold at `path(path_time)` | force loop | `HOLD_TIME` |
| `lift` | 0 | hold | min-jerk up to $-$`LIFT_HEIGHT` | `LIFT_TIME` + `LIFT_SETTLE` |

The `approach` phase is a **guarded move**: it finds the surface by force, not by knowing its height.
If nothing is touched within `MAX_SEARCH`, the run stops with an error.

---

## 10. Writing letters: `hybrid_shapes.py`

The controller only needs the motion along the surface as a function of time:
`path(τ)` $\to (t_1, t_2)$. `run(args, path, path_time)` accepts any such function; without one it
draws the straight line (`straight_line`).

**Letters are strokes made of primitives.** On the "paper", $u$ points right and $v$ points away from
the robot (world $x$ and $y$). Each primitive returns its length $L$ and a point as a function of the
arc length $s \in [0, L]$:

$$
\texttt{line}(p_0, p_1):\ p(s) = p_0 + \frac{s}{L}(p_1 - p_0), \qquad
\texttt{arc}(c, r, \alpha_0, \alpha_1):\ p(s) = c + r\begin{bmatrix}\cos(\alpha_0 \pm s/r)\\ \sin(\alpha_0 \pm s/r)\end{bmatrix}
$$

- **Z** = 3 strokes (one per straight segment). The pen **stops at each corner**, still pressing, for
  `STROKE_PAUSE`. A sharp corner taken at speed would need infinite acceleration.
- **S** = 1 stroke of two arcs (radius $r$ = `LETTER_HEIGHT`/4) that meet with the same tangent, so it
  is drawn without stopping. Many short straight segments would kink at every waypoint and cause
  acceleration spikes; arcs avoid that.

**Timing law** (`make_path`): stroke $k$ with length $L_k$ takes $T_k = L_k / v_{avg}$
(`DRAW_SPEED`), and the pen moves along it with a min-jerk profile in arc length:

$$
s(\tau) = L_k\; s\!\left(\frac{\tau - \tau_{0,k}}{T_k}\right), \qquad
\text{peak speed} = 1.875\, v_{avg}
$$

**Paper → task coordinates:** $t_1 = u$, $t_2 = -v$ (because $t_2 = -y$).

**Checking the result** (`plot`, `shape_errors`):
- a top view of the paper: the **ink** (tip positions where the contact force > `INK_THRESHOLD`)
  over the dashed intended letter, coloured by contact force;
- the **shape error**: for each inked point, the distance to the nearest point of the intended letter;
- **ink coverage**: the fraction of the drawing time the pen was really touching;
- `--view` draws the same ink trail live in the MuJoCo viewer.

---

## 11. Optional hardware: the spring-loaded tip (`--spring-tip`)

At high writing speed, friction (coefficient 1.0, the MuJoCo default) makes the pen **hop off the
surface for 1–3 ms** at a time. That is far faster than the force loop ($T_f$ ≈ 0.5 s) and even than the
inner loop. Raising `--kfp` or `--wm` made it *worse*, because then the whole arm's inertia has to
follow every bump.

The fix is mechanical: `add_spring_tip(spec)` moves the pen's contact sphere onto a 5 g body that slides
along the pen axis on a spring ($k_{tip}$ = `SPRING_TIP_K` = 1000 N/m, damping `SPRING_TIP_DAMPING`).
Only those 5 g have to follow the surface. The `pen_tip` **site** that the controller measures stays on
the rigid pen, so the controller does not know about the spring, just like a real robot holding a
spring-loaded tool. The scene XML files are not modified (the change is made with `MjSpec` at load time).

Fast S (4.2 s, peak 94 mm/s), measured in this project:

| Setup | Mean force while drawing | Ink coverage |
|---|---|---|
| springy plate, rigid tip | 4.92 N (std 1.61) | 94.4% |
| springy plate, spring tip, `--hold-time 3` | 4.96 N (std 0.25) | 99.9% |
| rigid table, rigid tip | 5.05 N (std 4.69, max 23.9 N) | 74.1% |
| rigid table, spring tip | 4.92 N (std 0.66, max 5.6 N) | 99.0% |

---

## 12. Parameters and recommended settings

All user parameters are in the boxed **USER PARAMETERS** blocks at the top of
[hybrid_line.py](hybrid_line.py) (sections A–G) and [hybrid_shapes.py](hybrid_shapes.py). Values marked
`[--flag]` can also be set on the command line; `hybrid_shapes.py` accepts all of `hybrid_line.py`'s
flags (`python hybrid_shapes.py -h`).

| What | Recommended | Why |
|---|---|---|
| `--kfi` | 0.002 m/(N·s) | stable on both surfaces; 0.01 oscillates on the rigid table |
| `--kfp` | 0 | any value ≥ $10^{-4}$ m/N bounces off the rigid table |
| `--wm` | 60 rad/s | stiff tracking; 120 made friction hopping worse |
| `--spring-tip` | on, for fast writing | absorbs the 1–3 ms friction hops |
| `--hold-time` | 3 s with the spring tip | the force loop is slower with two springs in series |
| `--max-speed` | 0.02 m/s | limits how fast $z_c$ may move; also the anti-windup |

---

## 13. Known simplifications

- **Friction** is real in the model (`condim="3"`, coefficient 1.0). Some older comments in
  `compliance_line.py` and `scene_line.xml` still say "frictionless"; they are wrong.
- **Sensor delay:** the F/T reading is one step (1 ms) old; the force compensation $J^\top f$ uses it too.
- **Perfect model:** the inner loop uses MuJoCo's exact $M$ and $h_{bias}$. A real robot has model errors
  (see `admittance_line.py --model-error` for how that affects things).
- **Flat surface:** only `task_frame` knows the surface shape. For a curved surface, $R_t$ changes along
  the path, and the velocity transformation would need an extra $\dot R_t$ term, which is ignored here.
