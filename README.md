# Output-Feedback Impedance Control of a 2-DOF Robot Arm

ECE 717 course project. We model a two-link arm moving in a vertical plane, find
all its equilibria, linearize it at an arbitrary one, analyze the open loop
(stability, controllability, observability), and design a linear output-feedback
controller (LQR gain + Kalman filter) that holds the arm at a target pose and lets
it yield to pushes like a spring of prescribed stiffness, using only the measured
joint angles. Every prediction is tested on the full nonlinear model.

## The system

| | |
|---|---|
| Plant | two links, point masses `m1 = m2 = 1 kg` at the tips, `l1 = l2 = 1 m`, `g = 9.81 m/s^2`; angles are zero when the arm hangs straight down |
| Control input | motor torques `u = [tau1, tau2]` (one motor per joint) |
| Disturbance input | external torque `w` at the joints (contact, a push) |
| State | `x = [theta1, theta2, theta1_dot, theta2_dot]` |
| Output | joint angles `y = [theta1, theta2]` (velocities are not measured) |
| Target | `theta_d = (pi/3, pi/3)`, held by `u_bar = -tau_g(theta_d)` plus feedback |
| Controller | `u = u_bar + K dx_hat`; `K` from LQR (Bryson's rule), `dx_hat` from a Kalman filter on the model augmented with `w` |

## Main results

- Every configuration is an equilibrium with the constant torque `u_bar = -tau_g(theta_bar)`; the linearization at any of them is `A = [0 I; M^-1 G 0]`, `B = E = [0; M^-1]`, `C = [I 0]`.
- Hanging pose, motors off: eigenvalues `±j2.40`, `±j5.79` (distinct, so 1x1 Jordan blocks) — Lyapunov stable, not asymptotically stable. The linearization theorem is inconclusive; the total energy is a Lyapunov function with `Vdot = 0` for the nonlinear arm.
- Target pose with constant torque: eigenvalues `±2.29`, `±j2.29` — unstable, so feedback is required.
- `[B AB]` and `[C; CA]` are invertible at every pose: controllable and observable everywhere. The augmented model `(A_a, C_a)` with the external torque as a state is observable (PBH test).
- LQR gives closed-loop eigenvalues `-3.47±j3.12, -11.0, -24.0` and static stiffness `S = -(G + K1) ≈ 100 I N·m/rad`; the Kalman filter's eigenvalues are `-6.47±j11.2, -12.9, -14.9±j25.8, -29.8`. By the separation principle and the linearization theorem the target is locally exponentially stable for the nonlinear closed loop.
- Nonlinear simulation with encoder noise: a `(5, -3) N·m` push deflects the joints by `(49.3, -31.3) mrad` vs `S^-1 w = (49.0, -31.3) mrad`, and the filter estimates the push as `(5.03, -3.00) N·m`. A filter without the torque state makes the arm about half as stiff. The nonlinear–linear difference grows as the square of the initial offset.

## Files

| File | What it does |
|---|---|
| `arm.py` | The model: `M`, Coriolis vector `c`, `tau_g`, its Jacobian `G`, `f(x, u, w)`, equilibria and linearization, plus an independent energy-based derivation used for checking |
| `lqg.py` | LQR gain, Kalman filter (plain and augmented with `w`), closed-loop matrices, fixed-step RK4 simulator of plant + filter + control law |
| `verify.py` | Checks the model, linearization, open-loop analysis and design, and prints every number in Secs. III–V of the paper |
| `sim_openloop.py` | Open-loop scenarios (Fig. 2): hanging release with motors off; target pose with constant torque |
| `sim_closedloop.py` | Closed-loop scenarios: push response (Fig. 3), large offsets (Fig. 4), filter comparison (Table I), gravity-model error |
| `plotstyle.py` | Shared figure style |
| `results/*.txt` | Saved output of the scripts; the paper's numbers come from these |
| `figures/*.pdf` | Figures used by `main.tex` (`*.png` are previews) |
| `main.tex` | The report (IEEE conference format); `mybibfile.bib`, `ieeeconf.cls` and `IEEEtran.bst` are needed to build it |

## Running

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python verify.py > results/verify.txt                  # PASS/FAIL checks + all design numbers
.venv/bin/python sim_openloop.py > results/openloop_results.txt  # writes figures/openloop.pdf
.venv/bin/python sim_closedloop.py > results/closedloop_results.txt  # writes figures/push.pdf, figures/offsets.pdf
```

## Building the report

```sh
latexmk -pdf main.tex
```

This needs a LaTeX installation with BibTeX. `ECE_717_Impedance_control.pdf` is a copy of the resulting `main.pdf`.
