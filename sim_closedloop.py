"""Closed-loop simulations of main.tex Sec. VI (Figs. 3-4, Table I).

Each scenario is run twice with the same controller (LQR gain K + Kalman filter L):
  nonlinear: the plant is the full model xdot = f(x, u, w)
  linear:    the plant is its linearization at x_bar, dx' = A dx + B du + E w
Both are integrated with fixed-step RK4 (1 ms). Encoder noise is added where stated.

Run:  python sim_closedloop.py > results/closedloop_results.txt
Writes figures/push.pdf, figures/offsets.pdf (and .png).
"""
import os

import numpy as np

import arm
import lqg
from plotstyle import plt, save, COL_W, PAGE_W, BLUE, ORANGE, GREEN, INK, INK2

os.makedirs("figures", exist_ok=True)
np.set_printoptions(precision=4, suppress=True)

d = lqg.design()
th_d = d.th_d
x_bar = np.r_[th_d, 0.0, 0.0]
W_BAR = np.array([5.0, -3.0])
T_ON, T_OFF = 1.0, 4.0
push = lambda t: W_BAR if T_ON <= t < T_OFF else np.zeros(2)
sig = lqg.SIGMA_N
print(f"theta_d = {th_d}, u_bar = {d.u_bar}, encoder noise std per sample = {sig:.1e} rad")
print(f"eig(A+BK) = {np.sort_complex(np.linalg.eigvals(d.A + d.B @ d.K))}")
print(f"eig(Aa+LCa) = {np.sort_complex(np.linalg.eigvals(d.Aa + d.L @ d.Ca))}")

# 1. push response --------------------------------------------------------------
T = 7.0
t, Xn, Zn, Un, Wt = lqg.simulate(d, x_bar, T, w=push, noise_std=sig, seed=1)
_, Xl, Zl, Ul, _ = lqg.simulate(d, x_bar, T, w=push, linear=True)
dth_n, dth_l = Xn[:, :2] - th_d, Xl[:, :2] - th_d
pred = np.linalg.solve(d.S, W_BAR)
win = (t >= 3.5) & (t < T_OFF)
print("\n[push] w_bar =", W_BAR, f"N m on [{T_ON}, {T_OFF}) s")
print("  predicted static deflection S^-1 w_bar =", pred)
print("  nonlinear mean deflection on [3.5, 4) s =", dth_n[win].mean(axis=0))
print("  linear deflection at t = 4 s          =", dth_l[np.searchsorted(t, T_OFF) - 1])
print("  w_hat mean on [3.5, 4) s (nonlinear)  =", Zn[win, 4:].mean(axis=0))
print("  peak |dtheta| nonlinear =", np.abs(dth_n).max(axis=0), " linear =", np.abs(dth_l).max(axis=0))
print(f"  max |dtheta_NL - dtheta_lin| = {np.abs(dth_n - dth_l).max():.2e} rad "
      f"({100 * np.abs(dth_n - dth_l).max() / np.abs(dth_n).max():.1f}% of the peak deflection)")
print(f"  max |thetadot_hat - thetadot| (nonlinear, t > 0.2 s) = "
      f"{np.abs(Zn[t > 0.2, 2:4] - Xn[t > 0.2, 2:4]).max():.3f} rad/s")
on = (t >= T_ON) & (t < T_OFF)
for name, Z in (("linear", Zl), ("nonlinear", Zn)):
    ts = [t[on][np.abs(Z[on, 4 + j] - W_BAR[j]) > 0.1 * abs(W_BAR[j])][-1] - T_ON for j in range(2)]
    print(f"  {name}: w_hat stays within 10% of w_bar from {np.round(ts, 3)} s after the push starts")
for name, D in (("linear", dth_l), ("nonlinear", dth_n)):
    err_after = np.linalg.norm(D, axis=1)
    j = np.where((t > T_OFF) & (err_after > 0.02 * np.linalg.norm(pred)))[0]
    print(f"  {name}: |dtheta| stays below 2% of |S^-1 w_bar| from "
          f"{t[j[-1]] - T_OFF if len(j) else 0:.2f} s after release")
print("  peak |u - u_bar| nonlinear =", np.abs(Un - d.u_bar).max(axis=0))

fig, axs = plt.subplots(1, 3, figsize=(PAGE_W, 1.95), constrained_layout=True)
ax = axs[0]
for jj, col in enumerate((BLUE, ORANGE)):
    ax.plot(t, 1e3 * dth_n[:, jj], color=col, lw=1.0, label=fr"$\delta\theta_{jj+1}$ nonlinear")
    ax.plot(t, 1e3 * dth_l[:, jj], color=INK, ls=(0, (3, 2)), lw=0.9,
            label="linear prediction" if jj == 0 else None)
    ax.hlines(1e3 * pred[jj], T_ON, T_OFF, color=INK2, ls=":", lw=1.0,
              label=r"$\mathbf{S}^{-1}\bar{\mathbf{w}}$" if jj == 0 else None)
ax.set_xlabel("time (s)"); ax.set_ylabel("deflection (mrad)")
ax.set_title(r"(a) joint deflection $\delta\boldsymbol{\theta}=\boldsymbol{\theta}-\boldsymbol{\theta}_d$")
ax.legend(loc="upper center", ncol=2, handlelength=1.6, columnspacing=0.8, borderaxespad=0.0)
ax.set_xlim(0, T); ax.set_ylim(-60, 110); ax.set_yticks([-50, 0, 50])
ax = axs[1]
for jj, col in enumerate((BLUE, ORANGE)):
    ax.plot(t, Wt[:, jj], color=INK, lw=0.9, label=r"true $\mathbf{w}$" if jj == 0 else None)
    ax.plot(t, Zn[:, 4 + jj], color=col, lw=1.0, label=fr"$\hat w_{jj+1}$")
ax.set_xlabel("time (s)"); ax.set_ylabel(r"torque (N$\cdot$m)")
ax.set_title(r"(b) external torque and its estimate $\hat{\mathbf{w}}$")
ax.legend(loc="upper right", handlelength=1.6, borderaxespad=0.0)
ax.set_xlim(0, T); ax.set_ylim(-5, 8.5)
ax = axs[2]
ax.plot(t, Xn[:, 3], color=INK, lw=0.9, label=r"true $\dot\theta_2$")
ax.plot(t, Zn[:, 3], color=GREEN, lw=1.0, ls=(0, (3, 1.5)), label=r"estimate $\hat{\dot\theta}_2$")
ax.set_xlabel("time (s)"); ax.set_ylabel("rad/s")
ax.set_title(r"(c) elbow velocity, estimated from angles")
ax.legend(loc="upper right", borderaxespad=0.0)
ax.set_xlim(0, T); ax.set_ylim(-0.6, 0.85)
save(fig, "push")

# 2. large initial offsets (noise-free) ----------------------------------------
direction = np.array([-1.0, -1.0]) / np.sqrt(2)      # toward the hanging pose
amps_plot = (0.1, 0.5, 1.0)
amps_grid = np.geomspace(0.01, 1.5, 12)
To = 4.0
traj, maxdiff = {}, []
print("\n[offsets] start at rest at theta_d + a*(-1,-1)/sqrt2, filter state zhat(0) = 0, no noise")
for a in sorted(set(amps_plot) | set(np.round(amps_grid, 6))):
    x0 = np.r_[th_d + a * direction, 0.0, 0.0]
    t2, Xa, _, Ua, _ = lqg.simulate(d, x0, To)
    _, Xb, _, _, _ = lqg.simulate(d, x0, To, linear=True)
    diff = np.abs(Xa[:, :2] - Xb[:, :2]).max()
    if a in amps_plot:
        traj[a] = (t2, Xa, Xb)
    if np.any(np.isclose(a, amps_grid)):
        maxdiff.append((a, diff))
    print(f"  a = {a:.4f} rad: max|theta_NL - theta_lin| = {diff:.4f} rad ({100 * diff / a:.1f}% of a), "
          f"final |dtheta| = {np.linalg.norm(Xa[-1, :2] - th_d):.1e}, peak |u - u_bar| = "
          f"{np.abs(Ua - d.u_bar).max():.0f} N m")
md = np.array(maxdiff)
slope = np.polyfit(np.log(md[:6, 0]), np.log(md[:6, 1]), 1)[0]
print(f"  log-log slope of max difference vs a (a <= {md[5, 0]:.2f}): {slope:.2f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COL_W, 1.75), constrained_layout=True,
                               gridspec_kw={"width_ratios": [1.35, 1]})
cols = {0.1: BLUE, 0.5: GREEN, 1.0: ORANGE}
for a in amps_plot:
    t2, Xa, Xb = traj[a]
    ax1.plot(t2, (Xa[:, 1] - th_d[1]) / a, color=cols[a], lw=1.0, label=fr"$a={a:g}$")
ax1.plot(t2, (traj[0.1][2][:, 1] - th_d[1]) / 0.1, color=INK, ls=(0, (3, 2)), lw=0.9,
         label="linear")
ax1.set_xlim(0, 1.0); ax1.set_xlabel("time (s)")
ax1.set_ylabel(r"$\delta\theta_2(t)/a$")
ax1.set_title("(a) elbow response")
ax1.legend(loc="lower right", handlelength=1.4)
ref = md[0, 1] * (md[:, 0] / md[0, 0])**2
ax2.loglog(md[:, 0], ref, color=INK2, lw=0.9, label=r"$\propto a^2$")
ax2.loglog(md[:, 0], md[:, 1], "o", color=BLUE, ms=3.5, label="sim.")
ax2.set_xlabel(r"offset $a$ (rad)"); ax2.set_ylabel("rad")
ax2.set_title("(b) max. difference")
ax2.legend(loc="upper left", handlelength=1.2, borderaxespad=0.0)
save(fig, "offsets")

# 3. filter comparison (Table I) ------------------------------------------------
print("\n[table] filter variants (same LQR gain); push w_bar for 6 s; noise-only run for RMS torque")
rows = [("plain", 1e-3), ("augmented", 1e-2), ("augmented", 1e-1), ("augmented", 1.0)]
for kind, qw in rows:
    dv = lqg.design(q_w=qw, augmented=(kind == "augmented"))
    slow = np.linalg.eigvals(dv.Aa + dv.L @ dv.Ca).real.max()
    ts, Xs, Zs, _, _ = lqg.simulate(dv, x_bar, 7.0, w=lambda t: W_BAR if t >= 1.0 else np.zeros(2))
    defl = Xs[-1, :2] - th_d
    tq, Xq, Zq, Uq, _ = lqg.simulate(dv, x_bar, 6.0, noise_std=sig, seed=2)
    rms = np.sqrt(np.mean((Uq[tq >= 1.0] - dv.u_bar)**2, axis=0))
    print(f"  {kind:9s} q_w={qw:g}: slowest observer eig Re = {slow:.2f}; static deflection "
          f"(NL sim) = {1e3 * defl} mrad (linear DC gain {1e3 * dv.static_deflection(W_BAR)}); "
          f"RMS torque noise = {rms} N m")

# 4. error in the gravity model ---------------------------------------------------
p_hat = arm.Params(m2=0.9)
u_hat = arm.equilibrium_input(th_d, p_hat)
dtau = arm.tau_g(th_d) - arm.tau_g(th_d, p_hat)
tg, Xg, Zg, _, _ = lqg.simulate(d, x_bar, 6.0, u_bar=u_hat)
print("\n[gravity model] controller uses m2 = 0.9 kg (true 1 kg)")
print("  tau_g - tau_g_hat at theta_d =", dtau, " S^-1 (tau_g - tau_g_hat) =", np.linalg.solve(d.S, dtau))
print("  nonlinear steady deflection =", Xg[-1, :2] - th_d, " w_hat =", Zg[-1, 4:])
print("wrote figures/push.pdf, figures/offsets.pdf")
