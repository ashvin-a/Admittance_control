"""Open-loop scenarios of main.tex Sec. IV (Fig. 2).

(a) Hanging equilibrium, motors off (u = 0): release from rest at theta = (a, 0)
    for a = 0.1 and 1.0 rad. Nonlinear model vs its linearization at x = 0.
    Also: f is odd at the hanging pose, so the linearization error is cubic in a.
(b) Target equilibrium theta_d with the constant holding torque u = u_bar:
    release from rest at theta_d + (0.01, 0). Nonlinear model vs linearization.

Run:  python sim_openloop.py > results/openloop_results.txt
Writes figures/openloop.pdf (and .png).
"""
import os

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

import arm
import lqg
from plotstyle import plt, save, COL_W, BLUE, ORANGE, INK

os.makedirs("figures", exist_ok=True)


def nonlinear(x0, u, T, dt=0.002):
    t = np.arange(0, T + dt / 2, dt)
    sol = solve_ivp(lambda t, x: arm.f(x, u), [0, T], x0, method="DOP853",
                    rtol=1e-11, atol=1e-12, t_eval=t)
    return t, sol.y.T


def linear(A, dx0, t):
    return np.array([expm(A * tk) @ dx0 for tk in t])


# (a) hanging, u = 0 ----------------------------------------------------------
A0, _, _ = arm.linearize(np.zeros(2))
T = 10.0
res = {}
for amp in (0.1, 1.0):
    x0 = np.array([amp, 0.0, 0.0, 0.0])
    t, Xn = nonlinear(x0, np.zeros(2), T)
    Xl = linear(A0, x0, t)
    res[amp] = (t, Xn, Xl)
    diff = np.abs(Xn[:, :2] - Xl[:, :2]).max()
    E = np.array([arm.energy(x) for x in Xn])
    print(f"(a) release {amp} rad: max|theta_NL - theta_lin| over {T:.0f} s = {diff:.4f} rad "
          f"({100 * diff / amp:.1f}% of release); energy drift {np.ptp(E):.1e} J")
    # dominant frequency of theta1 (zero-padded FFT)
    for name, X in (("NL", Xn), ("lin", Xl)):
        sig = X[:, 0] - X[:, 0].mean()
        nfft = 1 << 18
        F = np.abs(np.fft.rfft(sig, nfft)); fr = np.fft.rfftfreq(nfft, t[1] - t[0]) * 2 * np.pi
        print(f"    {name}: dominant frequency of theta1 = {fr[np.argmax(F)]:.2f} rad/s")

# f(-x, 0, 0) = -f(x, 0, 0): no second-order Taylor terms at the hanging pose, so the
# error of the linearization is third order and grows 8x when the release angle doubles
rng = np.random.default_rng(0)
odd = max(np.abs(arm.f(-x, np.zeros(2)) + arm.f(x, np.zeros(2))).max()
          for x in rng.uniform(-3, 3, (500, 4)))
print(f"(a) max |f(-x,0,0) + f(x,0,0)| over 500 random states = {odd:.1e} (f is odd)")
for amp in (0.05, 0.1, 0.2):
    x0 = np.array([amp, 0.0, 0.0, 0.0])
    t, Xn = nonlinear(x0, np.zeros(2), T)
    Xl = linear(A0, x0, t)
    print(f"    release {amp:.2f} rad: max|theta_NL - theta_lin| over {T:.0f} s = "
          f"{1e3 * np.abs(Xn[:, :2] - Xl[:, :2]).max():.3f} mrad")

# (b) target, u = u_bar ------------------------------------------------------
th_d = lqg.TH_D
Ad, _, _ = arm.linearize(th_d)
ub = arm.equilibrium_input(th_d)
xb = np.r_[th_d, 0.0, 0.0]
dx0 = np.array([0.01, 0.0, 0.0, 0.0])
Tb = 3.0
tb, Xbn = nonlinear(xb + dx0, ub, Tb)
Xbl = linear(Ad, dx0, tb)
nn = np.linalg.norm(Xbn[:, :2] - th_d, axis=1)
nl = np.linalg.norm(Xbl[:, :2], axis=1)
nd = np.linalg.norm(Xbn[:, :2] - th_d - Xbl[:, :2], axis=1)
rel = nd / nl
i10 = np.argmax(rel > 0.1)
print(f"(b) target theta_d={np.round(th_d, 4)}, u_bar={np.round(ub, 3)}: release from +0.01 rad")
print(f"    linear growth rate (largest eigenvalue) = {np.linalg.eigvals(Ad).real.max():.3f} 1/s")
print(f"    |dtheta| at t=1 s: NL {nn[np.searchsorted(tb, 1.0)]:.4f}, lin {nl[np.searchsorted(tb, 1.0)]:.4f}")
print(f"    |dtheta_NL - dtheta_lin| exceeds 10% of |dtheta_lin| from t = {tb[i10]:.2f} s "
      f"(|dtheta_lin| = {nl[i10]:.3f} rad)")
for tk in (0.5, 1.0, 1.5):
    i = np.searchsorted(tb, tk)
    print(f"    t={tk}: |diff|/|dtheta_lin| = {rel[i]:.4f}, dtheta_lin = {np.round(Xbl[i, :2], 4)}")
print(f"    NL max |dtheta| over {Tb:.0f} s = {nn.max():.2f} rad")

# figure --------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(COL_W, 3.5), constrained_layout=True)
t, Xn, Xl = res[0.1]
ax1.plot(t, Xn[:, 0] / 0.1, color=BLUE, label=r"nonlinear, $a=0.1$ rad")
t, Xn1, _ = res[1.0]
ax1.plot(t, Xn1[:, 0] / 1.0, color=ORANGE, label=r"nonlinear, $a=1.0$ rad")
ax1.plot(t, Xl[:, 0] / 0.1, color=INK, ls=(0, (3, 2)), lw=1.0, label="linearization (any $a$)")
ax1.set_xlim(0, T); ax1.set_ylim(-1.15, 1.6)
ax1.set_xlabel("time (s)"); ax1.set_ylabel(r"$\theta_1(t)/a$")
ax1.set_title(r"(a) hanging equilibrium, $\mathbf{u}=\mathbf{0}$, released at $\boldsymbol{\theta}=(a,0)$")
ax1.legend(loc="upper center", ncol=2, borderaxespad=0.1, columnspacing=1.0)

ax2.semilogy(tb, nn, color=BLUE, label=r"$\|\delta\boldsymbol{\theta}\|$, nonlinear")
ax2.semilogy(tb, nl, color=INK, ls=(0, (3, 2)), lw=1.0, label=r"$\|\delta\boldsymbol{\theta}\|$, linearization ($\propto e^{2.29t}$)")
ax2.semilogy(tb[1:], nd[1:], color=ORANGE, lw=1.0, label="norm of the difference")
ax2.set_xlim(0, Tb); ax2.set_xlabel("time (s)")
ax2.set_ylabel("norm (rad)")
ax2.set_title(r"(b) target equilibrium, $\mathbf{u}=\bar{\mathbf{u}}$, released at $\boldsymbol{\theta}_d+(0.01,0)$")
ax2.set_ylim(1e-6, 20)
ax2.legend(loc="lower right")
save(fig, "openloop")
print("wrote figures/openloop.pdf")
