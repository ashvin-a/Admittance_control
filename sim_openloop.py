"""Open-loop scenario (main.tex Sec. III-C): release the arm with the motors off.

Compares the full nonlinear model (Eq. 3, u = 0) with its linearization about the
hanging equilibrium (Eq. 4) for a small and a large release.
Run:  .venv/bin/python sim_openloop.py > results/openloop_results.txt
Writes figures/openloop.png.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

import arm

os.makedirs("figures", exist_ok=True)

BLUE, ORANGE = "#2a78d6", "#eb6834"
BLUE_D, ORANGE_D = "#123f75", "#8a3210"   # darker shades for the linearized curves
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.8,
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "regular", "axes.titlecolor": INK,
    "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 150,
})

# linearization about the hanging equilibrium (x*, u*) = (0, 0), Eq. (5)
M0 = arm.M(np.zeros(2))
G = -arm.P.g * np.array([[(arm.P.m1 + arm.P.m2) * arm.P.l1 + arm.P.m2 * arm.P.l2, arm.P.m2 * arm.P.l2],
                         [arm.P.m2 * arm.P.l2, arm.P.m2 * arm.P.l2]])
A = np.block([[np.zeros((2, 2)), np.eye(2)], [np.linalg.solve(M0, G), np.zeros((2, 2))]])


def energy(x):
    p1, p2 = arm._positions(x[:2])
    return 0.5 * x[2:] @ arm.M(x[:2]) @ x[2:] + arm.P.g * (arm.P.m1 * p1[1] + arm.P.m2 * p2[1])


def release(th0, T, dt=0.005):
    """Nonlinear and linearized response from rest at theta = th0, u = 0."""
    x0 = np.array([*th0, 0.0, 0.0])
    t = np.arange(0, T, dt)
    sol = solve_ivp(lambda t, x: arm.f(x, np.zeros(2)), [0, T], x0, method="DOP853",
                    rtol=1e-10, atol=1e-12, dense_output=True)
    X = sol.sol(t)
    Phi = expm(A * dt)                                   # exact discretization of the linear model
    XL = np.empty_like(X)
    XL[:, 0] = x0
    for k in range(1, len(t)):
        XL[:, k] = Phi @ XL[:, k - 1]
    return t, X, XL


def slow_mode_frequency(t, th1):
    """Peak of the spectrum of theta_1 between 1 and 4 rad/s (the whole-arm swing)."""
    F = np.abs(np.fft.rfft(th1 * np.hanning(len(t))))
    w = 2 * np.pi * np.fft.rfftfreq(len(t), t[1] - t[0])
    band = (w > 1) & (w < 4)
    return w[band][np.argmax(F[band])]


print("=== Open loop (u = 0): release from rest, nonlinear vs linearization at the hanging equilibrium ===")
print(f"eig(A) = {np.sort_complex(np.linalg.eigvals(A))}")
releases = [(0.1, 0.0), (1.0, 0.0)]
T = 10.0
fig, axs = plt.subplots(2, 1, figsize=(5.4, 4.2), sharex=True)
for ax, th0 in zip(axs, releases):
    t, X, XL = release(th0, T)
    err = np.abs(X[:2] - XL[:2]).max()
    dE = np.ptp([energy(x) for x in X.T])
    print(f"release theta(0) = {th0}: max |nonlinear - linearized| over {T:.0f} s = {err:.4f} rad "
          f"({err / np.linalg.norm(th0):.1%} of release angle), energy drift {dE:.1e} J")
    for j, (c, cd) in enumerate([(BLUE, BLUE_D), (ORANGE, ORANGE_D)]):
        ax.plot(t, X[j], color=c, lw=2.4, label=rf"$\theta_{j+1}$ nonlinear")
        ax.plot(t, XL[j], color=cd, ls="--", lw=1.1, label=rf"$\theta_{j+1}$ linearized")
    ax.set_title(rf"released from $\theta_1 = {th0[0]:.1f}$ rad, $\theta_2 = 0$, motors off")
    ax.set_ylabel("joint angle (rad)")
axs[-1].set_xlabel("time (s)")
axs[-1].set_xlim(0, T)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
fig.savefig("figures/openloop.png", bbox_inches="tight")
plt.close(fig)

print("\n=== Swing frequency of the whole-arm mode (spectral peak of theta_1 over 120 s) ===")
for th0 in releases:
    t, X, XL = release(th0, 120.0)
    print(f"release {th0}: nonlinear {slow_mode_frequency(t, X[0]):.2f} rad/s, "
          f"linearized {slow_mode_frequency(t, XL[0]):.2f} rad/s")
