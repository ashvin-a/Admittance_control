"""Check the model, the linearization, the open-loop analysis and the controller
design, and print every number quoted in main.tex Secs. III-V.

Run:  python verify.py > results/verify.txt
"""
import numpy as np
from scipy.integrate import solve_ivp

import arm
import lqg
from arm import M, coriolis, tau_g, G, f, P

np.set_printoptions(precision=4, suppress=True, linewidth=120)
rng = np.random.default_rng(0)
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


def num_jac(fun, z0, eps=1e-6):
    z0 = np.asarray(z0, float)
    f0 = fun(z0)
    J = np.zeros((len(f0), len(z0)))
    for j in range(len(z0)):
        d = np.zeros(len(z0)); d[j] = eps
        J[:, j] = (fun(z0 + d) - fun(z0 - d)) / (2 * eps)
    return J


print("=== Model (Sec. III-A) ===")
errM = errG = errJ = 0.0
for _ in range(200):
    th = rng.uniform(-np.pi, np.pi, 2)
    errM = max(errM, np.abs(M(th) - arm.M_reference(th)).max())
    errG = max(errG, np.abs(tau_g(th) - arm.tau_g_reference(th)).max())
    errJ = max(errJ, np.abs(G(th) - num_jac(tau_g, th)).max())
check("M(theta) = sum m_i J_i^T J_i (kinetic energy)", errM < 1e-6, f"(max err {errM:.1e})")
check("tau_g(theta) = -dP/dtheta (potential energy)", errG < 1e-6, f"(max err {errG:.1e})")
check("G(theta) = d tau_g / d theta", errJ < 1e-6, f"(max err {errJ:.1e})")


def christoffel_force(th, thd, eps=1e-6):
    dM = np.zeros((2, 2, 2))  # dM[i, j, k] = dM_ij / dtheta_k
    for k in range(2):
        d = np.zeros(2); d[k] = eps
        dM[:, :, k] = (M(th + d) - M(th - d)) / (2 * eps)
    return np.array([sum(0.5 * (dM[i, j, k] + dM[i, k, j] - dM[j, k, i]) * thd[j] * thd[k]
                         for j in range(2) for k in range(2)) for i in range(2)])


errC = max(np.abs(christoffel_force(th, thd) - coriolis(th, thd)).max()
           for th, thd in (rng.uniform(-3, 3, (2, 2)) for _ in range(200)))
check("c(theta, thetadot) = Christoffel Coriolis/centrifugal force", errC < 1e-6, f"(max err {errC:.1e})")
print(f"example constants: a1={P.a1}, a2={P.a2}, a3={P.a3}, b1={P.b1}, b2={P.b2}")

print("\n=== Equilibria and linearization (Sec. III-C, III-D) ===")
errE = errL = 0.0
for _ in range(100):
    th = rng.uniform(-np.pi, np.pi, 2)
    xb, ub = np.r_[th, 0, 0], arm.equilibrium_input(th)
    errE = max(errE, np.abs(f(xb, ub)).max())
    A, B, E = arm.linearize(th)
    Ax = num_jac(lambda x: f(x, ub), xb)
    Bu = num_jac(lambda u: f(xb, u), ub)
    Ew = num_jac(lambda w: f(xb, ub, w), np.zeros(2))
    errL = max(errL, np.abs(Ax - A).max(), np.abs(Bu - B).max(), np.abs(Ew - E).max())
check("f([theta;0], -tau_g(theta), 0) = 0 for random theta", errE < 1e-12, f"(max {errE:.1e})")
check("A, B, E match numerical Jacobians at random equilibria", errL < 1e-6, f"(max err {errL:.1e})")

print("\n=== Hanging equilibrium, u_bar = 0 (Sec. IV-A) ===")
A0, B0, _ = arm.linearize(np.zeros(2))
print("M(0) =\n", M(np.zeros(2)), "\nG(0) =\n", G(np.zeros(2)))
print("A0 =\n", A0, "\nB0 =\n", B0)
ev0 = np.linalg.eigvals(A0)
print("eig(A0) =", np.sort_complex(ev0))
print("char poly coeffs of A0:", np.round(np.poly(A0), 4), " 4g =", 4 * P.g, " 2g^2 =", 2 * P.g**2)
sep = min(abs(a - b) for i, a in enumerate(ev0) for b in ev0[i + 1:])
check("eigenvalues of A0 are distinct (so every Jordan block is 1x1)", sep > 1e-3, f"(min gap {sep:.2f})")
check("eigenvalues of A0 are on the imaginary axis", np.abs(ev0.real).max() < 1e-12)

# Lyapunov function V = kinetic + potential energy
errVd = 0.0
for _ in range(500):
    x = np.r_[rng.uniform(-np.pi, np.pi, 2), rng.uniform(-5, 5, 2)]
    gradV = num_jac(lambda z: np.array([arm.energy(z)]), x)[0]
    errVd = max(errVd, abs(gradV @ f(x, np.zeros(2))))
check("Vdot = grad V . f(x, 0, 0) = 0 at random states", errVd < 1e-6, f"(max |Vdot| {errVd:.1e})")
idt = 0.0
for _ in range(200):
    th, thd = rng.uniform(-3, 3, 2), rng.uniform(-3, 3, 2)
    Mdot = num_jac(lambda q: M(q).ravel(), th) @ thd
    idt = max(idt, abs(thd @ coriolis(th, thd) - 0.5 * thd @ Mdot.reshape(2, 2) @ thd))
check("thd^T c = 1/2 thd^T Mdot thd", idt < 1e-6, f"(max err {idt:.1e})")
Vmin = min(arm.energy(np.r_[rng.uniform(-np.pi, np.pi, 2) * 0.999, rng.uniform(-3, 3, 2)])
           for _ in range(2000))
check("V > 0 on samples of S = {|th1|<pi, |th1+th2|<pi}", Vmin > 0, f"(min {Vmin:.2e})")
x0 = np.array([0.5, -0.8, 1.0, 0.5])
sol = solve_ivp(lambda t, x: f(x, np.zeros(2)), [0, 10], x0, rtol=1e-11, atol=1e-12)
dE = np.ptp([arm.energy(x) for x in sol.y.T])
check("energy constant along a 10 s trajectory with u = 0", dE < 1e-7, f"(drift {dE:.1e} J)")

print("\n=== Target equilibrium theta_d = (pi/3, pi/3) (Sec. IV-B) ===")
th_d = lqg.TH_D
Ad, Bd, Ed = arm.linearize(th_d)
print("theta_d =", th_d, " u_bar =", arm.equilibrium_input(th_d))
print("M(theta_d) =\n", M(th_d), "\nG(theta_d) =\n", G(th_d))
print("M^-1 G =\n", np.linalg.solve(M(th_d), G(th_d)))
print("A(theta_d) =\n", Ad, "\nB(theta_d) =\n", Bd)
evd = np.linalg.eigvals(Ad)
print("eig(A(theta_d)) =", np.sort_complex(evd), " (2g^2/7)^(1/4) =", (2 * P.g**2 / 7) ** 0.25)
print("char poly coeffs:", np.round(np.poly(Ad), 4), " 2g^2/7 =", 2 * P.g**2 / 7)
check("A(theta_d) has an eigenvalue with positive real part", evd.real.max() > 0)

print("\n=== Controllability / observability (Sec. IV-C) ===")
rc = ro = 10
for _ in range(200):
    th = rng.uniform(-np.pi, np.pi, 2)
    A, B, _ = arm.linearize(th)
    rc = min(rc, np.linalg.matrix_rank(np.hstack([B, A @ B])))
    ro = min(ro, np.linalg.matrix_rank(np.vstack([arm.C, arm.C @ A])))
check("rank [B AB] = 4 at 200 random poses", rc == 4)
check("rank [C; CA] = 4 at 200 random poses", ro == 4)
print("[B AB] at theta_d =\n", np.hstack([Bd, Ad @ Bd]))
Aa, Ba, Ca = lqg.augment(Ad, Bd, Ed, arm.C)
Oa = np.vstack([Ca @ np.linalg.matrix_power(Aa, k) for k in range(6)])
check("augmented (Aa, Ca) observable: rank O = 6", np.linalg.matrix_rank(Oa) == 6)
pbh = min(np.linalg.matrix_rank(np.vstack([Aa - lam * np.eye(6), Ca])) for lam in np.linalg.eigvals(Aa))
check("PBH: rank [Aa - lam I; Ca] = 6 at every eigenvalue of Aa", pbh == 6)
Gam = np.vstack([np.zeros((4, 2)), np.eye(2)])
Cw = np.hstack([np.linalg.matrix_power(Aa, k) @ Gam for k in range(6)])
check("(Aa, W^1/2) controllable (hence stabilizable)", np.linalg.matrix_rank(Cw) == 6)

print("\n=== LQR (Sec. V-B) ===")
d = lqg.design()
Q = np.diag([1 / lqg.D_TH**2] * 2 + [1 / lqg.D_V**2] * 2); R = np.eye(2) / lqg.D_U**2
print("Q = diag", np.diag(Q), " R = diag", np.diag(R))
K, Pc = lqg.lqr(Ad, Bd, Q, R)
print("K =\n", K)
check("LQR: P > 0", np.linalg.eigvalsh(Pc).min() > 0)
evK = np.linalg.eigvals(Ad + Bd @ K)
print("eig(A + BK) =", np.sort_complex(evK), " zeta =", np.round(-evK.real / abs(evK), 3))
check("A + BK Hurwitz", evK.real.max() < 0)
print("S = -(G(theta_d) + K1) =\n", d.S, " symmetric part:\n", (d.S + d.S.T) / 2)
print("sqrt(q_th / r) = D_U / D_TH =", lqg.D_U / lqg.D_TH)
s0 = lqg.D_U / lqg.D_TH
devS = np.linalg.norm(d.S - s0 * np.eye(2), 2)
print(f"||S - s0 I||_2 = {devS:.3f} N m/rad = {devS / s0:.4f} s0 (s0 = {s0:g});  "
      f"singular values of S = {np.linalg.svd(d.S, compute_uv=False)}")
check("(O2) tolerance ||S - s0 I||_2 <= 0.05 s0", devS <= 0.05 * s0)

print("\n=== Kalman filter (Sec. V-C) ===")
print("V = ", lqg.V_N, "I,  W = diag(0_4, q_w I) with q_w =", lqg.Q_W, " ratio", lqg.Q_W / lqg.V_N)
print("L =\n", d.L)
Wk = np.zeros((6, 6)); Wk[4:, 4:] = lqg.Q_W * np.eye(2)          # W >= 0 (only PSD)
Lk, Po = lqg.kalman(d.Aa, d.Ca, Wk, lqg.V_N * np.eye(2))
evPo = np.linalg.eigvalsh((Po + Po.T) / 2)
print(f"eig(P_o) from {evPo.min():.2e} to {evPo.max():.2e}")
check("Kalman: P_o > 0 although W is only PSD", evPo.min() > 0 and np.allclose(Lk, d.L))
evL = np.linalg.eigvals(d.Aa + d.L @ d.Ca)
print("eig(Aa + L Ca) =", np.sort_complex(evL))
check("Aa + L Ca Hurwitz", evL.real.max() < 0)

print("\n=== Closed loop (Sec. V-D) ===")
xb = np.r_[th_d, 0, 0]


def closed_loop_rhs(s):
    x, zh = s[:4], s[4:]
    u = d.u_bar + d.K @ zh[:4]
    dy = x[:2] - th_d
    return np.r_[f(x, u), d.Aa @ zh + d.Ba @ (d.K @ zh[:4]) + d.L @ (d.Ca @ zh - dy)]


Jcl = num_jac(closed_loop_rhs, np.r_[xb, np.zeros(6)])
evJ = np.sort_complex(np.linalg.eigvals(Jcl))
evU = np.sort_complex(np.r_[evK, evL])
check("eig of the Jacobian of the nonlinear closed loop = eig(A+BK) U eig(Aa+LCa)",
      np.abs(evJ - evU).max() < 1e-4, f"(max diff {np.abs(evJ - evU).max():.1e})")
w_bar = np.array([5.0, -3.0])
print("w_bar =", w_bar, " S^-1 w_bar =", np.linalg.solve(d.S, w_bar),
      " closed-loop static deflection =", d.static_deflection(w_bar))
for qw in [1e-3, 1e-2, 1e-1, 1.0]:
    dp = lqg.design(q_w=qw, augmented=False)
    ev = np.linalg.eigvals(dp.Aa + dp.L @ dp.Ca)
    print(f"plain filter q_w={qw:g}: slowest observer Re = {ev.real.max():.2f}, "
          f"static deflection = {dp.static_deflection(w_bar)}")

print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
