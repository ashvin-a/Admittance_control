"""Output-feedback controller of main.tex Sec. V: LQR gain K, Kalman filter gain L
(on the model augmented with the external torque), and a simulator.

Conventions follow the course notes: u = u_bar + K dx_hat (closed loop A + BK),
observer  zhat' = Aa zhat + Ba du + L (Ca zhat - dy)  (error dynamics Aa + L Ca),
LQR  K = -R^-1 B^T P,  Kalman  L = -P Ca^T V^-1.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_continuous_are

import arm

TH_D = np.array([np.pi / 3, np.pi / 3])         # target configuration theta_d
# Bryson's rule: acceptable angle error, velocity, torque deviation
D_TH, D_V, D_U = 0.1, 1.0, 10.0
V_N = 1e-9                                      # encoder-noise intensity (rad^2 s)
Q_W = 0.1                                       # intensity of d/dt tau_ext (N^2 m^2 / s)
DT = 1e-3                                       # simulation / sampling step (s)
SIGMA_N = np.sqrt(V_N / DT)                     # per-sample encoder noise std (rad)


def lqr(A, B, Q, R):
    P = solve_continuous_are(A, B, Q, R)
    return -np.linalg.solve(R, B.T @ P), P


def kalman(A, C, W, V):
    """Dual ARE: A P + P A^T + W - P C^T V^-1 C P = 0,  L = -P C^T V^-1."""
    P = solve_continuous_are(A.T, C.T, W, V)
    return -P @ C.T @ np.linalg.inv(V), P


def augment(A, B, E, C):
    """State z = [dx; w] with w' = 0 (plus noise)."""
    n, m = A.shape[0], E.shape[1]
    Aa = np.block([[A, E], [np.zeros((m, n + m))]])
    Ba = np.vstack([B, np.zeros((m, B.shape[1]))])
    Ca = np.hstack([C, np.zeros((C.shape[0], m))])
    return Aa, Ba, Ca


@dataclass
class Design:
    th_d: np.ndarray
    A: np.ndarray
    B: np.ndarray
    E: np.ndarray
    K: np.ndarray
    L: np.ndarray
    Aa: np.ndarray
    Ba: np.ndarray
    Ca: np.ndarray
    u_bar: np.ndarray
    augmented: bool

    @property
    def S(self):
        """Static stiffness under state feedback: S = -(G(theta_d) + K_1)."""
        return -(arm.G(self.th_d) + self.K[:, :2])

    def closed_loop(self):
        """Linearized closed loop in (dx, eps) coordinates, eps = zhat - z; input w."""
        n, na = 4, self.Aa.shape[0]
        Ka = np.hstack([self.K, np.zeros((2, na - n))])
        Acl = np.block([[self.A + self.B @ self.K, self.B @ Ka],
                        [np.zeros((na, n)), self.Aa + self.L @ self.Ca]])
        if self.augmented:
            Bw = np.vstack([self.E, np.zeros((na, 2))])
        else:
            Bw = np.vstack([self.E, -self.E])
        return Acl, Bw

    def static_deflection(self, w_bar):
        """theta_ss - theta_d of the linearized closed loop for a constant w_bar."""
        Acl, Bw = self.closed_loop()
        return (-np.linalg.solve(Acl, Bw @ w_bar))[:2]


def design(th_d=TH_D, d_th=D_TH, d_v=D_V, d_u=D_U, q_w=Q_W, v_n=V_N, augmented=True):
    A, B, E = arm.linearize(th_d)
    Q = np.diag([1 / d_th**2] * 2 + [1 / d_v**2] * 2)
    R = np.eye(2) / d_u**2
    K, _ = lqr(A, B, Q, R)
    V = v_n * np.eye(2)
    if augmented:
        Aa, Ba, Ca = augment(A, B, E, arm.C)
        W = np.zeros((6, 6)); W[4:, 4:] = q_w * np.eye(2)
    else:
        Aa, Ba, Ca = A, B, arm.C
        W = q_w * E @ E.T
    L, _ = kalman(Aa, Ca, W, V)
    return Design(np.asarray(th_d, float), A, B, E, K, L, Aa, Ba, Ca,
                  arm.equilibrium_input(th_d), augmented)


def rk4(fun, x, h):
    k1 = fun(x); k2 = fun(x + h / 2 * k1); k3 = fun(x + h / 2 * k2); k4 = fun(x + h * k3)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def simulate(d, x0, T, w=None, noise_std=0.0, seed=0, linear=False, zhat0=None,
             u_bar=None):
    """Closed loop: plant + Kalman filter + LQR, fixed-step RK4 with step DT.

    linear=False: plant is the nonlinear model xdot = f(x, u, w).
    linear=True:  plant is the linearization dx' = A dx + B du + E w.
    The filter and the control law are identical in both cases. The measured angles
    are y = theta + n with n held constant over each step (std noise_std).
    u_bar overrides the feedforward (used to model an error in the gravity model).
    Returns t, X (true states), Zh (filter states), U (inputs), Wt (true w).
    """
    rng = np.random.default_rng(seed)
    w = w or (lambda t: np.zeros(2))
    u_bar = d.u_bar if u_bar is None else u_bar
    x_bar = np.r_[d.th_d, 0.0, 0.0]
    n = int(round(T / DT))
    x = np.asarray(x0, float).copy()
    zh = np.zeros(d.Aa.shape[0]) if zhat0 is None else np.asarray(zhat0, float).copy()
    t = np.arange(n + 1) * DT
    X = np.zeros((n + 1, 4)); Zh = np.zeros((n + 1, len(zh)))
    U = np.zeros((n + 1, 2)); Wt = np.zeros((n + 1, 2))
    for k in range(n + 1):
        y = x[:2] + noise_std * rng.standard_normal(2)
        du = d.K @ zh[:4]
        u = u_bar + du
        wk = np.asarray(w(t[k]), float)
        X[k], Zh[k], U[k], Wt[k] = x, zh, u, wk
        if k == n:
            break
        dy = y - d.th_d
        if linear:
            plant = lambda xx: d.A @ (xx - x_bar) + d.B @ du + d.E @ wk
        else:
            plant = lambda xx: arm.f(xx, u, wk)
        filt = lambda z: d.Aa @ z + d.Ba @ du + d.L @ (d.Ca @ z - dy)
        x = rk4(plant, x, DT)
        zh = rk4(filt, zh, DT)
    return t, X, Zh, U, Wt
