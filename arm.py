"""2-DOF arm model, exactly as written in main.tex (Sec. III).

Joint angles are zero when the arm hangs straight down; theta2 is relative to
link 1. State x = [theta1, theta2, dtheta1, dtheta2]; control input u = [tau1, tau2]
(motor torques); disturbance input w = tau_ext (external torque); output y = [theta1, theta2].
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Params:
    m1: float = 1.0
    m2: float = 1.0
    l1: float = 1.0
    l2: float = 1.0
    g: float = 9.81

    # shorthand constants used in the paper
    @property
    def a1(self):
        return (self.m1 + self.m2) * self.l1**2 + self.m2 * self.l2**2

    @property
    def a2(self):
        return self.m2 * self.l2**2

    @property
    def a3(self):
        return self.m2 * self.l1 * self.l2

    @property
    def b1(self):
        return (self.m1 + self.m2) * self.l1

    @property
    def b2(self):
        return self.m2 * self.l2


P = Params()
C = np.hstack([np.eye(2), np.zeros((2, 2))])  # y = C x = [theta1, theta2]


def M(th, p=P):
    c2 = np.cos(th[1])
    return np.array([[p.a1 + 2 * p.a3 * c2, p.a2 + p.a3 * c2],
                     [p.a2 + p.a3 * c2, p.a2]])


def coriolis(th, thd, p=P):
    """Coriolis/centrifugal vector c(theta, thetadot) of the paper."""
    s2 = np.sin(th[1])
    return p.a3 * s2 * np.array([-(2 * thd[0] * thd[1] + thd[1]**2), thd[0]**2])


def tau_g(th, p=P):
    s1, s12 = np.sin(th[0]), np.sin(th[0] + th[1])
    return -p.g * np.array([p.b1 * s1 + p.b2 * s12, p.b2 * s12])


def G(th, p=P):
    """Jacobian of tau_g with respect to theta (analytic)."""
    c1, c12 = np.cos(th[0]), np.cos(th[0] + th[1])
    return -p.g * np.array([[p.b1 * c1 + p.b2 * c12, p.b2 * c12],
                            [p.b2 * c12, p.b2 * c12]])


def f(x, u, w=(0.0, 0.0), p=P):
    """xdot = f(x, u, w)."""
    x = np.asarray(x, float)
    th, thd = x[:2], x[2:]
    rhs = -coriolis(th, thd, p) + tau_g(th, p) + np.asarray(u, float) + np.asarray(w, float)
    return np.concatenate([thd, np.linalg.solve(M(th, p), rhs)])


def equilibrium_input(th, p=P):
    """u_bar such that (x_bar, u_bar) = ([th; 0], -tau_g(th)) is an equilibrium (w = 0)."""
    return -tau_g(np.asarray(th, float), p)


def linearize(th, p=P):
    """A, B, E of the linearization at x_bar = [th; 0], u_bar = -tau_g(th), w = 0."""
    th = np.asarray(th, float)
    Mi = np.linalg.inv(M(th, p))
    A = np.block([[np.zeros((2, 2)), np.eye(2)], [Mi @ G(th, p), np.zeros((2, 2))]])
    B = np.vstack([np.zeros((2, 2)), Mi])
    return A, B, B.copy()


def potential(th, p=P):
    """P(theta) - P(0); P is the potential energy, tau_g = -dP/dtheta."""
    return p.g * (p.b1 * (1 - np.cos(th[0])) + p.b2 * (1 - np.cos(th[0] + th[1])))


def energy(x, p=P):
    """Lyapunov function of Sec. IV-A: kinetic plus potential energy, zero at x = 0."""
    x = np.asarray(x, float)
    return 0.5 * x[2:] @ M(x[:2], p) @ x[2:] + potential(x[:2], p)


# ---- first-principles reference (independent of the formulas above) --------
def _positions(th, p=P):
    p1 = p.l1 * np.array([np.sin(th[0]), -np.cos(th[0])])
    p2 = p1 + p.l2 * np.array([np.sin(th[0] + th[1]), -np.cos(th[0] + th[1])])
    return p1, p2


def _jac(th, p=P, eps=1e-6):
    """Jacobians of the two point-mass positions wrt (theta1, theta2)."""
    J1 = np.zeros((2, 2)); J2 = np.zeros((2, 2))
    for j in range(2):
        d = np.zeros(2); d[j] = eps
        a1, a2 = _positions(th + d, p); b1, b2 = _positions(th - d, p)
        J1[:, j] = (a1 - b1) / (2 * eps)
        J2[:, j] = (a2 - b2) / (2 * eps)
    return J1, J2


def M_reference(th, p=P):
    """M = sum_i m_i J_i^T J_i from point-mass kinetic energy."""
    J1, J2 = _jac(np.asarray(th, float), p)
    return p.m1 * J1.T @ J1 + p.m2 * J2.T @ J2


def tau_g_reference(th, p=P, eps=1e-6):
    """tau_g = -dV/dtheta with V = g (m1 y1 + m2 y2)."""
    th = np.asarray(th, float)
    V = lambda t: p.g * (p.m1 * _positions(t, p)[0][1] + p.m2 * _positions(t, p)[1][1])
    out = np.zeros(2)
    for j in range(2):
        d = np.zeros(2); d[j] = eps
        out[j] = -(V(th + d) - V(th - d)) / (2 * eps)
    return out
