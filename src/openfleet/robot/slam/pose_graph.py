"""Sparse SE(2) pose-graph optimisation (Levenberg-Marquardt with robust loop edges)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from openfleet.common.geometry import Pose2D, wrap_angle


@dataclass
class Edge:
    """Measurement of node `j` in the frame of node `i`."""

    i: int
    j: int
    z: np.ndarray  # (3,) dx, dy, dtheta
    information: np.ndarray  # (3, 3) in the frame of node i
    robust: bool = False  # True for loop closures, which may be wrong


class PoseGraph:
    def __init__(self, kernel: str = "cauchy", kernel_scale: float = 2.0) -> None:
        if kernel not in ("cauchy", "huber", "none"):
            raise ValueError(f"unknown robust kernel {kernel!r}")
        self.kernel = kernel
        self.kernel_scale = kernel_scale
        self.poses: list[np.ndarray] = []
        self.edges: list[Edge] = []

    def add_node(self, pose: Pose2D) -> int:
        self.poses.append(pose.as_array())
        return len(self.poses) - 1

    def add_edge(self, i: int, j: int, z: Pose2D, information: np.ndarray, robust: bool = False) -> None:
        self.edges.append(Edge(i, j, z.as_array(), np.asarray(information, float), robust))

    def pose(self, i: int) -> Pose2D:
        return Pose2D.from_array(self.poses[i])

    # ------------------------------------------------------------------ solver
    def _arrays(self):
        i = np.array([e.i for e in self.edges])
        j = np.array([e.j for e in self.edges])
        z = np.array([e.z for e in self.edges])
        info = np.array([e.information for e in self.edges])
        robust = np.array([e.robust for e in self.edges])
        return i, j, z, info, robust

    @staticmethod
    def _errors(x: np.ndarray, i: np.ndarray, j: np.ndarray, z: np.ndarray):
        """Edge errors (E, 3) and their Jacobians with respect to nodes i and j."""
        ci, si = np.cos(x[i, 2]), np.sin(x[i, 2])
        cz, sz = np.cos(z[:, 2]), np.sin(z[:, 2])
        dx, dy = x[j, 0] - x[i, 0], x[j, 1] - x[i, 1]
        local_x = ci * dx + si * dy - z[:, 0]
        local_y = -si * dx + ci * dy - z[:, 1]
        e = np.stack(
            [
                cz * local_x + sz * local_y,
                -sz * local_x + cz * local_y,
                wrap_angle(x[j, 2] - x[i, 2] - z[:, 2]),
            ],
            axis=1,
        )
        n = len(i)
        rz_t = np.zeros((n, 2, 2))
        rz_t[:, 0, 0], rz_t[:, 0, 1], rz_t[:, 1, 0], rz_t[:, 1, 1] = cz, sz, -sz, cz
        ri_t = np.zeros((n, 2, 2))
        ri_t[:, 0, 0], ri_t[:, 0, 1], ri_t[:, 1, 0], ri_t[:, 1, 1] = ci, si, -si, ci
        m = rz_t @ ri_t
        d_ri_t = np.stack([-si * dx + ci * dy, -ci * dx - si * dy], axis=1)
        a = np.zeros((n, 3, 3))
        b = np.zeros((n, 3, 3))
        a[:, :2, :2] = -m
        a[:, :2, 2] = np.einsum("nij,nj->ni", rz_t, d_ri_t)
        a[:, 2, 2] = -1.0
        b[:, :2, :2] = m
        b[:, 2, 2] = 1.0
        return e, a, b

    def _cost_and_weights(self, e: np.ndarray, info: np.ndarray, robust: np.ndarray):
        chi2 = np.einsum("ni,nij,nj->n", e, info, e)
        w = np.ones(len(e))
        rho = chi2.copy()
        c2 = self.kernel_scale**2
        if self.kernel == "cauchy":
            rho[robust] = c2 * np.log1p(chi2[robust] / c2)
            w[robust] = 1.0 / (1.0 + chi2[robust] / c2)
        elif self.kernel == "huber":
            root = np.sqrt(chi2)
            out = robust & (root > self.kernel_scale)
            rho[out] = 2 * self.kernel_scale * root[out] - c2
            w[out] = self.kernel_scale / root[out]
        return float(rho.sum()), w

    def chi2(self) -> np.ndarray:
        """Squared Mahalanobis error of every edge at the current estimate."""
        i, j, z, info, _ = self._arrays()
        e, _, _ = self._errors(np.array(self.poses), i, j, z)
        return np.einsum("ni,nij,nj->n", e, info, e)

    def optimize(self, iterations: int = 20, tolerance: float = 1e-5) -> float:
        """Optimise all nodes with node 0 held fixed; returns the final robust cost."""
        if not self.edges:
            return 0.0
        x = np.array(self.poses)
        n = len(x)
        i, j, z, info, robust = self._arrays()
        # block sparsity pattern: (i,i), (i,j), (j,i), (j,j) for every edge
        block_r = np.concatenate([i, i, j, j])
        block_c = np.concatenate([i, j, i, j])
        k = np.arange(3)
        rows = (3 * block_r[:, None, None] + k[None, :, None]).repeat(3, axis=2).ravel()
        cols = (3 * block_c[:, None, None] + k[None, None, :]).repeat(3, axis=1).ravel()
        anchor = np.zeros(3 * n)
        anchor[:3] = 1e12

        e, a, b = self._errors(x, i, j, z)
        cost, w = self._cost_and_weights(e, info, robust)
        damping = 1e-6
        for _ in range(iterations):
            omega = info * w[:, None, None]
            at_o = np.einsum("nki,nkl->nil", a, omega)
            bt_o = np.einsum("nki,nkl->nil", b, omega)
            blocks = np.concatenate([at_o @ a, at_o @ b, bt_o @ a, bt_o @ b])
            h = sparse.csc_matrix((blocks.ravel(), (rows, cols)), shape=(3 * n, 3 * n))
            g = np.zeros((n, 3))
            np.add.at(g, i, np.einsum("nij,nj->ni", at_o, e))
            np.add.at(g, j, np.einsum("nij,nj->ni", bt_o, e))
            lm = sparse.diags(anchor + damping * (h.diagonal() + 1.0))
            step = spsolve((h + lm).tocsc(), -g.ravel()).reshape(n, 3)
            candidate = x + step
            candidate[:, 2] = wrap_angle(candidate[:, 2])
            e_new, a_new, b_new = self._errors(candidate, i, j, z)
            cost_new, w_new = self._cost_and_weights(e_new, info, robust)
            if cost_new <= cost:
                improvement = cost - cost_new
                x, e, a, b, cost, w = candidate, e_new, a_new, b_new, cost_new, w_new
                damping = max(damping * 0.1, 1e-9)
                if improvement < tolerance * max(cost, 1.0):
                    break
            else:
                damping = max(damping * 100.0, 1e-4)
                if damping > 1e6:
                    break
        self.poses = list(x)
        return cost
