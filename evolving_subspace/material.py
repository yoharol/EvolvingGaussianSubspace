"""Seven-mode anisotropic Green bulk material model and log-parameterization."""

import numpy as np
import torch
import warp as wp

from . import kernels


DEFAULT_LOG_PRIOR = 0.001
DEFAULT_LOG_SPATIAL_SMOOTH = 0.02
FLOOR_FRACTION = 1.0e-4


def reference_stvk_base(
    young_pa: float = 20000.0,
    poisson: float = 0.3,
    quartic_compression_pa: float = 200000.0,
    length_m: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Embed isotropic StVK + quartic compression into the 7-mode orthonormal strain basis.

    Returns (coefficient_scale, unitless_coefficients_template[8]) where template[:6]
    correspond to the 6 traceless/symmetric shear-stretch modes (minus numerical floor 1e-4),
    template[6] is 3*lambda/(2*mu) for the spherical trace mode, and template[7] is
    quartic_compression_pa / (2*mu).
    """
    mu = young_pa / (2.0 * (1.0 + poisson))
    lam = young_pa * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    scale = 2.0 * mu * (length_m ** 2)
    mode_template = np.array([1.0 - FLOOR_FRACTION] * 6 + [3.0 * lam / (2.0 * mu), quartic_compression_pa / (2.0 * mu)])
    return float(scale), mode_template


class Green7Material:
    """Heterogeneous 7-mode Green-Lagrange strain material with quartic compression floor."""

    def __init__(
        self,
        matrices: np.ndarray,
        beta: np.ndarray,
        weights: np.ndarray,
        scale: float,
        gauge: float = 1.0e-8,
        device: torch.device = torch.device("cuda"),
        dtype: torch.dtype = torch.float64,
    ):
        self.device = device
        self.dtype = dtype
        self.M = torch.as_tensor(matrices, device=device, dtype=dtype).contiguous()
        self.beta = torch.as_tensor(beta, device=device, dtype=dtype).contiguous()
        self.weights = torch.as_tensor(weights, device=device, dtype=dtype).contiguous()
        self.scale = float(scale)
        self.floor = FLOOR_FRACTION * self.scale
        self.gauge = float(gauge)
        self.sites = int(self.beta.shape[1])
        self.bulk_size = 7 * self.sites + 1
        self.size = self.bulk_size
        self.parameter_scales = np.full(self.bulk_size, self.scale, dtype=np.float64)
        self.eye = torch.eye(3, device=device, dtype=dtype)

        n = len(self.weights)
        self.ev = torch.empty_like(self.weights)
        self.pv = torch.empty(n, 3, 3, device=device, dtype=dtype)
        self.cv = torch.empty(n, 9, 9, device=device, dtype=dtype)
        self.pfv = torch.empty(n, 8, 3, 3, device=device, dtype=dtype)
        self.jv = torch.empty_like(self.weights)
        self.last_f: torch.Tensor | None = None
        self.linearization = None

        w = kernels.wrap
        self._wm = w(self.M, wp.mat33d)
        self._ww = w(self.weights)
        self._outputs = [
            w(self.ev),
            w(self.pv, wp.mat33d),
            w(self.cv),
            w(self.pfv.reshape(n, 8, 9)),
            w(self.jv),
        ]

    def theta(self, coefficients: np.ndarray) -> torch.Tensor:
        """Convert normalized coefficients to physical scaled parameters."""
        return torch.as_tensor(coefficients * self.parameter_scales, device=self.device, dtype=self.dtype)

    def coefficients(self, theta: torch.Tensor) -> torch.Tensor:
        """Interpolate positive 7-mode coefficients at quadrature points."""
        c = self.beta @ theta[:-1].reshape(-1, 7)
        floor_vec = torch.tensor([self.floor] * 6 + [0.0], device=self.device, dtype=self.dtype)
        return c + floor_vec

    def evaluate(self, f: torch.Tensor, theta: torch.Tensor, hessian: bool = False):
        self.last_f = f
        coef = self.coefficients(theta)
        compression = float(theta[-1].item())
        kernels.launch(
            kernels.bulk_terms,
            len(f),
            [
                kernels.wrap(f.contiguous(), wp.mat33d),
                self._wm,
                kernels.wrap(coef),
                compression,
                self._ww,
                hessian,
                *self._outputs,
            ],
        )
        return self.ev.sum(), self.pv, self.cv if hessian else None, self.pfv, self.jv

    def energy(self, poke, q: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        f = self.eye + (poke.Bf @ q).reshape(-1, 3, 3)
        coef = self.coefficients(theta)
        compression = float(theta[-1].item())
        kernels.launch(
            kernels.bulk_energy,
            len(f),
            [
                kernels.wrap(f.contiguous(), wp.mat33d),
                self._wm,
                kernels.wrap(coef),
                compression,
                self._ww,
                kernels.wrap(self.ev),
            ],
        )
        return self.ev.sum() + poke.boundary_energy(q) + 0.5 * self.gauge * q.square().sum()

    def assemble(self, poke, q: torch.Tensor, theta: torch.Tensor, hessian: bool = False):
        f = self.eye + (poke.Bf @ q).reshape(-1, 3, 3)
        ev, p, c, pf, j = self.evaluate(f, theta, hessian=hessian)
        eb, gb, x = poke.boundary(q)
        eq = 0.5 * self.gauge * q.square().sum()
        g = poke.Bf.T @ (self.weights[:, None, None] * p).flatten() + gb + self.gauge * q
        h = None
        if hessian:
            h = poke.Bf.hessian(c, self.weights) + poke.boundary_hessian(q)
            h.diagonal().add_(self.gauge)
        parts = dict(bulk=ev, boundary=eb, gauge=eq)
        result = (ev + eb + eq, g, h, pf, j, x, parts)
        if hessian:
            self.linearization = result
        return result


class RelativeParameterization:
    """Volume-gauged positive log parameterization over M material sites + compression."""

    def __init__(
        self,
        beta: np.ndarray,
        weights: np.ndarray,
        mode_template: np.ndarray,
        log_prior: float = DEFAULT_LOG_PRIOR,
        log_spatial_smooth: float = DEFAULT_LOG_SPATIAL_SMOOTH,
    ):
        m = int(beta.shape[1])
        self.bulk_size = 7 * m + 1
        self.size = self.bulk_size
        w = weights / weights.sum()
        self.mass = beta.T @ w
        self.gram = beta.T @ (w[:, None] * beta) - np.outer(self.mass, self.mass)
        self.indices = np.array([7 * a + r for a in range(m) for r in range(6)])

        self.projection = np.eye(self.size)
        gauge = np.repeat(self.mass / 6.0, 6)
        self.projection[np.ix_(self.indices, self.indices)] -= np.tile(gauge, (6 * m, 1))

        self.base = np.r_[np.tile(mode_template[:7], m), mode_template[7]]
        self.base[self.indices] += FLOOR_FRACTION

        self.bounds = [
            (-np.log(8.0), np.log(8.0)) if i in self.indices else (-np.log(16.0), np.log(16.0))
            for i in range(self.size)
        ]
        self.amplitude_weights = (log_prior / 30.0) * np.r_[np.repeat(4.0 * self.mass, 7), 1.0]
        self.spatial_smooth = log_spatial_smooth / 7.0

    def decode(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        total = self.base * np.exp(self.projection @ v)
        x = total.copy()
        x[self.indices] -= FLOOR_FRACTION
        return x, total[:, None] * self.projection

    def regularizer(self, v: np.ndarray) -> tuple[float, np.ndarray]:
        u = self.projection @ v
        bulk = u[: self.bulk_size - 1].reshape(-1, 7)
        weighted = self.gram @ bulk
        value = 0.5 * np.dot(self.amplitude_weights, v * v) + 0.5 * self.spatial_smooth * np.sum(bulk * weighted)
        gu = np.zeros(self.size)
        gu[: self.bulk_size - 1] = (self.spatial_smooth * weighted).ravel()
        grad = self.amplitude_weights * v + self.projection.T @ gu
        return float(value), grad


class MaterialParameterization:
    """Relative heterogeneous bulk field plus an unpenalized global positive stiffness log-scale."""

    def __init__(
        self,
        beta: np.ndarray,
        weights: np.ndarray,
        mode_template: np.ndarray,
        max_global_scale: float = 1000.0,
        log_prior: float = DEFAULT_LOG_PRIOR,
        log_spatial_smooth: float = DEFAULT_LOG_SPATIAL_SMOOTH,
    ):
        self.relative = RelativeParameterization(
            beta=beta,
            weights=weights,
            mode_template=mode_template,
            log_prior=log_prior,
            log_spatial_smooth=log_spatial_smooth,
        )
        self.size = self.relative.size + 1
        self.bounds = list(self.relative.bounds) + [(-np.log(max_global_scale), np.log(max_global_scale))]

    def decode(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rel = v[:-1]
        alpha = float(np.exp(v[-1]))
        x, jac = self.relative.decode(rel)
        x = x.copy()
        # Scale physical coefficients INCLUDING the six numerical floors.
        x[self.relative.indices] += FLOOR_FRACTION
        scaled = alpha * x
        full_jac = np.c_[alpha * jac, scaled]
        scaled_out = scaled.copy()
        scaled_out[self.relative.indices] -= FLOOR_FRACTION
        return scaled_out, full_jac

    def regularizer(self, v: np.ndarray) -> tuple[float, np.ndarray]:
        value, grad = self.relative.regularizer(v[:-1])
        return value, np.r_[grad, 0.0]
