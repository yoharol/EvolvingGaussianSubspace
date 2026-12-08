"""Gaussian Partition-of-Unity deformation field and frozen spatial maps."""

import math
import torch
import warp as wp

from . import kernels


SQRT2 = math.sqrt(2.0)


def svec_inverse(hvec: torch.Tensor) -> torch.Tensor:
    """Convert isometric 6-vector [h00, h11, h22, sqrt(2)h01, sqrt(2)h02, sqrt(2)h12] to 3x3 symmetric."""
    diagonal = torch.diag_embed(hvec[..., :3])
    off_diagonal = torch.stack(
        (
            torch.zeros_like(hvec[..., 0]),
            hvec[..., 3] / SQRT2,
            hvec[..., 4] / SQRT2,
            hvec[..., 3] / SQRT2,
            torch.zeros_like(hvec[..., 0]),
            hvec[..., 5] / SQRT2,
            hvec[..., 4] / SQRT2,
            hvec[..., 5] / SQRT2,
            torch.zeros_like(hvec[..., 0]),
        ),
        dim=-1,
    ).reshape(*hvec.shape[:-1], 3, 3)
    return diagonal + off_diagonal


def precision_to_hvec(precision: torch.Tensor) -> torch.Tensor:
    """Invert P = exp(H) via symmetric eigendecomposition H = log(P)."""
    sym = 0.5 * (precision + precision.transpose(-1, -2))
    eigvals, eigvecs = torch.linalg.eigh(sym)
    log_p = eigvecs @ torch.diag_embed(torch.log(eigvals.clamp(min=1.0e-30))) @ eigvecs.transpose(-1, -2)
    return torch.stack(
        (
            log_p[..., 0, 0],
            log_p[..., 1, 1],
            log_p[..., 2, 2],
            SQRT2 * 0.5 * (log_p[..., 0, 1] + log_p[..., 1, 0]),
            SQRT2 * 0.5 * (log_p[..., 0, 2] + log_p[..., 2, 0]),
            SQRT2 * 0.5 * (log_p[..., 1, 2] + log_p[..., 2, 1]),
        ),
        dim=-1,
    )


def pack_raw_state(
    centers: torch.Tensor,
    precision: torch.Tensor,
    matrices: torch.Tensor | None = None,
    translations: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack (mu[3K], svec(log P)[6K], B[9K], t[3K]) into a flat 21K raw vector."""
    k = centers.shape[0]
    device, dtype = centers.device, centers.dtype
    if matrices is None:
        matrices = torch.zeros((k, 3, 3), device=device, dtype=dtype)
    if translations is None:
        translations = torch.zeros((k, 3), device=device, dtype=dtype)
    hvec = precision_to_hvec(precision)
    return torch.cat(
        (
            centers.reshape(-1),
            hvec.reshape(-1),
            matrices.reshape(-1),
            translations.reshape(-1),
        )
    ).contiguous()


def unpack_raw(parameter: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack 21K raw parameter into (centers[K,3], hvec[K,6], B[K,3,3], t[K,3])."""
    return (
        parameter[: 3 * k].view(k, 3),
        parameter[3 * k : 9 * k].view(k, 6),
        parameter[9 * k : 18 * k].view(k, 3, 3),
        parameter[18 * k : 21 * k].view(k, 3),
    )


def exponential_frechet_basis(hvec: torch.Tensor) -> torch.Tensor:
    """Compute d exp(H) / d svec(H)_r as a (K, 6, 3, 3) tensor via Daleckii-Krein."""
    matrix = svec_inverse(hvec)
    eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
    first = eigenvalues[:, :, None]
    second = eigenvalues[:, None, :]
    half_gap = 0.5 * (first - second)
    small = half_gap.abs() < 1.0e-5
    safe_gap = torch.where(small, torch.ones_like(half_gap), half_gap)
    ratio = torch.sinh(half_gap) / safe_gap
    squared = half_gap.square()
    series = 1.0 + squared / 6.0 + squared.square() / 120.0
    divided = torch.exp(0.5 * (first + second)) * torch.where(small, series, ratio)
    basis = svec_inverse(torch.eye(6, dtype=hvec.dtype, device=hvec.device))
    eigen_basis = torch.einsum("kia,rij,kjb->krab", eigenvectors, basis, eigenvectors)
    return torch.einsum("kia,krab,kjb->krij", eigenvectors, divided[:, None] * eigen_basis, eigenvectors)


def cofactor(matrix: torch.Tensor) -> torch.Tensor:
    """Row-wise cofactor matrix of shape (N, 3, 3)."""
    result = torch.empty_like(matrix)
    result[:, 0] = torch.cross(matrix[:, 1], matrix[:, 2], dim=1)
    result[:, 1] = torch.cross(matrix[:, 2], matrix[:, 0], dim=1)
    result[:, 2] = torch.cross(matrix[:, 0], matrix[:, 1], dim=1)
    return result


class GaussianField:
    """Warp-backed differentiable Gaussian PoU field evaluator over 21K raw parameters."""

    def __init__(self, points: torch.Tensor, bias: torch.Tensor, k: int, nm: int):
        self.points = points.contiguous()
        self.bias = bias.contiguous()
        self.k = k
        self.n = len(points)
        self.nm = nm

        device, dtype = points.device, points.dtype
        self.raw = torch.empty(21 * k, device=device, dtype=dtype)
        self.mu, self.h, self.b, self.t = unpack_raw(self.raw, k)
        self.precision = torch.empty(k, 3, 3, device=device, dtype=dtype)
        self.eigval = torch.empty(k, 3, device=device, dtype=dtype)
        self.eigvec = torch.empty(k, 3, 3, device=device, dtype=dtype)
        self.logits = torch.empty(k, self.n, device=device, dtype=dtype)
        self.alpha = torch.empty_like(self.logits)
        self.mean = torch.empty_like(points)
        self.u = torch.empty_like(points)
        self.x = torch.empty_like(points)
        self.f = torch.empty(self.n, 3, 3, device=device, dtype=dtype)
        self.stress = torch.zeros_like(self.f)
        self.load = torch.zeros_like(points)
        self.seed = torch.empty(self.n, device=device, dtype=dtype)
        self.support = torch.ones(k, device=device, dtype=dtype)

        self.tiles = min(1024, max(64, 65536 // k))
        self.gm = torch.empty(1, k, self.tiles, 3, device=device, dtype=dtype)
        self.gp = torch.empty(1, k, self.tiles, 3, 3, device=device, dtype=dtype)
        self.gb = torch.empty(1, self.tiles, k, 3, 3, device=device, dtype=dtype)
        self.gt = torch.empty(1, self.tiles, k, 3, device=device, dtype=dtype)
        self.shape_grad = torch.empty(1, k, 12, device=device, dtype=dtype)
        self.gradient = torch.empty_like(self.raw)

        self._gather = torch.tensor(kernels.SVEC_GATHER, device=device)
        self._svec_scale = torch.tensor(kernels.SVEC_SCALE, device=device, dtype=dtype)

        w = kernels.wrap
        self._chart = [w(self.eigval, wp.vec3d), w(self.eigvec, wp.mat33d), w(self.precision, wp.mat33d)]
        self._logit_args = [w(self.points, wp.vec3d), w(self.mu, wp.vec3d), w(self.precision, wp.mat33d), w(self.bias), w(self.logits)]
        self._softmax_args = [*self._logit_args[:3], w(self.logits), k, w(self.alpha), w(self.mean, wp.vec3d)]
        self._forward_args = [
            *self._logit_args[:3],
            w(self.b, wp.mat33d),
            w(self.t, wp.vec3d),
            w(self.alpha),
            w(self.mean, wp.vec3d),
            k,
            nm,
            w(self.x, wp.vec3d),
            w(self.u, wp.vec3d),
            w(self.f, wp.mat33d),
        ]
        self._seed_args = [
            w(self.stress, wp.mat33d),
            w(self.load, wp.vec3d),
            w(self.u, wp.vec3d),
            w(self.f, wp.mat33d),
            w(self.mean, wp.vec3d),
            w(self.seed),
        ]
        self._reverse_args = [
            *self._logit_args[:3],
            w(self.support),
            w(self.b[None], wp.mat33d),
            w(self.t[None], wp.vec3d),
            w(self.alpha),
            w(self.mean, wp.vec3d),
            w(self.stress[None], wp.mat33d),
            w(self.load[None], wp.vec3d),
            w(self.u[None], wp.vec3d),
            w(self.seed[None]),
            self.n,
            self.tiles,
            w(self.gm, wp.vec3d),
            w(self.gp, wp.mat33d),
            w(self.gb, wp.mat33d),
            w(self.gt, wp.vec3d),
        ]
        self._pull_args = [
            *self._chart[:2],
            w(self.shape_grad),
            1,
            1.0,
            w(self.gradient[: 3 * k].view(k, 3), wp.vec3d),
            w(self.gradient[3 * k : 9 * k].view(k, 6)),
        ]

    def forward(self, raw: torch.Tensor) -> None:
        self.raw.copy_(raw)
        h = (self.h[..., self._gather] * self._svec_scale).view(self.k, 3, 3)
        torch.linalg.eigh(h, out=(self.eigval, self.eigvec))
        kernels.launch(kernels.chart_exponential, self.k, self._chart)
        kernels.launch(kernels.po_logits, (self.k, self.n), self._logit_args)
        kernels.launch(kernels.po_softmax, self.n, self._softmax_args)
        kernels.launch(kernels.field_forward, self.n, self._forward_args)

    def reverse(self) -> torch.Tensor:
        kernels.launch(kernels.adjoint_seed, self.n, self._seed_args)
        kernels.launch(kernels.field_reverse, (1, self.k, self.tiles), self._reverse_args)
        self.shape_grad[:, :, :3].copy_(self.gm.sum(2))
        self.shape_grad[:, :, 3:].copy_(self.gp.sum(2).reshape(1, self.k, 9))
        kernels.launch(kernels.chart_pullback, self.k, self._pull_args)
        self.gradient[9 * self.k : 18 * self.k].copy_(self.gb.sum(1).ravel())
        self.gradient[18 * self.k :].copy_(self.gt.sum(1).ravel())
        return self.gradient


class _TransposeMap:
    def __init__(self, parent: "CompactMap"):
        self.parent = parent

    def __matmul__(self, load: torch.Tensor) -> torch.Tensor:
        b = self.parent
        values = load.reshape(b.n, 3, b.d).transpose(1, 2).reshape(-1, 3)
        grouped = (b.flat.T @ values).T.reshape(-1)
        return grouped[b.inverse]


class CompactMap:
    """Compact block-diagonal spatial map for frozen PoU affine DOFs q in R^{12K}."""

    def __init__(self, basis: torch.Tensor):
        self.basis = basis.contiguous()
        self.n, self.d, self.m = basis.shape
        self.flat = self.basis.reshape(-1, self.m)
        k = self.m // 4
        device = basis.device
        kernel = torch.arange(k, device=device)
        axes = torch.arange(3, device=device)
        self.indices = torch.stack(
            [torch.cat(((9 * kernel[:, None] + 3 * i + axes).flatten(), 9 * k + 3 * kernel + i)) for i in range(3)]
        )
        self.inverse = torch.argsort(self.indices.flatten())
        self.shape = (self.n * 3 * self.d, 3 * self.m)
        self.T = _TransposeMap(self)
        self._fp32_basis = None

    def __matmul__(self, q: torch.Tensor) -> torch.Tensor:
        values = self.flat @ q[self.indices].T
        return values.reshape(self.n, self.d, 3).transpose(1, 2).reshape(-1)

    def hessian(self, tangent: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Exact fp64 pullback J^T (diag(w) * C) J."""
        c = tangent.reshape(self.n, 3, self.d, 3, self.d)
        blocks = torch.empty(3, self.m, 3, self.m, device=c.device, dtype=c.dtype)
        for i in range(3):
            for j in range(i, 3):
                local = (weights[:, None, None] * c[:, i, :, j, :]) @ self.basis
                block = self.flat.T @ local.reshape(-1, self.m)
                blocks[i, :, j, :] = block
                if i != j:
                    blocks[j, :, i, :] = block.T
        h = blocks.reshape(3 * self.m, 3 * self.m)
        return h[self.inverse[:, None], self.inverse[None, :]]


def mixed_hessian(b: CompactMap, c: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Mixed-precision fp32 GEMM contraction accumulated back into fp64."""
    if b._fp32_basis is None:
        b._fp32_basis = b.basis.float()
    basis = b._fp32_basis
    flat = basis.reshape(-1, b.m)
    weighted = (w[:, None, None] * c).float().reshape(b.n, 3, b.d, 3, b.d)
    blocks = torch.empty((3, b.m, 3, b.m), device=c.device, dtype=torch.float32)
    for i in range(3):
        for j in range(i, 3):
            block = flat.T @ (weighted[:, i, :, j, :] @ basis).reshape(-1, b.m)
            blocks[i, :, j, :] = block
            if i != j:
                blocks[j, :, i, :] = block.T
    h = blocks.reshape(3 * b.m, 3 * b.m).double()
    return h[b.inverse[:, None], b.inverse[None, :]]


@torch.no_grad()
def spatial_maps(points: torch.Tensor, raw_state: torch.Tensor, bias: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute frozen per-point displacement weights S[N, 4K] and gradient basis G[N, 3, 4K]."""
    centers, hvec, _, _ = unpack_raw(raw_state, k)
    precision = torch.matrix_exp(svec_inverse(hvec))
    local = points[:, None, :] - centers[None, :, :]
    precision_local = torch.einsum("kij,nkj->nki", precision, local)
    logits = -0.5 * (local * precision_local).sum(-1) + bias[None]
    alpha = torch.softmax(logits, dim=1)
    mean_grad = -torch.einsum("nk,nki->ni", alpha, precision_local)
    grad_alpha = alpha[:, :, None] * (-precision_local - mean_grad[:, None, :])

    s = torch.cat(((alpha[:, :, None] * local).reshape(-1, 3 * k), alpha), dim=1)
    eye = torch.eye(3, device=points.device, dtype=points.dtype)
    g = alpha[:, :, None, None] * eye[None, None] + grad_alpha[:, :, :, None] * local[:, :, None, :]
    g = torch.cat((g.permute(0, 2, 1, 3).reshape(-1, 3, 3 * k), grad_alpha.transpose(1, 2)), dim=2)
    return s, g
