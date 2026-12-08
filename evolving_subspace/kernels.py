"""NVIDIA Warp float64 kernels for Gaussian PoU fields, constitutive laws, and GN Jacobians."""

import math
import torch
import warp as wp

wp.set_module_options({"enable_backward": False})

SQRT2 = math.sqrt(2.0)

ZERO = wp.constant(wp.float64(0.0))
HALF = wp.constant(wp.float64(0.5))
ONE = wp.constant(wp.float64(1.0))
TWO = wp.constant(wp.float64(2.0))
THREE = wp.constant(wp.float64(3.0))
LOWEST = wp.constant(wp.float64(-1.0e308))
ROOT_TWO = wp.constant(wp.float64(SQRT2))
SIXTH = wp.constant(wp.float64(1.0 / 6.0))
ONE_OVER_120 = wp.constant(wp.float64(1.0 / 120.0))
SERIES_CUTOFF = wp.constant(wp.float64(1.0e-6))

Vec7 = wp.types.vector(length=7, dtype=wp.float64)
Mat79 = wp.types.matrix(shape=(7, 9), dtype=wp.float64)

SVEC_GATHER = (0, 3, 4, 3, 1, 5, 4, 5, 2)
SVEC_SCALE = (
    1.0,
    1.0 / SQRT2,
    1.0 / SQRT2,
    1.0 / SQRT2,
    1.0,
    1.0 / SQRT2,
    1.0 / SQRT2,
    1.0 / SQRT2,
    1.0,
)


def init_warp() -> None:
    """Initialize Warp runtime (safe to call multiple times)."""
    wp.init()


def wrap(tensor: torch.Tensor, dtype=None):
    """Zero-copy wrap a CUDA Torch tensor as a Warp array."""
    return wp.from_torch(tensor, dtype=dtype)


def launch(kernel, dim, inputs) -> None:
    """Launch a Warp kernel on PyTorch's active CUDA stream."""
    wp.launch(
        kernel,
        dim=dim,
        inputs=inputs,
        stream=wp.stream_from_torch(torch.cuda.current_stream()),
    )


@wp.func
def _identity() -> wp.mat33d:
    return wp.mat33d(ONE, ZERO, ZERO, ZERO, ONE, ZERO, ZERO, ZERO, ONE)


@wp.func
def _column(value: wp.mat33d, index: int) -> wp.vec3d:
    return wp.vec3d(value[0, index], value[1, index], value[2, index])


@wp.func
def _divided_exponential(first: wp.float64, second: wp.float64) -> wp.float64:
    """(exp(a) - exp(b)) / (a - b) using exp((a+b)/2) * sinhc((a-b)/2)."""
    gap = HALF * (first - second)
    squared = gap * gap
    if squared < SERIES_CUTOFF:
        factor = ONE + squared * SIXTH + squared * squared * ONE_OVER_120
    else:
        factor = wp.sinh(gap) / gap
    return wp.exp(HALF * (first + second)) * factor


@wp.func
def _cofactor(value: wp.mat33d) -> wp.mat33d:
    row0 = wp.vec3d(value[0, 0], value[0, 1], value[0, 2])
    row1 = wp.vec3d(value[1, 0], value[1, 1], value[1, 2])
    row2 = wp.vec3d(value[2, 0], value[2, 1], value[2, 2])
    cof0 = wp.cross(row1, row2)
    cof1 = wp.cross(row2, row0)
    cof2 = wp.cross(row0, row1)
    return wp.mat33d(
        cof0[0], cof0[1], cof0[2],
        cof1[0], cof1[1], cof1[2],
        cof2[0], cof2[1], cof2[2],
    )


@wp.kernel
def chart_exponential(
    eigenvalues: wp.array(dtype=wp.vec3d),
    eigenvectors: wp.array(dtype=wp.mat33d),
    precision: wp.array(dtype=wp.mat33d),
):
    """P = exp(H) = Q diag(exp(l)) Q^T for the symmetric log-Euclidean chart."""
    index = wp.tid()
    values = eigenvalues[index]
    basis = eigenvectors[index]
    result = wp.mat33d(ZERO)
    for a in range(3):
        column = _column(basis, a)
        result += wp.exp(values[a]) * wp.outer(column, column)
    precision[index] = result


@wp.kernel
def chart_pullback(
    eigenvalues: wp.array(dtype=wp.vec3d),
    eigenvectors: wp.array(dtype=wp.mat33d),
    shape_adjoint: wp.array(dtype=wp.float64, ndim=3),
    scene_count: wp.int32,
    mu_scale: wp.float64,
    grad_center: wp.array(dtype=wp.vec3d),
    grad_hvec: wp.array(dtype=wp.float64, ndim=2),
):
    """Pull shape adjoints through the center and Daleckii-Krein exponential chart."""
    index = wp.tid()
    center = wp.vec3d(ZERO, ZERO, ZERO)
    adjoint = wp.mat33d(ZERO)
    for scene in range(scene_count):
        center += wp.vec3d(
            shape_adjoint[scene, index, 0],
            shape_adjoint[scene, index, 1],
            shape_adjoint[scene, index, 2],
        )
        adjoint += wp.mat33d(
            shape_adjoint[scene, index, 3],
            shape_adjoint[scene, index, 4],
            shape_adjoint[scene, index, 5],
            shape_adjoint[scene, index, 6],
            shape_adjoint[scene, index, 7],
            shape_adjoint[scene, index, 8],
            shape_adjoint[scene, index, 9],
            shape_adjoint[scene, index, 10],
            shape_adjoint[scene, index, 11],
        )
    grad_center[index] = mu_scale * center

    values = eigenvalues[index]
    basis = eigenvectors[index]
    symmetric = HALF * (adjoint + wp.transpose(adjoint))
    rotated = (wp.transpose(basis) * symmetric) * basis
    pulled = wp.mat33d(ZERO)
    for a in range(3):
        left = _column(basis, a)
        for b in range(3):
            pulled += (
                _divided_exponential(values[a], values[b]) * rotated[a, b]
            ) * wp.outer(left, _column(basis, b))
    grad_hvec[index, 0] = pulled[0, 0]
    grad_hvec[index, 1] = pulled[1, 1]
    grad_hvec[index, 2] = pulled[2, 2]
    grad_hvec[index, 3] = ROOT_TWO * HALF * (pulled[0, 1] + pulled[1, 0])
    grad_hvec[index, 4] = ROOT_TWO * HALF * (pulled[0, 2] + pulled[2, 0])
    grad_hvec[index, 5] = ROOT_TWO * HALF * (pulled[1, 2] + pulled[2, 1])


@wp.kernel
def po_logits(
    points: wp.array(dtype=wp.vec3d),
    mu: wp.array(dtype=wp.vec3d),
    precision: wp.array(dtype=wp.mat33d),
    bias: wp.array(dtype=wp.float64),
    logits: wp.array(dtype=wp.float64, ndim=2),
):
    """Evaluate Gaussian kernel log-weights logits[k, n]."""
    index, point = wp.tid()
    offset = points[point] - mu[index]
    logits[index, point] = bias[index] - HALF * wp.dot(offset, precision[index] * offset)


@wp.kernel
def po_softmax(
    points: wp.array(dtype=wp.vec3d),
    mu: wp.array(dtype=wp.vec3d),
    precision: wp.array(dtype=wp.mat33d),
    logits: wp.array(dtype=wp.float64, ndim=2),
    kernel_count: wp.int32,
    alpha: wp.array(dtype=wp.float64, ndim=2),
    mean_grad: wp.array(dtype=wp.vec3d),
):
    """Normalized partition-of-unity weights and weighted logit gradient."""
    point = wp.tid()
    peak = LOWEST
    for i in range(kernel_count):
        logit = logits[i, point]
        if logit > peak:
            peak = logit

    partition = ZERO
    accumulated = wp.vec3d(ZERO, ZERO, ZERO)
    for i in range(kernel_count):
        offset = points[point] - mu[i]
        rotated = precision[i] * offset
        weight = wp.exp(logits[i, point] - peak)
        alpha[i, point] = weight
        partition += weight
        accumulated -= weight * rotated

    inverse = ONE / partition
    for i in range(kernel_count):
        alpha[i, point] = alpha[i, point] * inverse
    mean_grad[point] = inverse * accumulated


@wp.kernel
def field_forward(
    points: wp.array(dtype=wp.vec3d),
    mu: wp.array(dtype=wp.vec3d),
    precision: wp.array(dtype=wp.mat33d),
    matrix: wp.array(dtype=wp.mat33d),
    translation: wp.array(dtype=wp.vec3d),
    alpha: wp.array2d(dtype=wp.float64),
    mean: wp.array(dtype=wp.vec3d),
    k: int,
    nm: int,
    positions: wp.array(dtype=wp.vec3d),
    displacement: wp.array(dtype=wp.vec3d),
    deformation: wp.array(dtype=wp.mat33d),
):
    """Evaluate blended position, displacement, and deformation gradient F."""
    n = wp.tid()
    u = wp.vec3d(ZERO)
    f = wp.identity(n=3, dtype=wp.float64)
    needs_f = n < nm
    for i in range(k):
        local = points[n] - mu[i]
        d = matrix[i] * local + translation[i]
        weight = alpha[i, n]
        u += weight * d
        if needs_f:
            h = weight * (-precision[i] * local - mean[n])
            f += weight * matrix[i] + wp.outer(d, h)
    positions[n] = points[n] + u
    displacement[n] = u
    deformation[n] = f


@wp.kernel
def adjoint_seed(
    stress: wp.array(dtype=wp.mat33d),
    load: wp.array(dtype=wp.vec3d),
    u: wp.array(dtype=wp.vec3d),
    f: wp.array(dtype=wp.mat33d),
    mean: wp.array(dtype=wp.vec3d),
    seed: wp.array(dtype=wp.float64),
):
    """Per-point reverse seed sum_j alpha_j * abar_j for PoU reverse pass."""
    n = wp.tid()
    seed[n] = (
        wp.dot(load[n], u[n])
        + wp.ddot(stress[n], f[n] - wp.identity(n=3, dtype=wp.float64))
        - wp.dot(wp.transpose(stress[n]) * u[n], mean[n])
    )


@wp.kernel
def field_reverse(
    points: wp.array(dtype=wp.vec3d),
    mu: wp.array(dtype=wp.vec3d),
    precision: wp.array(dtype=wp.mat33d),
    support_radius: wp.array(dtype=wp.float64),
    witness_matrix: wp.array(dtype=wp.mat33d, ndim=2),
    witness_translation: wp.array(dtype=wp.vec3d, ndim=2),
    alpha: wp.array(dtype=wp.float64, ndim=2),
    mean_grad: wp.array(dtype=wp.vec3d),
    stress: wp.array(dtype=wp.mat33d, ndim=2),
    load: wp.array(dtype=wp.vec3d, ndim=2),
    displacement: wp.array(dtype=wp.vec3d, ndim=2),
    mean_alpha_adjoint: wp.array(dtype=wp.float64, ndim=2),
    point_count: wp.int32,
    tile_count: wp.int32,
    grad_mu: wp.array(dtype=wp.vec3d, ndim=3),
    grad_precision: wp.array(dtype=wp.mat33d, ndim=3),
    grad_witness_matrix: wp.array(dtype=wp.mat33d, ndim=3),
    grad_witness_translation: wp.array(dtype=wp.vec3d, ndim=3),
):
    """Tiled bitwise-reproducible reverse accumulation for Gaussian PoU parameters."""
    scene, index, tile = wp.tid()
    center = mu[index]
    precision_i = precision[index]
    precision_t = wp.transpose(precision_i)
    matrix = witness_matrix[scene, index]
    matrix_t = wp.transpose(matrix)
    radius = support_radius[index]
    translation = witness_translation[scene, index]

    center_adjoint = wp.vec3d(ZERO, ZERO, ZERO)
    precision_adjoint = wp.mat33d(ZERO)
    matrix_adjoint = wp.mat33d(ZERO)
    translation_adjoint = wp.vec3d(ZERO, ZERO, ZERO)

    for point in range(tile, point_count, tile_count):
        weight = alpha[index, point]
        offset = points[point] - center
        rotated = precision_i * offset
        logit_grad = -rotated
        local = matrix * offset + radius * translation

        point_stress = stress[scene, point]
        stress_t = wp.transpose(point_stress)
        point_load = load[scene, point]
        coupling = stress_t * displacement[scene, point]
        stressed = stress_t * local
        contrast = logit_grad - mean_grad[point]

        weight_adjoint = (
            wp.dot(point_load, local)
            + wp.ddot(point_stress, matrix)
            + wp.dot(stressed, contrast)
            - wp.dot(coupling, logit_grad)
        )
        logit_adjoint = weight * (weight_adjoint - mean_alpha_adjoint[scene, point])
        logit_grad_adjoint = weight * (stressed - coupling)
        local_adjoint = weight * point_load + point_stress * (weight * contrast)

        matrix_adjoint += wp.outer(local_adjoint, offset) + weight * point_stress
        translation_adjoint += radius * local_adjoint
        precision_adjoint += (
            -wp.outer(logit_grad_adjoint, offset)
            - (HALF * logit_adjoint) * wp.outer(offset, offset)
        )
        offset_adjoint = (
            matrix_t * local_adjoint
            - precision_t * logit_grad_adjoint
            - (HALF * logit_adjoint) * (rotated + precision_t * offset)
        )
        center_adjoint -= offset_adjoint

    grad_mu[scene, index, tile] = center_adjoint
    grad_precision[scene, index, tile] = precision_adjoint
    grad_witness_matrix[scene, tile, index] = matrix_adjoint
    grad_witness_translation[scene, tile, index] = translation_adjoint


@wp.kernel
def bulk_terms(
    fs: wp.array(dtype=wp.mat33d),
    modes: wp.array(dtype=wp.mat33d),
    coef: wp.array2d(dtype=wp.float64),
    compression: wp.float64,
    weights: wp.array(dtype=wp.float64),
    hessian: bool,
    energies: wp.array(dtype=wp.float64),
    stresses: wp.array(dtype=wp.mat33d),
    tangents: wp.array3d(dtype=wp.float64),
    pf: wp.array3d(dtype=wp.float64),
    determinants: wp.array(dtype=wp.float64),
):
    """Seven-mode anisotropic Green strain + quartic compression constitutive law."""
    n = wp.tid()
    f = fs[n]
    green = HALF * (wp.transpose(f) * f - _identity())
    j = wp.determinant(f)
    t = wp.max(ONE - j, ZERO)
    cof = _cofactor(f)

    strain = Vec7(ZERO)
    derivatives = Mat79(ZERO)
    density = wp.float64(0.25) * compression * t * t * t * t
    stress = -compression * t * t * t * cof
    for r in range(7):
        m = modes[r]
        s = wp.ddot(green, m)
        d = f * m
        strain[r] = s
        density += HALF * coef[n, r] * s * s
        stress += coef[n, r] * s * d
        for a in range(9):
            derivatives[r, a] = d[a // 3, a % 3]
            pf[n, r, a] = s * d[a // 3, a % 3]
    for a in range(9):
        pf[n, 7, a] = -t * t * t * cof[a // 3, a % 3]

    energies[n] = weights[n] * density
    stresses[n] = stress
    determinants[n] = j

    if hessian:
        for a in range(9):
            i = a // 3
            jcol = a % 3
            for b in range(9):
                l = b // 3
                mcol = b % 3
                value = ZERO
                for r in range(7):
                    value += coef[n, r] * derivatives[r, a] * derivatives[r, b]
                    if i == l:
                        value += coef[n, r] * strain[r] * modes[r][jcol, mcol]
                dc = ZERO
                if i != l and jcol != mcol:
                    si = -ONE
                    sj = -ONE
                    if (l - i + 3) % 3 == 1:
                        si = ONE
                    if (mcol - jcol + 3) % 3 == 1:
                        sj = ONE
                    dc = si * sj * f[3 - i - l, 3 - jcol - mcol]
                value += compression * (
                    wp.float64(3.0) * t * t * cof[i, jcol] * cof[l, mcol]
                    - t * t * t * dc
                )
                tangents[n, a, b] = value


@wp.kernel
def bulk_energy(
    fs: wp.array(dtype=wp.mat33d),
    modes: wp.array(dtype=wp.mat33d),
    coef: wp.array2d(dtype=wp.float64),
    compression: wp.float64,
    weights: wp.array(dtype=wp.float64),
    energies: wp.array(dtype=wp.float64),
):
    """Energy-only pass for line searches."""
    n = wp.tid()
    f = fs[n]
    green = HALF * (wp.transpose(f) * f - _identity())
    t = wp.max(ONE - wp.determinant(f), ZERO)
    density = wp.float64(0.25) * compression * t * t * t * t
    for r in range(7):
        s = wp.ddot(green, modes[r])
        density += HALF * coef[n, r] * s * s
    energies[n] = weights[n] * density


@wp.kernel
def material_jacobian(
    points: wp.array(dtype=wp.vec3d),
    mu: wp.array(dtype=wp.vec3d),
    precision: wp.array(dtype=wp.mat33d),
    dp: wp.array(dtype=wp.mat33d),
    matrix: wp.array(dtype=wp.mat33d),
    translation: wp.array(dtype=wp.vec3d),
    alpha: wp.array2d(dtype=wp.float64),
    mean: wp.array(dtype=wp.vec3d),
    u: wp.array(dtype=wp.vec3d),
    f: wp.array(dtype=wp.mat33d),
    dr: wp.array(dtype=wp.mat33d),
    scale: wp.array(dtype=wp.float64),
    k: int,
    output: wp.array2d(dtype=wp.float64),
):
    """Exact Gauss-Newton residual Jacobian rows for the 8 bulk terms per quadrature point."""
    n, h, r = wp.tid()
    local = points[n] - mu[h]
    pl = precision[h] * local
    a = alpha[h, n]
    ga = a * (-pl - mean[n])
    contrast = matrix[h] * local + translation[h] - u[n]
    A = dr[8 * n + r]
    ag = A * ga
    atc = wp.transpose(A) * contrast
    pref = a * wp.ddot(A, matrix[h] - (f[n] - _identity())) + wp.dot(ag, contrast)
    for j in range(3):
        pc = wp.vec3d(precision[h][0, j], precision[h][1, j], precision[h][2, j])
        bc = wp.vec3d(matrix[h][0, j], matrix[h][1, j], matrix[h][2, j])
        col = 3 * h + j
        output[8 * n + r, col] = (pref * pl[j] + a * wp.dot(atc, pc) - wp.dot(ag, bc)) * scale[col]
    for j in range(6):
        dl = dp[6 * h + j] * local
        col = 3 * k + 6 * h + j
        output[8 * n + r, col] = (-wp.float64(0.5) * pref * wp.dot(local, dl) - a * wp.dot(atc, dl)) * scale[col]
    for i in range(3):
        for j in range(3):
            col = 9 * k + 9 * h + 3 * i + j
            output[8 * n + r, col] = (a * A[i, j] + local[j] * ag[i]) * scale[col]
        col = 18 * k + 3 * h + i
        output[8 * n + r, col] = ag[i] * scale[col]


@wp.kernel
def position_jacobian(
    points: wp.array(dtype=wp.vec3d),
    mu: wp.array(dtype=wp.vec3d),
    precision: wp.array(dtype=wp.mat33d),
    dp: wp.array(dtype=wp.mat33d),
    matrix: wp.array(dtype=wp.mat33d),
    translation: wp.array(dtype=wp.vec3d),
    alpha: wp.array2d(dtype=wp.float64),
    u: wp.array(dtype=wp.vec3d),
    ids: wp.array(dtype=wp.int32),
    sqrtw: wp.array(dtype=wp.float64),
    scale: wp.array(dtype=wp.float64),
    k: int,
    row_offset: int,
    output: wp.array2d(dtype=wp.float64),
):
    """Exact Gauss-Newton residual Jacobian rows for 3D position penalty points."""
    b, h, i = wp.tid()
    n = ids[b]
    local = points[n] - mu[h]
    pl = precision[h] * local
    a = alpha[h, n] * sqrtw[b]
    contrast = matrix[h] * local + translation[h] - u[n]
    row = row_offset + 3 * b + i
    for j in range(3):
        col = 3 * h + j
        output[row, col] = a * (contrast[i] * pl[j] - matrix[h][i, j]) * scale[col]
    for j in range(6):
        col = 3 * k + 6 * h + j
        output[row, col] = -wp.float64(0.5) * a * contrast[i] * wp.dot(local, dp[6 * h + j] * local) * scale[col]
    for o in range(3):
        for j in range(3):
            col = 9 * k + 9 * h + 3 * o + j
            val = ZERO
            if o == i:
                val = a * local[j]
            output[row, col] = val * scale[col]
        col = 18 * k + 3 * h + o
        val = ZERO
        if o == i:
            val = a
        output[row, col] = val * scale[col]
