"""Physics-based subspace adaptation (Schur GN), frozen Newton-PCG, and L-BFGS-B material fit."""

from collections import defaultdict
import math
import time
import numpy as np
from scipy.optimize import minimize
import torch
import warp as wp

from . import kernels
from .field import GaussianField, cofactor, exponential_frechet_basis, mixed_hessian
from .probe import PATCH_STIFFNESS


NEWTON_MAX_STEPS = 100
DISPLACEMENT_TOLERANCE = 1.0e-7
INNER_GRADIENT_TOLERANCE = 1.0e-9


class JointObjective:
    """Joint bulk + boundary + unilateral floor physical objective over 21K raw Gaussian parameters."""

    def __init__(self, poke, mat, theta: torch.Tensor):
        self.poke = poke
        self.mat = mat
        self.theta = theta
        self.k = poke.k
        self.ns = 9 * self.k
        self.scale = torch.rsqrt(poke.damping_metric)
        self.base = poke.initial_raw.clone()
        self.energy_scale = max(mat.scale * float(mat.weights.sum()), 1.0)
        self.nm = len(mat.weights)
        self.nc = len(poke.rest)
        bulk_pts = torch.as_tensor(poke.data["points"], device=poke.device, dtype=poke.dtype)
        self.points = torch.cat((bulk_pts, poke.rest))
        self.field = GaussianField(self.points, poke.bias, self.k, self.nm)

    def evaluate(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.field
        p = self.poke
        raw = z * self.scale
        f.forward(raw)
        e, stress, _, _, j = self.mat.evaluate(f.f[: self.nm], self.theta, hessian=False)
        f.stress[: self.nm] = self.mat.weights[:, None, None] * stress
        boundary, bc = p.position_energy_load(f.x[self.nm : self.nm + self.nc])
        e = e + boundary
        f.load[self.nm : self.nm + self.nc] = bc
        if self.mat.gauge > 0.0:
            e = e + 0.5 * self.mat.gauge * raw[self.ns :].square().sum()
        g = f.reverse() * self.scale
        if self.mat.gauge > 0.0:
            g[self.ns :] += self.mat.gauge * raw[self.ns :] * self.scale[self.ns :]
        g /= self.energy_scale
        e = e / self.energy_scale
        return torch.stack((e, j.min())), g


class FloorResidualGN:
    """Residual Gauss-Newton with exact Schur-complement Cholesky step and Armijo backtracking."""

    def __init__(self, joint: JointObjective, precision: str = "fp32"):
        self.joint = joint
        self.precision = precision
        p = joint.poke
        m = joint.mat
        self.n = joint.nm
        self.k = joint.k

        w = p.anchor_weights.clone()
        w[p.patch] += PATCH_STIFFNESS * p.patch_weights
        self.bc_ids = torch.where(w > 0)[0]
        self.ids = (self.bc_ids + self.n).to(torch.int32)
        full_targets = p.rest.clone()
        full_targets[p.patch] = p.patch_target
        self.target = full_targets[self.bc_ids]

        self.sqrtw = (w[self.bc_ids] / joint.energy_scale).sqrt()
        self.sqrtc = (m.weights[:, None] * m.coefficients(joint.theta) / joint.energy_scale).sqrt()
        self.compression = (m.weights * joint.theta[-1] / (2.0 * joint.energy_scale)).sqrt()

        self.floor_ids = torch.where(p.floor_weights > 0)[0]
        self.field_ids = (self.floor_ids + self.n).to(torch.int32)
        self.floor_sqrtw = (p.floor_weights[self.floor_ids] / joint.energy_scale).sqrt()

        self.base_rows = 8 * self.n + 3 * len(self.ids)
        self.J = torch.empty(self.base_rows + len(self.floor_ids), 21 * self.k, device=p.device, dtype=p.dtype)
        self._floor_pos_J = torch.empty(3 * len(self.floor_ids), 21 * self.k, device=p.device, dtype=p.dtype)
        self.lm = 1.0e-4

    def residual(self, z: torch.Tensor) -> torch.Tensor:
        j = self.joint
        f = j.field
        p = j.poke
        f.forward(z * j.scale)
        F = f.f[: self.n]
        green = 0.5 * (F.transpose(1, 2) @ F - j.mat.eye)
        s = torch.einsum("nij,rij->nr", green, j.mat.M)
        t = (1.0 - torch.linalg.det(F)).clamp(min=0.0)
        r = torch.cat((self.sqrtc * s, (self.compression * t.square())[:, None]), 1)
        bc = (f.x[self.ids.long()] - self.target) * self.sqrtw[:, None]
        gap = f.x[self.field_ids.long()] @ p.up - p.floor_height
        floor_r = self.floor_sqrtw * gap.clamp(max=0.0)
        return torch.cat((r.ravel(), bc.ravel(), floor_r))

    def jacobian(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        j = self.joint
        f = j.field
        p = j.poke
        r = self.residual(z)
        F = f.f[: self.n]
        t = (1.0 - torch.linalg.det(F)).clamp(min=0.0)
        dr = torch.cat(
            (
                torch.einsum("nij,rjl->nril", F, j.mat.M) * self.sqrtc[:, :, None, None],
                (-2.0 * self.compression * t)[:, None, None, None] * cofactor(F)[:, None],
            ),
            1,
        ).contiguous()
        dp = exponential_frechet_basis(f.h).reshape(-1, 3, 3).contiguous()
        w = kernels.wrap
        kernels.launch(
            kernels.material_jacobian,
            (self.n, self.k, 8),
            [
                w(f.points, wp.vec3d),
                w(f.mu, wp.vec3d),
                w(f.precision, wp.mat33d),
                w(dp, wp.mat33d),
                w(f.b, wp.mat33d),
                w(f.t, wp.vec3d),
                w(f.alpha),
                w(f.mean, wp.vec3d),
                w(f.u, wp.vec3d),
                w(f.f, wp.mat33d),
                w(dr.reshape(-1, 3, 3), wp.mat33d),
                w(j.scale),
                self.k,
                w(self.J),
            ],
        )
        kernels.launch(
            kernels.position_jacobian,
            (len(self.ids), self.k, 3),
            [
                w(f.points, wp.vec3d),
                w(f.mu, wp.vec3d),
                w(f.precision, wp.mat33d),
                w(dp, wp.mat33d),
                w(f.b, wp.mat33d),
                w(f.t, wp.vec3d),
                w(f.alpha),
                w(f.u, wp.vec3d),
                w(self.ids, wp.int32),
                w(self.sqrtw),
                w(j.scale),
                self.k,
                8 * self.n,
                w(self.J),
            ],
        )
        gap = f.x[self.field_ids.long()] @ p.up - p.floor_height
        active_w = self.floor_sqrtw * (gap < 0)
        kernels.launch(
            kernels.position_jacobian,
            (len(self.field_ids), self.k, 3),
            [
                w(f.points, wp.vec3d),
                w(f.mu, wp.vec3d),
                w(f.precision, wp.mat33d),
                w(dp, wp.mat33d),
                w(f.b, wp.mat33d),
                w(f.t, wp.vec3d),
                w(f.alpha),
                w(f.u, wp.vec3d),
                w(self.field_ids, wp.int32),
                w(active_w),
                w(j.scale),
                self.k,
                0,
                w(self._floor_pos_J),
            ],
        )
        self.J[self.base_rows :] = torch.einsum(
            "nij,i->nj", self._floor_pos_J.reshape(-1, 3, 21 * self.k), p.up
        )
        return r, self.J

    def check(self, z: torch.Tensor, seed: int = 20261112) -> dict:
        value, g = self.joint.evaluate(z)
        value, g = value.clone(), g.clone()
        r, J = self.jacobian(z)
        jg = J.T @ r
        gen = torch.Generator(device=z.device).manual_seed(seed)
        direction = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=gen)
        direction /= direction.norm()
        eps = 1.0e-8
        tangent = J @ direction
        fd = (self.residual(z + eps * direction) - self.residual(z - eps * direction)) / (2.0 * eps)
        report = dict(
            energy_abs=float(abs(0.5 * (r @ r) - value[0])),
            gradient_scaled_error=float((jg - g).abs().max() / g.abs().max().clamp(min=1.0)),
            residual_jvp_relative_error=float((fd - tangent).norm() / tangent.norm()),
        )
        assert report["energy_abs"] < 1.0e-10 and report["gradient_scaled_error"] < 1.0e-8, report
        assert report["residual_jvp_relative_error"] < 1.0e-5, report
        return report

    def step(self, z: torch.Tensor) -> dict:
        torch.cuda.synchronize()
        start = time.perf_counter()
        value, g = self.joint.evaluate(z)
        value, g = value.clone(), g.clone()
        _, J = self.jacobian(z)
        gram = J if self.precision == "fp64" else J.float()
        H = (gram.T @ gram).double()
        ns = self.joint.ns
        Hss = H[:ns, :ns]
        Hsq = H[:ns, ns:]
        Hqq = H[ns:, ns:].clone()

        floor = max(float(Hqq.diagonal().max()) * (1.0e-10 if self.precision == "fp64" else 1.0e-6), 1.0e-12)
        Hqq.diagonal().add_(floor)
        fac = torch.linalg.cholesky(Hqq)
        solved = torch.cholesky_solve(torch.cat((g[ns:, None], Hsq.T), 1), fac)
        reduced = g[:ns] - Hsq @ solved[:, 0]
        S = 0.5 * (Hss - Hsq @ solved[:, 1:] + (Hss - Hsq @ solved[:, 1:]).T)

        lm = self.lm
        factor = None
        info = 1
        for _ in range(8):
            damped = S.clone()
            damped.diagonal().add_(lm)
            factor, info = torch.linalg.cholesky_ex(damped)
            if int(info) == 0:
                break
            lm *= 10.0
        assert int(info) == 0, "Unusable Schur factorization"

        ds = torch.cholesky_solve(-reduced[:, None], factor).ravel()
        dq = -solved[:, 0] - solved[:, 1:] @ ds
        direction = torch.cat((ds, dq))
        directional = float(g @ direction)
        assert directional < 0.0, "GN direction is not descent"

        rate = 1.0
        accepted = False
        tv = value
        tg = g
        backtracks = 0
        for ls in range(25):
            backtracks = ls
            trial = z + rate * direction
            tv, tg = self.joint.evaluate(trial)
            if bool(torch.isfinite(tv[0])) and float(tv[0]) <= float(value[0]) + 1.0e-4 * rate * directional:
                z.copy_(trial)
                accepted = True
                break
            rate *= 0.5
        actual = float(value[0] - tv[0]) if accepted else 0.0
        pred = -rate * directional - 0.5 * rate * rate * float(direction @ (H @ direction))
        agreement = actual / max(pred, 1.0e-300)
        if accepted and rate == 1.0 and agreement > 0.75:
            self.lm = max(1.0e-8, lm * 0.5)
        elif not accepted or agreement < 0.25:
            self.lm = min(1.0e6, lm * 4.0)
        else:
            self.lm = lm
        torch.cuda.synchronize()
        return dict(
            accepted=accepted,
            energy=float(tv[0]) if accepted else float(value[0]),
            gradient=float(tg.abs().max()) if accepted else float(g.abs().max()),
            min_J=float(tv[1]) if accepted else float(value[1]),
            step_size=rate,
            backtracks=backtracks,
            lm=lm,
            seconds=time.perf_counter() - start,
        )


@torch.no_grad()
def adapt_subspace(poke, mat, theta: torch.Tensor, max_steps: int = 24, check: bool = False) -> tuple[torch.Tensor, dict]:
    """Adapt Gaussian PoU kernels from rest using physics-only Residual Schur GN."""
    poke.freeze(poke.initial_raw)
    joint = JointObjective(poke, mat, theta)
    z = poke.initial_raw.clone() / joint.scale
    solver = FloorResidualGN(joint, precision="fp32")

    n_surf = poke.surface_sample_count
    weights = poke.area[:n_surf] / poke.area[:n_surf].sum()
    near = torch.linalg.vector_norm(poke.rest[:n_surf] - poke.patch_center, dim=1) < 2.0 * poke.radius
    tol = 0.01 * float(poke.translation.norm() * poke.length)
    small = 0
    rows = []
    elapsed = 0.0

    joint.evaluate(z)
    previous = joint.field.x[joint.nm : joint.nm + n_surf].clone()
    derivative_report = None
    for it in range(max_steps):
        row = solver.step(z)
        elapsed += row["seconds"]
        joint.evaluate(z)
        x = joint.field.x[joint.nm : joint.nm + joint.nc]
        ds = (x[:n_surf] - previous) * poke.length
        previous.copy_(x[:n_surf])
        norms = torch.linalg.vector_norm(ds, dim=1)
        u = x - poke.rest
        err = u[poke.patch] - poke.patch_displacement
        rms = float((weights * ds.square().sum(1)).sum().sqrt())
        p95 = float(torch.quantile(norms, 0.95))
        local = float(ds[near].square().sum(1).mean().sqrt())
        patch = float((poke.patch_weights * err.square().sum(1)).sum().sqrt() * poke.length)
        bottom = float(u[poke.anchors].square().sum(1).mean().sqrt() * poke.length)
        penetration = float((poke.floor_height - x @ poke.up).clamp(min=0.0).max() * poke.length)
        passed = row["accepted"] and rms <= tol and p95 <= 2.0 * tol and local <= 2.0 * tol and max(patch, bottom, penetration) <= tol
        small = small + 1 if passed else 0
        row.update(
            iteration=it + 1,
            rms_mm=rms,
            p95_mm=p95,
            local_rms_mm=local,
            patch_mm=patch,
            fixed_rms_mm=bottom,
            penetration_mm=penetration,
            passed=passed,
        )
        rows.append(row)
        if check and it == 0:
            derivative_report = solver.check(z)
        if small >= 2 or not row["accepted"]:
            break

    state = (z * joint.scale).clone()
    poke.freeze(state)
    q0 = state[9 * poke.k :].clone()
    info = dict(
        seconds=elapsed,
        steps=len(rows),
        history=rows,
        tolerance_mm=tol,
        stop="physical_field_and_bc_accuracy" if small >= 2 else ("line_search" if not rows[-1]["accepted"] else "budget"),
        derivative_check=derivative_report,
    )
    return q0, info


class Factor:
    """Diagonal-scaled symmetric eigendecomposition preconditioner with SPD floor."""

    def __init__(self, h: torch.Tensor):
        self.scale = h.diag().abs().clamp(min=1.0e-12).rsqrt()
        a = self.scale[:, None] * (0.5 * (h + h.T)) * self.scale[None, :]
        values, self.u = torch.linalg.eigh(a)
        self.eig = values.clamp(min=float((values.abs().max() * 1.0e-8).clamp(min=1.0e-10)))

    def __call__(self, rhs: torch.Tensor) -> torch.Tensor:
        return self.scale * (self.u @ ((self.u.T @ (self.scale * rhs)) / self.eig))


def _pcg(action, rhs: torch.Tensor, precondition: Factor, counts: dict, tol: float = 0.05, limit: int = 40) -> torch.Tensor:
    """Truncated preconditioned CG with explicit nonpositive-curvature exit."""
    x = torch.zeros_like(rhs)
    r = rhs.clone()
    z = precondition(r)
    d = z.clone()
    rz = r @ z
    initial = float(rz)
    for i in range(limit):
        ad = action(d)
        counts["hvp"] += 1
        curvature = float(d @ ad)
        if not math.isfinite(curvature) or curvature <= 0.0:
            counts["negative_curvature"] += 1
            return z if i == 0 else x
        alpha = rz / curvature
        x += alpha * d
        r -= alpha * ad
        z = precondition(r)
        next_rz = r @ z
        if float(next_rz) <= tol * tol * initial:
            return x
        d = z + (next_rz / rz) * d
        rz = next_rz
    counts["pcg_cap"] += 1
    return x


class FrozenNewtonPCG:
    """Frozen-subspace Equilibrium Solver using mixed-precision Hessians and fp64 matrix-free PCG."""

    def __init__(self):
        self.cache: dict[int, list[tuple[torch.Tensor, Factor]]] = {}

    @torch.no_grad()
    def solve(
        self,
        poke,
        mat,
        theta: torch.Tensor,
        q: torch.Tensor,
        tolerance: float = INNER_GRADIENT_TOLERANCE,
        final_hessian: bool = True,
    ) -> tuple[torch.Tensor, dict]:
        has_floor = bool(torch.any(poke.floor_weights))
        q = q.clone()
        counts = defaultdict(int)
        threshold = tolerance * max(mat.scale * float(mat.weights.sum()), 1.0)
        factor = None
        for old_q, old_factor in reversed(self.cache.get(id(poke), [])):
            if torch.equal(q, old_q):
                factor = old_factor
                counts["warm_factor"] += 1
                break

        small, reason, history = 0, "budget", []
        refresh = factor is None
        exact_direction = False
        previous_grad = None

        for _ in range(NEWTON_MAX_STEPS):
            e, g, _, _, j, _, _ = mat.assemble(poke, q, theta, hessian=False)
            vals = torch.stack((e, g.abs().max(), j.min(), (j <= 0).sum().to(g.dtype))).detach().cpu().numpy()
            history.append(
                dict(
                    energy=float(vals[0]),
                    gradient=float(vals[1]),
                    min_J=float(vals[2]),
                    inverted=int(vals[3]),
                )
            )
            if vals[1] <= threshold:
                reason = "gradient"
                break
            if previous_grad is not None and vals[1] > 0.7 * previous_grad:
                refresh = True
                exact_direction = True

            boundary_h = poke.boundary_hessian(q) if has_floor else poke.constant_H
            need_h = refresh or has_floor
            _, _, c, _, _ = mat.evaluate(mat.last_f, theta, hessian=True)
            counts["tangent"] += 1
            if need_h:
                if not exact_direction:
                    h = mixed_hessian(poke.Bf, c, mat.weights) + boundary_h
                    counts["fp32_hessian"] += 1
                else:
                    h = poke.Bf.hessian(c, mat.weights) + boundary_h
                    counts["fp64_hessian"] += 1
                factor = Factor(h)
                counts["factor"] += 1
                refresh = False

            def action(v: torch.Tensor) -> torch.Tensor:
                df = (poke.Bf @ v).reshape(-1, 9)
                load = torch.bmm(c, df[:, :, None]).squeeze(2) * mat.weights[:, None]
                return poke.Bf.T @ load.flatten() + boundary_h @ v

            step = -_pcg(action, g, factor, counts)
            dg = float(g @ step)
            if not math.isfinite(dg) or dg >= 0.0:
                raise FloatingPointError("Non-descent Newton direction")

            dx = poke.Df @ step
            rate, accepted = 1.0, False
            step_motion = 0.0
            for _ in range(30):
                trial = q + rate * step
                et = mat.energy(poke, trial, theta)
                counts["line_search_trials"] += 1
                res = torch.stack((et - e - 1.0e-4 * rate * dg, (rate * dx).abs().max())).detach().cpu().numpy()
                if math.isfinite(res[0]) and res[0] <= 0.0:
                    q, accepted = trial, True
                    step_motion = float(res[1])
                    break
                rate *= 0.5
            history[-1]["rate"] = rate

            if not accepted:
                if not exact_direction or not need_h:
                    refresh, exact_direction = True, True
                    previous_grad = None
                    counts["exact_retries"] += 1
                    continue
                reason = "line_search"
                break

            previous_grad = vals[1]
            refresh = rate < 0.25
            small = small + 1 if step_motion < DISPLACEMENT_TOLERANCE else 0
            if small >= 3:
                if not exact_direction or not need_h:
                    refresh, exact_direction, small = True, True, 0
                    counts["exact_retries"] += 1
                    continue
                reason = "three_small_displacements"
                break

        e, g, h, _, j, _, parts = mat.assemble(poke, q, theta, hessian=final_hessian)
        if final_hessian:
            counts["fp64_hessian"] += 1
            entries = self.cache.setdefault(id(poke), [])
            entries.append((q.clone(), Factor(h)))
            del entries[:-8]

        info = dict(
            iterations=len(history),
            stop_reason=reason,
            gradient=float(g.abs().max()),
            gradient_threshold=threshold,
            energy=float(e),
            min_J=float(j.min()),
            inverted=int((j <= 0).sum()),
            energy_parts={k: float(v) for k, v in parts.items()},
            hessian_assemblies=counts["fp64_hessian"] + counts["fp32_hessian"],
        )
        return q, info


@torch.no_grad()
def cold_solve(solver: FrozenNewtonPCG, poke, mat, theta: torch.Tensor, tol: float = INNER_GRADIENT_TOLERANCE):
    """Solve frozen-subspace equilibrium from zero generalized coordinates q = 0."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    q0 = torch.zeros(12 * poke.k, device=poke.device, dtype=poke.dtype)
    q, info = solver.solve(poke, mat, theta, q0, tolerance=tol, final_hessian=True)
    torch.cuda.synchronize()
    return q, info, time.perf_counter() - start


@torch.no_grad()
def material_objective_and_grad(pokes, mat, params, v: np.ndarray, solver: FrozenNewtonPCG, observe_fn, tol: float = INNER_GRADIENT_TOLERANCE):
    """Evaluate average training loss + exact adjoint implicit gradient w.r.t. material variables v."""
    coefficients, jac = params.decode(v)
    theta = mat.theta(coefficients)
    loss = 0.0
    gx = torch.zeros(mat.size, device=mat.device, dtype=mat.dtype)
    inner = []
    for poke in pokes:
        q, info = solver.solve(poke, mat, theta, poke.warm, tolerance=tol, final_hessian=True)
        poke.warm = q.clone()
        _, _, H, pf, _, _, _ = mat.linearization
        val, lq, _ = observe_fn(poke, q)
        scale = torch.rsqrt(H.diag().abs().clamp(min=1.0e-12))
        adjoint = scale * torch.linalg.solve(scale[:, None] * H.T * scale[None, :], scale * lq)
        local = -torch.einsum("nrij,nij->nr", pf, (poke.Bf @ adjoint).reshape(-1, 3, 3)) * mat.weights[:, None]
        n_lin = mat.bulk_size - 1
        gx[:n_lin] += (mat.beta.T @ local[:, :7]).reshape(-1) / len(pokes)
        gx[n_lin] += local[:, 7].sum() / len(pokes)
        loss += val / len(pokes)
        inner.append(dict(press=poke.press, iterations=info["iterations"], gradient=info["gradient"]))

    reg_val, reg_grad = params.regularizer(v)
    grad_v = jac.T @ (gx.detach().cpu().numpy() * mat.parameter_scales) + reg_grad
    return float(loss + reg_val), grad_v, inner


class _Deadline(Exception):
    pass


def fit_material_lbfgsb(
    pokes,
    mat,
    params,
    solver: FrozenNewtonPCG,
    observe_fn,
    initial: np.ndarray,
    budget_s: float = 40.0,
    max_iter: int = 100,
    verbose: bool = True,
) -> tuple[np.ndarray, dict]:
    """Bounded L-BFGS-B material optimization with strict wall-clock budget and rejected-warm rollback."""
    start = time.perf_counter()
    trace = []
    accepted = []
    last: dict = {}
    committed = [p.warm.clone() for p in pokes]

    def evaluate(v: np.ndarray):
        if time.perf_counter() - start > budget_s and len(accepted) > 1:
            raise _Deadline
        for p, q_c in zip(pokes, committed):
            p.warm = q_c.clone()
        val, g, inner = material_objective_and_grad(pokes, mat, params, v, solver, observe_fn)
        last.update(v=v.copy(), value=val, gradient=g, warm=[p.warm.clone() for p in pokes])
        elapsed = time.perf_counter() - start
        trace.append(dict(seconds=elapsed, loss=val, gradient_inf=float(abs(g).max()), inner=inner))
        if not accepted:
            on_accept(v)
        if verbose:
            print(f"  [L-BFGS-B eval {len(trace):3d} | {elapsed:5.2f}s] loss={val:.6f}", flush=True)
        return val, g

    def on_accept(v: np.ndarray):
        committed[:] = [q_w.clone() for q_w in last["warm"]]
        accepted.append(dict(seconds=time.perf_counter() - start, loss=last["value"], variables=v.tolist()))

    try:
        res = minimize(
            evaluate,
            np.array(initial, copy=True),
            jac=True,
            method="L-BFGS-B",
            bounds=params.bounds,
            callback=on_accept,
            options=dict(maxiter=max_iter, maxls=15, maxcor=10, ftol=0.0, gtol=1.0e-5),
        )
        reason = str(res.message)
    except _Deadline:
        reason = "time_budget"

    chosen = accepted[-1]
    v_opt = np.array(chosen["variables"], dtype=np.float64)
    for p, q_c in zip(pokes, committed):
        p.warm = q_c.clone()
    final_val, final_g, final_inner = material_objective_and_grad(pokes, mat, params, v_opt, solver, observe_fn)
    info = dict(
        seconds=time.perf_counter() - start,
        stop_reason=reason,
        final_loss=final_val,
        final_gradient_inf=float(abs(final_g).max()),
        evaluations=len(trace),
        accepted_steps=len(accepted),
        final_inner=final_inner,
    )
    return v_opt, info
